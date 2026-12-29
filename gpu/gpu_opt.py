# SPDX-License-Identifier: Apache-2.0
# Based on OpenImagingLab/FlashVSR_Plus, b515ffc6dba57fdc9ad84c66cadd87d05f27590a.
# Clear View changes: stream fixed-size temporal windows and stage 10-bit frames for NVENC.
"""Video worker. Imported once after disk and GPU checks. Shares the verified Turbo implementation."""

from contextlib import ExitStack
from functools import partial
import overlap
import time, torch, tempfile, shutil, subprocess as sp, numpy as np
from concurrent.futures import ThreadPoolExecutor, Future
from collections import deque
from video_io import encoder, decoder
from prefetch import Windows, History
from fast import (
    model,
    b,
    r,
    dev,
    dt,
    cfg,
    resident,
    StreamState,
    set_inference_seed,
    WaveletColorCorrector,
    InferenceRequest,
    stamp,
    _frames_to_tensor,
)
from models.blocks import DiTBlock

DiTBlock.forward_stream = resident.block
assert dt == torch.bfloat16 and cfg.temporal_compression == 4


# Set by pipeline.install only after device checks and qualification.
optimizations = None


class Frames:
    def __init__(self, path, first, n, pool, rate):
        self.n = n
        self.ready = [Future() for _ in range((n + 15) // 16)]
        self.task = pool.submit(self.load, path, first, rate)

    def load(self, path, first, rate):
        args = decoder(path, first, self.n, rate)
        try:
            with sp.Popen(args, stdout=sp.PIPE) as p:
                for j, f in enumerate(self.ready):
                    size = min(16, self.n - j * 16)
                    data = np.frombuffer(
                        p.stdout.read(size * 6220800), np.uint8
                    ).reshape(size, 1080, 1920, 3)
                    frames = np.pad(
                        data, ((0, 0), (4, 4), (0, 0), (0, 0)), mode="symmetric"
                    )
                    f.set_result(
                        _frames_to_tensor(
                            frames,
                            InferenceRequest(
                                input_path=str(path), height=2176, width=3840
                            ),
                            stream=True,
                        )
                    )
                if p.wait():
                    raise RuntimeError("input decode failed")
        except BaseException as e:
            for f in self.ready:
                if not f.done():
                    f.set_exception(e)
            raise


class Writer:
    def __init__(self, raw, pool):
        self.raw = raw
        self.pool = pool
        self.pending = deque()
        self.sent = 0

    def write(self, arr, event):
        event.synchronize()
        written = self.raw.write(arr.numpy())
        if written != arr.numel() * arr.element_size():
            raise IOError("Incomplete 10-bit frame")

    def enqueue(self, x):
        if len(self.pending) >= 6:
            self.pending.popleft().result()
        x = x[:, 8:-8].float().add_(1).mul_(0.5).clamp_(0, 1)
        data = (x[[1, 2, 0]] * 1023).round().short().contiguous()
        frame = torch.empty_like(data, device="cpu", pin_memory=True)
        frame.copy_(data, non_blocking=True)
        self.pending.append(
            self.pool.submit(
                self.write, frame, torch.cuda.current_stream().record_event()
            )
        )
        self.sent += 1

    def close(self):
        while self.pending:
            self.pending.popleft().result()
        self.raw.flush()


class Session:
    def __init__(self, rate):
        self.rate = rate
        self.pending = None
        self.history = History()
        self.dormant = None
        self.memory = None
        self.index = 0
        self.gen = torch.Generator(device=dev).manual_seed(1)

    def close(self):
        pending, self.pending = self.pending, None
        if pending is not None:
            pending.close()

    def infer(self, shot, length, carry, progress, prepared):
        p = b.denoiser.LQ_proj_in
        b.decoder.reset()
        if not self.index:
            set_inference_seed(1)
            p.clear_cache()
        ctx = r._context(None, 1, dev, dt)
        state = StreamState(
            attention_topk=int(510 * 510 * cfg.sparse_topk_ratio) - 1,
            attention_cache_blocks=int(cfg.sparse_kv_ratio),
            attention_block_size=cfg.block_size,
            ffn_chunk_tokens=16384,
            attention_block_m=128,
            release_attention_workspaces=True,
        )
        ts = b.scheduler.timesteps(1, dev, dt)[0]
        results = []
        torch.cuda.empty_cache()
        staged = prepared is not None and prepared.claim(resident, model, self.dormant)
        if not staged:
            resident.reserve(model)
        if self.index:
            # Restore the full context only at a checkpoint inside a long shot.
            assert self.index >= 2 and self.dormant is not None
            if not staged:
                self.history.load(resident.storage, self.dormant)
            self.dormant = None
            state.attention_cache = [block.self_attn._kv for block in b.denoiser.blocks]
            p._stream_cache1 = p._stream_cache1.to(dev)
            p._stream_cache2 = p._stream_cache2.to(dev)
        offset = 0
        while offset < length:
            i = self.index
            outn = 16 if i else 13
            take = min(outn, length - offset)
            state.chunk_index = i
            state.write_cache = carry or (offset + take < length)
            lq = shot.get(offset + 4 if i else 0, offset + outn + 4)
            cond = r._project_lq_chunk(
                lq, i, device=dev, dtype=dt, frame_offset=1 + i * 16 if i else 0
            )
            x = r._stream_noise_chunk(lq, 4, generator=self.gen, device=dev, dtype=dt)
            y = b.denoiser.forward_stream(
                x, ts.expand(1), ctx, layer_conditions=cond, state=state
            )
            results.append((offset, take, i, b.scheduler.step(y, ts, x).cpu()))
            del cond, x, y, lq
            assert all(t.is_cuda for kv in state.attention_cache if kv for t in kv)
            offset += take
            self.index += 1
            progress("transformer", offset)
        if carry:
            assert take == 16 and self.index >= 2
            self.dormant = self.history.save(resident.storage)
            p._stream_cache1 = p._stream_cache1.cpu()
            p._stream_cache2 = p._stream_cache2.cpu()
        else:
            p.clear_cache()
        state.attention_cache.clear()
        resident.release(model)
        return results

    def decode(self, ys, shot, skip, out, carry, progress, prepare, metrics):
        dec = b.decoder.module
        if self.memory is not None:
            dec.mem = [x.to(dev) if x is not None else None for x in self.memory]
            self.memory = None
        color = WaveletColorCorrector(levels=5, chunk_size=1)
        # Only decoded pixels wait in tmpfs. NVENC creates its CUDA context after
        # the decoder's transient allocations have been released.
        frames = sum(x[1] for x in ys) - skip
        expected = frames * 3840 * 2160 * 3 * 2
        if (
            not 0 < frames <= 240
            or shutil.disk_usage("/dev/shm").free < expected + 2**30
        ):
            raise RuntimeError("WAIT insufficient tmpfs space for this chunk")
        with (
            tempfile.TemporaryFile(dir="/dev/shm") as raw,
            ThreadPoolExecutor(1) as pool,
        ):
            w = Writer(raw, pool)
            for offset, n, i, latent in ys:
                ncond = 13 if not i else 4 * ((n + 3) // 4)
                lat = latent[:, :, : ((ncond + 3) // 4)].transpose(1, 2).to(dev)
                ref = shot.get(offset, offset + ncond)
                cond = ref.to(device=dev, dtype=dt)
                current = dec.decode_video(
                    lat, parallel=False, show_progress_bar=False, cond=cond
                ).transpose(1, 2)
                assert current.shape[2] == ncond and current.is_cuda
                del cond
                current.mul_(2).sub_(1)
                for k in range(max(0, skip - offset), n):
                    z = color(current[:, :, k : k + 1], ref[:, :, k : k + 1].to(dev))[
                        0, :, 0
                    ]
                    w.enqueue(z)
                    del z
                del current, ref, lat
                progress("decoder", offset + n)
                if prepare and 0 < frames + skip - offset - n <= 16:
                    prepare()
                    prepare = None
            w.close()
            assert w.sent == sum(x[1] for x in ys) - skip
            assert raw.tell() == expected
            if carry:
                self.memory = [x.cpu() if x is not None else None for x in dec.mem]
            b.decoder.reset()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            print(
                "NVENC after decode",
                frames,
                "frames, free MiB",
                torch.cuda.mem_get_info()[0] // 2**20,
            )
            progress("encoding", offset + n)
            if prepare:
                prepare()

            def encode(target, stage=False):
                raw.seek(0)
                run = partial(
                    sp.run,
                    encoder(target, self.rate),
                    stdin=raw,
                    stderr=sp.PIPE,
                    text=True,
                )
                if stage:
                    return self.pending.encode(
                        run,
                        torch.cuda,
                        resident,
                        model,
                        self.history,
                        self.dormant,
                        metrics,
                    )
                return run()

            for attempt in range(3):
                if self.pending is not None:
                    proc = overlap.encode_attempt(
                        out, partial(encode, stage=attempt == 0)
                    )
                else:
                    proc = encode(out)
                if not proc.returncode:
                    break
                print(proc.stderr[-1024:])
                if (
                    attempt == 2
                    or out.exists()
                    or "out of memory" not in proc.stderr.lower()
                ):
                    raise RuntimeError("HEVC NVENC encoding failed")
                time.sleep(10)

    @torch.inference_mode()
    def render(self, path, first, end, total, skip, carry, out, progress, hint=None):
        length = end - first + skip
        torch.cuda.reset_peak_memory_stats()
        t = stamp()
        metrics = dict(prefetched=False, stage="serial", overlap_s=0.0)
        before = optimizations.read() if optimizations else {}

        def prepare():
            stop, more = hint
            if not overlap.can_prefetch(stop - end):
                metrics["stage"] = "serial_ram"
                return
            self.pending = overlap.Handoff(
                path, end, stop, total, more, self.rate, Frames, Windows
            )
            metrics["prefetched"] = True

        try:
            with ExitStack() as resources:
                prepared, self.pending = self.pending, None
                if prepared is not None:
                    resources.callback(prepared.close)
                    if not prepared.matches(
                        path, first, end, total, skip, carry, self.rate
                    ):
                        # Hints never override a real task. Preserve the CPU cache
                        # for the normal serial restore on a different request.
                        prepared.close()
                        prepared = None
                metrics["used_prefetch"] = prepared is not None
                if prepared is None:
                    pool = resources.enter_context(ThreadPoolExecutor(1))
                    shot = Frames(
                        path,
                        first - skip,
                        min(length + (4 if carry else 0), total - first + skip),
                        pool,
                        self.rate,
                    )
                    windows = Windows(shot, length, bool(self.index))
                else:
                    shot, windows = prepared.shot, prepared.windows
                self.history.save_s = self.history.load_s = 0.0
                with windows:
                    ys = self.infer(windows, length, carry, progress, prepared)
                    shot.task.result()
                    u = stamp()
                    lookahead = prepare if optimizations and carry and hint else None
                    self.decode(
                        ys, windows, skip, out, carry, progress, lookahead, metrics
                    )
            v = stamp()
            if optimizations:
                metrics.update(
                    {k: n - before[k] for k, n in optimizations.read().items()}
                )
            return dict(
                window_wait=round(windows.wait, 4),
                windows=windows.calls,
                state_save=round(self.history.save_s, 4),
                state_load=round(self.history.load_s, 4),
                inference=round(u - t, 2),
                decode_encode=round(v - u, 2),
                peak_cuda_mib=round(torch.cuda.max_memory_allocated() / 2**20),
                **metrics,
            )
        except BaseException:
            self.close()
            raise
