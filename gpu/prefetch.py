# SPDX-License-Identifier: Apache-2.0
"""Bounded one-group lookahead. Rust handles the exact RGB layout conversion."""
from concurrent.futures import ThreadPoolExecutor
import time, torch, input_fast


class Windows:
    def __init__(self, source, length, continuation, read=input_fast.get):
        self.shot = source
        self.read = read
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="clear-view-lookahead")
        self.future = None
        self.wait = 0.0
        self.calls = 0
        self.order = []
        dec = []
        off = 0
        while off < length:
            follow = continuation or off != 0
            size = 16 if follow else 13
            n = min(size, length - off)
            self.order.append((off + 4 if follow else 0, off + size + 4))
            dec.append((off, off + (4 * ((n + 3) // 4) if follow else 13)))
            off += n
        self.order.extend(dec)

    def _pack(self, key):
        with torch.inference_mode():
            return self.read(self.shot, *key)

    def get(self, first, end):
        if (first, end) != self.order[self.calls]:
            raise ValueError("Unexpected input window")
        a = time.monotonic()
        current = self.future.result() if self.future else self._pack((first, end))
        self.wait += time.monotonic() - a
        self.calls += 1
        self.future = (
            self.pool.submit(self._pack, self.order[self.calls])
            if self.calls < len(self.order)
            else None
        )
        return current

    def __enter__(self):
        return self

    def __exit__(self, typ, exc, tb):
        self.pool.shutdown(wait=True, cancel_futures=True)
        if typ is None and self.calls != len(self.order):
            raise ValueError("Missing window")


# Instead of pinning 15 GiB, alternate two pinned 128 MiB slots on the
# current CUDA stream. Never reuse a slot before the DMA event and the
# corresponding CPU copy complete. All copies preserve the BF16 bits.
class History:
    def __init__(self):
        self.staging = None
        self.save_s = 0.0
        self.load_s = 0.0

    def buffers(self, src):
        block = (128 << 20) // src.element_size()
        if self.staging is None:
            self.staging = [
                torch.empty(block, device="cpu", dtype=src.dtype, pin_memory=True)
                for _ in range(2)
            ]
        return block, self.staging

    def save(self, src):
        start = time.monotonic()
        if not src.is_contiguous() or not src.is_cuda or src.dtype != torch.bfloat16:
            raise ValueError("state layout")
        dest = torch.empty_like(src, device="cpu")
        sf = src.view(-1)
        df = dest.view(-1)
        block, buf = self.buffers(src)
        pending = []

        def finish():
            event, out, tmp = pending.pop(0)
            event.synchronize()
            out.copy_(tmp)

        for i, k in enumerate(range(0, sf.numel(), block)):
            if len(pending) == 2:
                finish()
            sl = sf[k : k + block]
            tmp = buf[i % 2][: sl.numel()]
            tmp.copy_(sl, non_blocking=True)
            pending.append(
                (torch.cuda.current_stream().record_event(), df[k : k + block], tmp)
            )
        while pending:
            finish()
        self.save_s = time.monotonic() - start
        return dest

    def load(self, dest, src):
        start = time.monotonic()
        if (
            dest.shape != src.shape
            or not dest.is_contiguous()
            or not src.is_contiguous()
            or not dest.is_cuda
            or src.is_cuda
            or src.dtype != dest.dtype
        ):
            raise ValueError("state layout")
        sf = src.view(-1)
        df = dest.view(-1)
        block, buf = self.buffers(src)
        events = [None, None]
        for i, k in enumerate(range(0, sf.numel(), block)):
            slot = i % 2
            if events[slot]:
                events[slot].synchronize()
            sl = sf[k : k + block]
            tmp = buf[slot][: sl.numel()]
            tmp.copy_(sl)
            df[k : k + block].copy_(tmp, non_blocking=True)
            events[slot] = torch.cuda.current_stream().record_event()
        for event in events:
            if event:
                event.synchronize()
        self.load_s = time.monotonic() - start
