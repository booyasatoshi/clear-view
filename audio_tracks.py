"""Inspect source tracks, build trusted FFmpeg maps and verify a selected 4K soundtrack."""

from fractions import Fraction
import json
import subprocess as sp


SURROUND = "Bass Enhanced - Dolby Digital 5.1 (640 kbps)"
STEREO = "Enhanced Stereo - Clear Dialogue (AAC 320 kbps)"
LABELS = {"surround": "Bass enhanced · Dolby Digital 5.1", "stereo": "Clear dialogue · AAC stereo"}


def _audio(streams):
    return [s for s in streams if s.get("codec_type") == "audio"]


def _eligible(stream):
    # Only reset the clock of a known 48 kHz, zero-start 5.1 bed. A nonzero
    # offset may be intentional. Leave such tracks available for stream copy.
    try:
        return (
            stream.get("channels") == 6
            and stream.get("channel_layout") in ("5.1(side)", "5.1")
            and str(stream.get("sample_rate")) == "48000"
            and abs(float(stream["start_time"])) <= 0.001
        )
    except (KeyError, TypeError, ValueError):
        return False


def describe(streams):
    """Public IDs use the same audio-relative numbering as FFmpeg's a:N."""
    tracks = []
    default = None
    for i, s in enumerate(_audio(streams)):
        tags = s.get("tags", {})
        shared = dict(
            source=i,
            language=tags.get("language") or "und",
            title=tags.get("title", "")[:200],
        )
        codec = s.get("codec_name", "audio").upper()
        layout = s.get("channel_layout", "unknown").removesuffix("(side)")
        if layout == "unknown":
            layout = f"{s.get('channels', '?')} ch"
        ident = f"original:{i}"
        label = f"Original {i + 1} · {codec} {layout}"
        tracks.append(dict(id=ident, kind="original", label=label, **shared))
        if default is None and s.get("disposition", {}).get("default"):
            default = ident
        if _eligible(s):
            for kind, label in LABELS.items():
                tracks.append(dict(id=f"{kind}:{i}", kind=kind, label=label, **shared))
    return {"tracks": tracks, "default": default or ("original:0" if tracks else None)}


def validate(streams, selection):
    """Canonicalize requests. No client-supplied filter, map, title or codec."""
    if not isinstance(selection, dict) or set(selection) != {"include", "default"}:
        raise ValueError("Specify the included audio tracks and a default.")
    ids, default = selection["include"], selection["default"]
    if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
        raise ValueError("Choose audio tracks from the source list.")
    valid = {s["id"] for s in describe(streams)["tracks"]}
    if len(set(ids)) != len(ids) or not set(ids) <= valid:
        raise ValueError("Choose each available audio track at most once.")
    if (ids and default not in ids) or (not ids and default is not None):
        raise ValueError("Choose one of the included audio tracks as default.")
    # Put the default first for players that ignore Matroska disposition flags.
    order = {"original": 0, "surround": 1, "stereo": 2}

    def key(ident):
        kind, index = ident.split(":")
        return ident != default, order[kind], int(index)

    return {"include": sorted(ids, key=key), "default": default}


def _timeline(path, decoded):
    """Read selected ffprobe numeric fields only, without buffering a movie of timestamps."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-protocol_whitelist",
        "file",
        "-select_streams",
        "a",
        "-show_frames" if decoded else "-show_packets",
        "-show_entries",
        "frame=stream_index,pts,nb_samples:frame_side_data="
        if decoded
        else "packet=stream_index,pts:packet_side_data=",
        "-of",
        "compact=p=0:nk=1",
        path,
    ]
    with sp.Popen(cmd, stdout=sp.PIPE, text=True) as proc:
        try:
            for line in proc.stdout:
                if line.strip():
                    yield line.strip().split("|", 3)
        except BaseException:
            proc.kill()
            raise
        if proc.wait() != 0:
            raise ValueError("Could not check the audio timeline.")


def sample_counts(path, selection, streams=None):
    """Count decoded samples once per input to trim filter tails without trusting duration tags."""
    if streams is None:
        streams = json.loads(
            sp.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-protocol_whitelist",
                    "file",
                    "-select_streams",
                    "a",
                    "-show_streams",
                    "-of",
                    "json",
                    path,
                ],
                timeout=12,
            )
        )["streams"]
    inputs = _audio(streams)
    wanted = {}
    for ident in validate(streams, selection)["include"]:
        kind, key = ident.split(":")
        if kind != "original":
            stream = inputs[int(key)]
            wanted[stream["index"]] = (key, Fraction(stream["time_base"]) * 48000)
    if not wanted:
        return {}
    counts = {key: 0 for key, _ in wanted.values()}
    for fields in _timeline(path, decoded=True):
        index = int(fields[0])
        if index not in wanted:
            continue
        key, scale = wanted[index]
        # Allow two milliseconds for timestamp quantization in the source.
        if fields[1] == "N/A" or abs(int(fields[1]) * scale - counts[key]) > 96:
            raise ValueError(
                "Discontinuous audio. Keep the original track or repair its timestamps."
            )
        counts[key] += int(fields[2])
    if not all(counts.values()):
        raise ValueError("An enhanced track has no decodable audio.")
    return counts


def _surround(count):
    # A low-level send from the five mains adds a 22–48 Hz foundation to LFE.
    # Remove the linear-phase FIR's 80 ms group delay before summing.
    return (
        "asplit=2[dry][send];"
        "[send]pan=mono|c0=0.05*FL+0.05*FR+0.05*FC+0.05*SL+0.05*SR,"
        "firequalizer=gain_entry='entry(0,-90);entry(12,-60);entry(22,0);entry(48,0);"
        "entry(60,-6);entry(75,-30);entry(100,-90);entry(24000,-90)':delay=0.08:accuracy=2,"
        "atrim=start_sample=3840,asetpts=N/SR/TB,pan=5.1(side)|LFE=c0[sub];"
        "[dry]equalizer=f=32:t=q:w=1.15:g=3.3:r=f64,equalizer=f=58:t=q:w=1.55:g=1.35:r=f64,"
        "asplit=2[eq][original_lfe];"
        "[original_lfe]pan=mono|c0=LFE[lfe];[sub]pan=mono|c0=LFE[extra];"
        # Independent 2× oversampled peak limiters so bass won't duck speech.
        "[lfe][extra]amix=inputs=2:duration=first:normalize=0,aresample=96000,"
        "alimiter=limit=0.70794:attack=5:release=100:level=false:latency=true,aresample=48000[subout];"
        "[eq]pan=5.0(side)|FL=FL|FR=FR|FC=FC|SL=SL|SR=SR,aresample=96000,"
        "alimiter=limit=0.74131:attack=5:release=100:level=false:latency=true,aresample=48000[main];"
        "[main][subout]join=inputs=2:channel_layout=5.1(side):"
        "map=0.FL-FL|0.FR-FR|0.FC-FC|1.0-LFE|0.SL-SL|0.SR-SR,"
        f"apad=whole_len={count},atrim=end_sample={count},"
        # Align 256 samples of AC-3 encoder priming with one dropped 1536-sample packet.
        "adelay=1280S:all=1,apad=pad_len=256,asetpts=N-1280"
    )


def _stereo(count):
    return (
        "pan=stereo|FL=FL+0.89*FC+0.60*SL|FR=FR+0.89*FC+0.60*SR,"
        "acompressor=threshold=0.07943:ratio=1.75:attack=12:release=300:"
        "makeup=1.258925:link=maximum:detection=rms,aresample=192000,"
        "alimiter=limit=0.776247:attack=5:release=100:level=false:latency=true,aresample=48000,"
        f"apad=whole_len={count},atrim=end_sample={count},asetpts=N/SR/TB"
    )


def options(streams, selection, counts):
    """Input 1 is the source. Add specific codec overrides after the global -c copy."""
    args = ["-copyts", "-avoid_negative_ts", "disabled", "-filter_complex_threads", "1"]
    inputs = _audio(streams)
    for n, ident in enumerate(validate(streams, selection)["include"]):
        kind, key = ident.split(":")
        spec = f":a:{n}"
        # Preserve additional dispositions, e.g. commentary or descriptive audio.
        args += ["-disposition" + spec, "+default" if n == 0 else "-default"]
        if kind == "original":
            args += ["-map", f"1:a:{key}"]
            continue
        count = counts[key]
        if type(count) is not int or count <= 0:
            raise ValueError("Invalid enhanced audio length.")
        if kind == "surround":
            codec, rate, title = "ac3", "640k", SURROUND
            filters, drop = _surround(count), "eq(n,0)"
            args += ["-dialnorm" + spec, "-31"]
        else:
            codec, rate, title = "aac", "320k", STEREO
            filters, drop = _stereo(count), "lt(pts,0)"
        # Each graph has private labels, even with several languages selected.
        format_opt = "sample_fmts=fltp:" if kind == "surround" else ""
        graph = (
            f"[1:a:{key}]aformat=sample_rates=48000:{format_opt}channel_layouts=5.1(side),"
            f"asetpts=N/SR/TB,{filters}[mix{n}]"
        )
        lang = inputs[int(key)].get("tags", {}).get("language") or "und"
        args += [
            "-filter_complex",
            graph,
            "-map",
            f"[mix{n}]",
            "-c" + spec,
            codec,
            "-b" + spec,
            rate,
            "-threads" + spec,
            "2",
            "-bsf" + spec,
            f"noise=drop='{drop}'",
            "-metadata:s" + spec,
            "title=" + title,
            "-metadata:s" + spec,
            "language=" + lang,
        ]
    return args


def extra_bytes(selection, counts):
    """Space for generated tracks in addition to the original mux estimate."""
    size = 0
    for ident in selection["include"]:
        kind, key = ident.split(":")
        if kind != "original":
            rate = 640000 if kind == "surround" else 320000
            size += (counts[key] // 48000 + 1) * rate // 8
    return size


def verify(target, streams, output, selection, counts):
    """Check ordering, default flags and packet clocks, allowing one partial final block."""
    inputs, result = _audio(streams), _audio(output)
    ids = validate(streams, selection)["include"]
    if len(ids) != len(result):
        raise ValueError("Unexpected number of audio tracks.")
    blocks = {}
    for n, (ident, track) in enumerate(zip(ids, result)):
        kind, key = ident.split(":")
        source = inputs[int(key)]
        if bool(track["disposition"]["default"]) != (n == 0):
            raise ValueError("Incorrect default audio track.")
        if kind == "original":
            if any(
                source.get(k) != track.get(k) for k in ("codec_name", "channels", "sample_rate")
            ):
                raise ValueError("Original audio format changed.")
            continue
        codec, channels, title, block = (
            ("ac3", 6, SURROUND, 1536) if kind == "surround" else ("aac", 2, STEREO, 1024)
        )
        tags = track.get("tags", {})
        language = source.get("tags", {}).get("language") or "und"
        if not (
            track["codec_name"] == codec
            and track["channels"] == channels
            and track["sample_rate"] == "48000"
            and tags.get("title") == title
            and tags.get("language", "und") == language
            and track["time_base"] == "1/1000"
            and (
                codec != "ac3"
                or (track["bit_rate"] == "640000" and track["channel_layout"] == "5.1(side)")
            )
        ):
            raise ValueError("Unexpected enhanced audio format or tags.")
        blocks[track["index"]] = (block, counts[key])
    if not blocks:
        return
    samples = dict.fromkeys(blocks, 0)
    for fields in _timeline(target, decoded=False):
        index = int(fields[0])
        if index in blocks:
            if abs(int(fields[1]) * 48 - samples[index]) > 48:
                raise ValueError("Enhanced audio timestamp mismatch.")
            samples[index] += blocks[index][0]
    for index, (block, length) in blocks.items():
        if not 0 <= samples[index] - length < block:
            raise ValueError("Enhanced audio duration mismatch.")
