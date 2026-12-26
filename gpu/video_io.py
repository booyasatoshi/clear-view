# SPDX-License-Identifier: Apache-2.0
"""Build the two FFmpeg commands independently of the CUDA runtime."""

RATES = frozenset(
    ("24000/1001", "24/1", "25/1", "30/1", "30000/1001", "50/1", "60/1", "60000/1001")
)


def cadence(rate):
    if rate not in RATES:
        raise ValueError("Unsupported frame rate")
    return tuple(map(int, rate.split("/")))


def decoder(path, first, count, rate):
    # Aim one quarter frame before the target. This covers millisecond PTS
    # rounding without accepting a previous frame even at 60 fps.
    num, den = cadence(rate)
    seek = max(0, (first - 0.25) * den / num)
    return [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-protocol_whitelist",
        "file",
        "-hwaccel",
        "none",
        "-threads",
        "4",
        "-ss",
        f"{seek:.9f}",
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
        "-frames:v",
        str(count),
        "-fps_mode",
        "passthrough",
        "-filter_threads",
        "3",
        "-vf",
        "scale=in_color_matrix=bt709:out_range=full",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "-",
    ]


def encoder(out, rate):
    # CUDA_VISIBLE_DEVICES has exactly one GPU, addressed as 0 within FFmpeg.
    num, _ = cadence(rate)
    return [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gbrp10le",
        "-s",
        "3840x2160",
        "-framerate",
        rate,
        "-i",
        "-",
        "-filter_threads",
        "5",
        "-map",
        "0:v",
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv:flags=lanczos+accurate_rnd,format=p010le,setsar=1",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_range",
        "tv",
        "-c:v",
        "hevc_nvenc",
        "-gpu",
        "0",
        "-preset",
        "p7",
        "-profile:v",
        "main10",
        "-tune",
        "hq",
        "-rc",
        "constqp",
        "-qp",
        "13",
        "-g",
        "96",
        "-tag:v",
        "hvc1",
        "-video_track_timescale",
        str(num),
        # The raw input already carries the exact cadence. FFmpeg rejects
        # an output -r together with passthrough synchronization.
        "-fps_mode",
        "passthrough",
        "-movflags",
        "+faststart",
        str(out),
    ]
