# SPDX-License-Identifier: Apache-2.0
"""Draw an original five-second parallax animation using only Python and FFmpeg.

Requires FFmpeg with librsvg and libx264. The source is 1080p, BT.709, 24 fps.
Run with the path of a new MP4 file as the sole argument.
"""
import argparse
from pathlib import Path
import random
import subprocess
from tempfile import TemporaryDirectory

WIDTH = 2320
HEIGHT = 1080
FRAMES = 120

DEFS = """
<defs>
 <linearGradient id="sky" x2="0" y2="1">
  <stop stop-color="#07132f"/>
  <stop offset=".35" stop-color="#10435d"/>
  <stop offset=".57" stop-color="#308899"/>
  <stop offset=".71" stop-color="#e4ab8d"/>
  <stop offset="1" stop-color="#f09476"/>
 </linearGradient>
 <radialGradient id="halo">
  <stop stop-color="#ff765c" stop-opacity=".97"/>
  <stop offset=".50" stop-color="#ff9d71" stop-opacity=".50"/>
  <stop offset="1" stop-color="#ffac8a" stop-opacity="0"/>
 </radialGradient>
 <linearGradient id="sun" x2="0" y2="1">
  <stop stop-color="#fff7bf"/>
  <stop offset=".40" stop-color="#ffc571"/>
  <stop offset="1" stop-color="#ff5166"/>
 </linearGradient>
 <linearGradient id="water" x2="0" y2="1">
  <stop stop-color="#ea9181"/>
  <stop offset=".22" stop-color="#795678"/>
  <stop offset=".52" stop-color="#266282"/>
  <stop offset="1" stop-color="#0b2543"/>
 </linearGradient>
 <linearGradient id="reflection" x2="0" y2="1">
  <stop stop-color="#fff4b2"/>
  <stop offset="1" stop-color="#f4744a" stop-opacity=".1"/>
 </linearGradient>
 <radialGradient id="lamp">
  <stop stop-color="#ffe8a1"/>
  <stop offset=".1" stop-color="#ffaf46"/>
  <stop offset="1" stop-color="#ff643e" stop-opacity="0"/>
 </radialGradient>
 <clipPath id="disc"><circle cx="1120" cy="450" r="252"/></clipPath>
</defs>"""


def svg(elements):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}">'
        + DEFS
        + "".join(elements)
        + "</svg>"
    )


def polygon(points, color, opacity=1):
    data = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    return f'<polygon points="{data}" fill="{color}" opacity="{opacity:.2f}"/>'


def ridge(rng, knots, roughness=0.12):
    """Split each crest into progressively smaller jagged edges."""

    def split(a, b):
        dx = b[0] - a[0]
        if dx < 6:
            yield a
            return
        mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + rng.uniform(-dx, dx) * roughness)
        yield from split(a, mid)
        yield from split(mid, b)

    points = []
    for a, b in zip(knots, knots[1:]):
        points.extend(split(a, b))
    return points + [knots[-1]]


def pine(rng, x, y, height, color):
    right, left = [], []
    for i in range(1, 10):
        w = height * (0.016 * i + 0.01)
        drop = height * i * 0.10
        for side, sign in ((right, 1), (left, -1)):
            side.extend(
                [
                    (x + sign * w * rng.uniform(0.84, 1.24), y - height + drop),
                    (x + sign * w * 0.43, y - height + drop - height * 0.024),
                ]
            )
    yield polygon([(x, y - height), *right, *reversed(left)], color)
    yield polygon(
        [(x - 0.014 * height, y), (x + 0.014 * height, y), (x, y - 0.68 * height)],
        color,
    )


def horizon(rng):
    yield '<rect width="100%" height="100%" fill="url(#sky)"/>'
    for _ in range(720):
        x, y = rng.randrange(WIDTH), rng.randrange(570)
        size = rng.uniform(0.5, 1.8)
        opacity = rng.uniform(0.35, 0.94) * (1 - y / 640)
        yield f'<circle cx="{x}" cy="{y}" r="{size:.1f}" fill="#d7ffff" opacity="{opacity:.2f}"/>'
        if size > 1.74:
            yield f'<path d="M{x-7} {y}h14M{x} {y-7}v14" stroke="#bdeeff" opacity="{opacity:.2f}"/>'
    yield '<circle cx="1120" cy="450" r="610" fill="url(#halo)"/>'
    yield '<g clip-path="url(#disc)" fill="url(#sun)">'
    # A single gradient covers the full disc and its increasingly thin bands.
    stripes = "M860 198h520v241H860z"
    for n in range(11):
        stripes += f"M860 {442+24*n}h520v{21-1.4*n}H860z"
    yield f'<path d="{stripes}"/></g>'
    for _ in range(18):
        x, y = rng.randrange(-200, WIDTH), rng.randrange(354, 592)
        length = rng.randrange(80, 550)
        yield polygon(
            [(x, y), (x + 0.68 * length, y - rng.randrange(1, 5)), (x + length, y)],
            "#ffdbb5",
            0.24,
        )
    for base, amplitude, tint in (
        (582, 100, "#be7476"),
        (628, 90, "#8f5772"),
        (673, 88, "#604169"),
    ):
        knots = [(i * 145, base - rng.uniform(0, amplitude)) for i in range(17)]
        yield polygon(ridge(rng, knots) + [(WIDTH, 739), (0, 739)], tint)
    # A small flock in front of the glowing horizon.
    for x, y, s in (
        (939, 416, 1.2),
        (904, 439, 0.8),
        (976, 424, 0.95),
        (1005, 442, 0.76),
        (1039, 451, 0.52),
    ):
        yield f'<path transform="translate({x} {y}) scale({s})" d="M-17 -7Q-7 -6 0 0Q5 -9 18 -11Q5 -5 0 4Q-6 -4 -17 -7" fill="#3b3449"/>'
    yield '<rect y="730" width="100%" height="350" fill="url(#water)"/>'
    yield '<path d="M1070 730h100L1370 1080H870Z" fill="url(#reflection)" opacity=".46"/>'
    for _ in range(1300):
        y = rng.randrange(730, 1080)
        f = (y - 730) / 350
        x = rng.randrange(WIDTH)
        w = rng.uniform(6, 120)
        color = rng.choice(("#fbc28a", "#332959", "#8fcbd7"))
        yield polygon(
            [(x, y), (x + 0.4 * w, y - 1 - 2 * f), (x + w, y)],
            color,
            rng.uniform(0.1, 0.28),
        )
    for _ in range(320):
        y = rng.randrange(730, 1080)
        f = (y - 730) / 350
        x = rng.gauss(1120, 30 + 95 * f)
        w = rng.uniform(4, 46 + 60 * f)
        yield polygon(
            [(x - w, y), (x, y - 1 - 4 * f), (x + w, y)],
            "#ffe896",
            rng.uniform(0.15, 0.9) * (1 - 0.65 * f),
        )


def mountains(rng):
    for knots, shadow, light, reflected in (
        (
            [
                (0, 420),
                (185, 532),
                (489, 295),
                (623, 395),
                (713, 375),
                (815, 492),
                (975, 633),
                (1120, 730),
            ],
            "#34335b",
            "#a7586f",
            "#383860",
        ),
        (
            [
                (1240, 730),
                (1450, 565),
                (1615, 385),
                (1686, 431),
                (1840, 309),
                (2070, 513),
                (WIDTH, 365),
            ],
            "#303158",
            "#a35c74",
            "#3a3961",
        ),
    ):
        edge = ridge(rng, knots, 0.10)
        yield polygon(edge + [(knots[-1][0], 730), (knots[0][0], 730)], shadow)
        yield polygon(
            [(x, 730 + (730 - y) * 0.66) for x, y in edge]
            + [(knots[-1][0], 730), (knots[0][0], 730)],
            reflected,
            0.65,
        )
        for i in range(1, len(knots) - 1):
            x, y = knots[i]
            if y > min(knots[i - 1][1], knots[i + 1][1]):
                continue
            sign = 1 if x < 1120 else -1
            next_x = knots[i + sign][0]
            slope = [pt for pt in edge if min(x, next_x) <= pt[0] <= max(x, next_x)]
            if sign < 0:
                slope.reverse()
            yield polygon(
                slope
                + [
                    (x + sign * 120, y + 230),
                    (x + sign * 54, y + 106),
                    (x + sign * 21, y + 110),
                    (x + sign * 24, y + 53),
                ],
                light,
            )
            yield polygon(
                slope[: len(slope) // 2]
                + [
                    (x + sign * 36, y + 52),
                    (x + sign * 17, y + 68),
                    (x + sign * 11, y + 30),
                ],
                "#ffab87",
            )
    for _ in range(150):
        x, y = rng.randrange(WIDTH), rng.randrange(734, 940)
        yield polygon(
            [(x, y), (x + 20, y - 1), (x + rng.randrange(31, 190), y)], "#ecacaa", 0.18
        )
    for knots in (
        [(0, 415), (260, 558), (470, 582), (680, 684), (944, 750)],
        [(1370, 758), (1560, 694), (1680, 664), (1930, 540), (WIDTH, 495)],
    ):
        edge = ridge(rng, knots, 0.06)
        tip = (997, 770) if knots[0][0] == 0 else (1310, 770)
        if knots[0][0] == 0:
            bank = [tip, (612, 786), (0, 818)]
        else:
            bank = [(WIDTH, 827), (1690, 792), tip]
        yield polygon(edge + bank, "#132541")
        for x, y in edge[::4]:
            if y > 612:
                yield polygon(
                    [(x, 785), (x + 2, 795), (x - 2, 842 - (y - 612) * 0.45)],
                    "#0f2348",
                    0.28,
                )
        for x, y in edge[::2]:
            yield from pine(rng, x, y + 7, rng.uniform(12, 42), "#132541")


def foreground(rng):
    # Tiny sailboat and reflected running light.
    yield """<g transform="translate(1370,871)" fill="#0a172c">
      <path d="M-51 -13H60L39 0H-37Z M-3 -14V-160H0V-14Z"/>
      <path d="M-8 -146Q-57 -80 -51 -20L-8 -27Z" fill="#fbb48b"/>
      <path d="M4 -123L52 -21L4 -28Z" fill="#b9676c"/>
      <path d="M-3 -160l-31 6 31 6Z" fill="#f56f52"/>
      <path d="M-42 5L30 4L-3 14L43 16L-3 20L5 128L-7 59L-15 28L-40 24L-17 18Z" opacity=".55"/>
      <circle cx="-33" cy="-14" r="23" fill="url(#lamp)"/>
      <circle cx="-33" cy="-14" r="3" fill="#fff4b5"/>
    </g>"""
    for i in range(20):
        x, y = 1337 + rng.randrange(-5, 6), 880 + 5 * i
        yield polygon(
            [(x - 12, y), (x, y - 3), (x + 14, y)], "#ffc077", 0.8 - 0.035 * i
        )
    for knots in (
        [(0, 745), (435, 834), (653, 957), (904, 1010), (1020, 1080)],
        [(1560, 1080), (1790, 977), (1980, 886), (WIDTH, 754)],
    ):
        edge = ridge(rng, knots, 0.07)
        yield polygon(edge + [(knots[-1][0], 1080), (knots[0][0], 1080)], "#07172a")
        for x, y in edge[::2]:
            height = rng.uniform(22, 115) * (1 + abs(x - 1190) / 900)
            yield from pine(rng, x, y + 15, height, "#07172a")
    for x, y, h in (
        (146, 879, 600),
        (241, 889, 490),
        (417, 919, 405),
        (557, 950, 255),
        (1915, 988, 343),
        (2062, 957, 589),
        (2165, 958, 476),
    ):
        yield from pine(rng, x, y, h, "#061225")


def render(output):
    if output.suffix.lower() != ".mp4" or output.exists() or output.is_symlink():
        raise ValueError("Choose a new .mp4 path")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        args = [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-n",
            "-filter_complex_threads",
            "2",
        ]
        parts = []
        for i, draw in enumerate((horizon, mountains, foreground)):
            path = Path(tmp) / f"layer{i}.svg"
            path.write_text(svg(draw(random.Random(47 + i))))
            args.extend(
                ["-f", "image2", "-framerate", "24", "-c:v", "librsvg", "-i", str(path)]
            )
            parts.append(
                f"[{i}:v]format=rgba,loop={FRAMES-1}:1:0,setpts=N/(24*TB),"
                f"crop=1920:1080:x=n*{i+1}:y=0[layer{i}]"
            )
        parts.extend(
            [
                "[layer0][layer1]overlay=format=rgb[main]",
                "[main][layer2]overlay=format=rgb,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p[out]",
            ]
        )
        subprocess.run(
            args
            + [
                "-filter_complex",
                ";".join(parts),
                "-map",
                "[out]",
                "-an",
                "-frames:v",
                str(FRAMES),
                "-r",
                "24",
                "-c:v",
                "libx264",
                "-threads",
                "3",
                "-preset",
                "fast",
                "-crf",
                "15",
                "-colorspace",
                "bt709",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
                "-color_range",
                "tv",
                "-movflags",
                "+faststart",
                str(output),
            ],
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    render(parser.parse_args().output)
