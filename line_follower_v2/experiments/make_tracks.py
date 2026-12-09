"""New tracks, in the sim's format: <name>.png (800x500, black line 31 px on white, no anti-aliasing:
the sim counts any non-white pixel as line) and <name>_waypoints.npy (1000 centre-line points, image px, closed).

    .venv/bin/python make_tracks.py          -> ../tracks/*.png, *_waypoints.npy, preview.png

Use them with record.py / evaluate by passing the full path without extension as the track name.
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parent.parent / "tracks"
OUT.mkdir(exist_ok=True)
W, H, LINE = 800, 500, 31


def resample(pts, n=1000):
    """n points evenly spaced along the closed polyline, first == last (like the original tracks)."""
    pts = np.vstack([pts, pts[:1]]).astype(float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])], 1)


def polygon(n, r, cx=400, cy=250, rot=-np.pi / 2, sx=1.0):
    a = rot + np.arange(n) * 2 * np.pi / n
    return np.stack([cx + sx * r * np.cos(a), cy + r * np.sin(a)], 1)


def star(points=5, R=205, r=95, cx=400, cy=262):
    a = -np.pi / 2 + np.arange(2 * points) * np.pi / points
    rad = np.where(np.arange(2 * points) % 2 == 0, R, r)
    return np.stack([cx + rad * np.cos(a), cy + rad * np.sin(a)], 1)


def cross(c=400, m=250, arm=95, half=70):
    """A plus sign: 12 sharp corners, 8 turn one way and 4 the other."""
    x0, x1, x2, x3 = c - half - arm, c - half, c + half, c + half + arm
    y0, y1, y2, y3 = m - half - arm, m - half, m + half, m + half + arm
    return np.array([(x1, y0), (x2, y0), (x2, y1), (x3, y1), (x3, y2), (x2, y2), (x2, y3), (x1, y3),
                     (x1, y2), (x0, y2), (x0, y1), (x1, y1)])


def zigzag(teeth=4, x0=150, x1=650, top=90, depth=110, bottom=420):
    """A box whose top edge is a saw: sharp peaks and sharp valleys."""
    xs = np.linspace(x1, x0, 2 * teeth + 1)
    tops = [(x, top if i % 2 == 0 else top + depth) for i, x in enumerate(xs)]
    return np.array(tops + [(x0, bottom), (x1, bottom)])


def heart(cx=400, cy=245, s=11.5):
    t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    x = 16 * np.sin(t) ** 3
    y = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
    return np.stack([cx + s * x, cy - s * y - 10], 1)


def meander(cx=400, cy=250):
    """A rounded wavy loop: smooth bends both ways."""
    t = np.linspace(0, 2 * np.pi, 600, endpoint=False)
    r = 170 + 45 * np.sin(5 * t)
    return np.stack([cx + 1.45 * r * np.cos(t), cy + 0.95 * r * np.sin(t)], 1)


TRACKS = {  # turn angle at each corner: hexagon 60 (sim's own), pentagon 72, square 90, triangle 120, star tips 144
    "pentagon": polygon(5, 215, cy=262),
    "triangle": polygon(3, 245, cy=292),            # equilateral
    "star": star(),
    "zigzag": zigzag(),
    "heart": heart(),
    "meander": meander(),
}

tiles = []
for name, pts in TRACKS.items():
    assert pts[:, 0].min() > 40 and pts[:, 0].max() < W - 40 and pts[:, 1].min() > 40 and pts[:, 1].max() < H - 40, name
    img = Image.new("RGBA", (W, H), (255, 255, 255, 255))
    d = ImageDraw.Draw(img)
    closed = [tuple(p) for p in np.vstack([pts, pts[:2]])]
    d.line(closed, fill=(0, 0, 0, 255), width=LINE, joint="curve")
    wp = resample(pts)
    r = LINE / 2
    for x, y in resample(pts, 4000):          # discs along the line: no gaps where short segments join
        d.ellipse([x - r, y - r, x + r, y + r], fill=(0, 0, 0, 255))
    img.save(OUT / f"{name}.png")
    np.save(OUT / f"{name}_waypoints.npy", wp)
    seg = np.linalg.norm(np.diff(wp, axis=0), axis=1).sum()
    print(f"{name:9} lap {seg:5.0f} px, {len(pts)} corners/points")
    tiles.append(img.convert("RGB").resize((400, 250)))
prev = Image.new("RGB", (1200, 500), "white")
for i, t in enumerate(tiles):
    prev.paste(t, ((i % 3) * 400, (i // 3) * 250))
prev.save(OUT / "preview.png")
