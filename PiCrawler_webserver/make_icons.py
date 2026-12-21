"""Draw the home-screen icons (icon-192.png, icon-512.png) with Pillow."""
import math
import os

from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))


def make_icon(size, path):
    img = Image.new("RGB", (size, size), "#0e1116")
    d = ImageDraw.Draw(img)
    c = size / 2.0
    body_r = size * 0.17
    # legs: 4 per side
    w = max(2, int(size * 0.04))
    for side in (-1, 1):
        for i in range(4):
            ang = math.radians(-50 + i * 33)
            x1 = c + side * body_r * 0.8 * math.cos(ang)
            y1 = c + body_r * 0.8 * math.sin(ang)
            kx = c + side * size * 0.30
            ky = c + (i - 1.5) * size * 0.13
            x2 = c + side * size * 0.38
            y2 = c + (i - 1.5) * size * 0.22 + math.cos(ang) * size * 0.02
            d.line([(x1, y1), (kx, ky), (x2, y2)], fill="#4aa8ff", width=w, joint="curve")
    # body
    d.ellipse([c - body_r, c - body_r * 1.15, c + body_r, c + body_r * 1.15], fill="#e8edf3")
    d.ellipse([c - body_r * 0.45, c - body_r * 0.2, c + body_r * 0.45, c + body_r * 0.7], fill="#171c24")
    # eyes
    er = size * 0.035
    for side in (-1, 1):
        ex = c + side * size * 0.075
        ey = c - size * 0.17
        d.ellipse([ex - er, ey - er, ex + er, ey + er], fill="#4aa8ff")
    img.save(path, format="PNG")


if __name__ == "__main__":
    for s in (192, 512):
        make_icon(s, os.path.join(HERE, "icon-%d.png" % s))
        print("wrote icon-%d.png" % s)
