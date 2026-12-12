"""Print-ready tag for the dog's back: tag36h11 id 0, black square 120 mm, US Letter, 600 dpi, 2 pages.

  .venv-cam/bin/python go2scan/tag/make_tag_pdf.py
Pattern: AprilRobotics/apriltag-imgs tag36h11/tag36_11_00000.png (10 x 10 px incl. white border), the same
6 x 6 data bits the app's TagDetector.swift matches.
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

DPI = 600
MM = DPI / 25.4
W, H = int(8.5 * DPI), int(11 * DPI)
TAG_MM = 120.0  # black square edge (AprilTag "tag size")
CELL = TAG_MM / 8
DATA = ["..#.#.", "#...#.", "#..###", ".#.###", "#.#..#", "###.##"]
OUT = Path(__file__).with_name("go2-tag36h11-id0-120mm.pdf")


def font(pt):
    for f in ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/SFNS.ttf"):
        try:
            return ImageFont.truetype(f, int(pt * DPI / 72))
        except OSError:
            continue
    return ImageFont.load_default()


def px(mm):
    return int(round(mm * MM))


def page1():
    im = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(im)
    x0, y0 = (W - px(TAG_MM)) // 2, px(78)  # black square top-left
    # 8 x 8 cells: black ring + data
    for r in range(8):
        for c in range(8):
            black = r in (0, 7) or c in (0, 7) or DATA[r - 1][c - 1] == "#"
            if black:
                d.rectangle([x0 + px(c * CELL), y0 + px(r * CELL), x0 + px((c + 1) * CELL) - 1, y0 + px((r + 1) * CELL) - 1], fill=0)
    # cut line: 15 mm margin left/right/bottom, 40 mm on top for the HEAD mark
    cx0, cy0 = x0 - px(15), y0 - px(40)
    cx1, cy1 = x0 + px(TAG_MM + 15), y0 + px(TAG_MM + 15)
    dash = px(3)
    for x in range(cx0, cx1, 2 * dash):
        d.line([x, cy0, min(x + dash, cx1), cy0], fill=120, width=4)
        d.line([x, cy1, min(x + dash, cx1), cy1], fill=120, width=4)
    for y in range(cy0, cy1, 2 * dash):
        d.line([cx0, y, cx0, min(y + dash, cy1)], fill=120, width=4)
        d.line([cx1, y, cx1, min(y + dash, cy1)], fill=120, width=4)
    # HEAD arrow in the top strip (kept >= 12 mm clear of the black square)
    mx = W // 2
    ay = y0 - px(30)
    d.polygon([(mx, ay - px(6)), (mx - px(7), ay + px(5)), (mx + px(7), ay + px(5))], fill=0)
    f = font(16)
    for txt, side in (("HEAD", -1), ("HEAD", 1)):
        tw = d.textlength(txt, font=f)
        d.text((mx + side * px(22) - (tw if side < 0 else 0), ay - px(4)), txt, font=f, fill=0)
    # header / footer
    d.text((px(20), px(14)), "Go2 tag: AprilTag tag36h11, id 0", font=font(20), fill=0)
    d.text((px(20), px(24)), f"Black square = {TAG_MM:.1f} mm. Print at 100 % / Actual size (no fit to page).",
           font=font(12), fill=0)
    d.text((px(20), px(31)), "Arrow toward the dog's head. Cut on the dashed line. Mounting: page 2.", font=font(12), fill=0)
    # 100 mm scale check
    ry = cy1 + px(20)
    rx = (W - px(100)) // 2
    d.line([rx, ry, rx + px(100), ry], fill=0, width=6)
    for k in range(11):
        t = px(4) if k % 5 else px(7)
        d.line([rx + px(10 * k), ry - t, rx + px(10 * k), ry], fill=0, width=4)
    d.text((rx, ry + px(3)), "100 mm: measure this. If it is not 100 mm, the printer scaled the page:", font=font(10), fill=0)
    d.text((rx, ry + px(8)), "reprint at 100 %, or enter the measured black square in the app (Scan settings).",
           font=font(10), fill=0)
    return im


STEPS = [
    "Mounting the tag on the Go2",
    "",
    "1. Print page 1 at 100 % (Actual size) on plain matte paper. Glossy paper or a shiny sleeve",
    "   glares in sun and the phone loses the tag. Check the 100 mm line with a ruler.",
    "2. Measure the black square edge. It should be 120 mm (+/- 1 mm). If not, enter the",
    "   measured value in the app: Scan, settings (sliders icon), Black square, mm.",
    "3. Cut on the dashed line. Glue or tape it to thin cardboard so it stays flat in wind.",
    "4. Dog lying down, motors off (or held by the spotter). Tape the tag FLAT on the top of the",
    "   body: centred left-right, halfway between the front and rear legs, the HEAD arrow",
    "   pointing to the dog's head (toward the head LiDAR). Do not cover the head LiDAR.",
    "5. Tape all four edges with painter's tape. No tape on the black square or its white border.",
    "6. Stand the dog. From 1-1.5 m, look down at the tag at about 45 degrees with the phone.",
    "",
    "Why it matters: the hub assumes the tag centre sits 7.5 cm above the body origin and",
    "0 cm ahead of it (GO2SCAN_TAG_DZ / GO2SCAN_TAG_DX). A tag 5 cm too far forward puts every",
    "goal 5 cm off in the dog's heading direction at alignment time. UNVERIFIED on the Air:",
    "the exact height of the back above the body origin and whether the middle of the back is",
    "flat enough for a 15 x 19 cm card. If it is not flat, use a smaller flat spot and tell",
    "the agent where the centre of the tag sits (mm ahead of the middle of the body).",
    "",
    "Alignment tips: keep the dog still for 1-2 s while the tag is in view (auto-align).",
    "Then walk the dog 1.5-2 m, stop, look at the tag again: the hub refines the heading",
    "from the two spots (one spot gives ~1-3 deg of heading error, ~5-15 cm at 3 m).",
]


def page2():
    im = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(im)
    y = px(20)
    for i, line in enumerate(STEPS):
        d.text((px(20), y), line, font=font(16 if i == 0 else 11), fill=0)
        y += px(10 if i == 0 else 6.2)
    return im


if __name__ == "__main__":
    a, b = page1(), page2()
    a.convert("1").save(OUT, "PDF", resolution=DPI, save_all=True, append_images=[b.convert("1")])  # 1-bit: small file, crisp edges
    a.resize((W // 6, H // 6)).save(OUT.with_suffix(".preview.png"))
    print(OUT, OUT.stat().st_size // 1024, "KB")
