"""Generate frontend/favicon.ico from the same design as frontend/favicon.svg.

Why this script exists
----------------------
`frontend/favicon.svg` is the real icon and is what the `<link rel="icon">` tags
in index.html point at. Browsers that honour those tags never request
`/favicon.ico`. A few situations still do -- an older browser, a tab opened
directly at a sub-path, some embedded webviews -- and that request produced the
only 404 left in the console.

`StaticFiles(directory="frontend", html=True)` is mounted at "/" in app/main.py,
so a plain file at `frontend/favicon.ico` answers that request with no backend
change and no route.

A committed binary with no source is not reviewable, so this script is the
source: it draws the 16x16 icon as explicit pixels and writes an uncompressed
BMP-in-ICO. Pure standard library -- nothing is installed, and the output is
byte-for-byte reproducible.

Usage:
    .\\.venv\\Scripts\\python.exe -I scripts/make_favicon_ico.py
    .\\.venv\\Scripts\\python.exe -I scripts/make_favicon_ico.py --check
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

SIZE = 16

# Obsidian / Cyber-Mint Terminal palette, matching favicon.svg.
BG = (0x06, 0x08, 0x0C)  # --bg-pitch
MINT = (0x00, 0xFF, 0xA3)  # --mint

# The microphone, as explicit pixel runs: (y, x_start, x_end_inclusive).
# A 16x16 icon is too small for the lens ring in the SVG, so only the mic is
# drawn -- the same shape the header brand icon uses.
MINT_RUNS = [
    (3, 7, 8),  # capsule top
    (4, 6, 9),
    (5, 6, 9),
    (6, 6, 9),
    (7, 6, 9),
    (8, 6, 9),  # capsule bottom
    (9, 4, 4),  # cradle sides
    (9, 11, 11),
    (10, 4, 4),
    (10, 11, 11),
    (11, 5, 10),  # cradle bottom
    (12, 7, 8),  # stem
    (13, 7, 8),
    (14, 4, 11),  # base bar
]

# Corner pixels left transparent, standing in for the SVG's rounded corners.
TRANSPARENT = {(0, 0), (0, 15), (15, 0), (15, 15)}


def build_pixels() -> list[list[tuple[int, int, int, int]]]:
    """Return SIZE rows of RGBA tuples, top row first."""
    rows = [[(*BG, 255) for _ in range(SIZE)] for _ in range(SIZE)]
    for y, x0, x1 in MINT_RUNS:
        for x in range(x0, x1 + 1):
            rows[y][x] = (*MINT, 255)
    for y, x in TRANSPARENT:
        rows[y][x] = (0, 0, 0, 0)
    return rows


def build_ico(rows: list[list[tuple[int, int, int, int]]]) -> bytes:
    """Pack RGBA rows into a single-image 32-bpp BMP inside an ICO container."""
    # BMP pixel data is bottom-up and BGRA.
    pixel_data = bytearray()
    for row in reversed(rows):
        for r, g, b, a in row:
            pixel_data += bytes((b, g, r, a))

    # A 32-bpp icon carries its transparency in the alpha channel, but the AND
    # mask is still part of the format and must be present (all zero = opaque;
    # the alpha channel is what actually cuts the corners out).
    mask_row_bytes = ((SIZE + 31) // 32) * 4
    and_mask = bytes(mask_row_bytes * SIZE)

    # BITMAPINFOHEADER: height is doubled to cover image + mask.
    header = struct.pack(
        "<IiiHHIIiiII",
        40,  # biSize
        SIZE,  # biWidth
        SIZE * 2,  # biHeight
        1,  # biPlanes
        32,  # biBitCount
        0,  # biCompression (BI_RGB)
        len(pixel_data) + len(and_mask),  # biSizeImage
        0,  # biXPelsPerMeter
        0,  # biYPelsPerMeter
        0,  # biClrUsed
        0,  # biClrImportant
    )
    image = header + bytes(pixel_data) + and_mask

    ico_header = struct.pack("<HHH", 0, 1, 1)  # reserved, type 1 = icon, 1 image
    entry = struct.pack(
        "<BBBBHHII",
        SIZE,  # bWidth
        SIZE,  # bHeight
        0,  # bColorCount (0 = truecolour)
        0,  # bReserved
        1,  # wPlanes
        32,  # wBitCount
        len(image),  # dwBytesInRes
        len(ico_header) + 16,  # dwImageOffset
    )
    return ico_header + entry + image


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit non-zero if the file on disk differs from a fresh render",
    )
    args = parser.parse_args()

    target = Path(__file__).resolve().parent.parent / "frontend" / "favicon.ico"
    data = build_ico(build_pixels())

    if args.check:
        if not target.exists():
            print(f"MISSING: {target}")
            return 1
        if target.read_bytes() != data:
            print(f"STALE: {target} does not match a fresh render")
            return 1
        print(f"OK: {target} matches ({len(data)} bytes)")
        return 0

    target.write_bytes(data)
    print(f"wrote {target} ({len(data)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
