"""Generate icon.ico for the M3M_RadCal standalone executable.

Run once before building:
    python create_icon.py
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def _make_frame(size: int) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    pad = max(2, size // 32)
    r = size - pad

    # Dark-green background circle
    draw.ellipse([pad, pad, r, r], fill=(28, 110, 54))

    # Four spectral-band stripes (Green, Red, RedEdge, NIR) as thin arcs
    stripe_colors = [
        (80, 200, 90),    # Green band
        (220, 60, 60),    # Red band
        (180, 100, 200),  # RedEdge band
        (100, 160, 230),  # NIR band
    ]
    stripe_w = max(2, size // 20)
    for i, color in enumerate(stripe_colors):
        angle_start = 200 + i * 18
        angle_end = angle_start + 14
        draw.arc([pad + stripe_w, pad + stripe_w, r - stripe_w, r - stripe_w],
                 start=angle_start, end=angle_end, fill=color, width=stripe_w)

    # "M3M" label
    font_size = max(8, size // 4)
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont
    try:
        font = ImageFont.truetype("arialbd.ttf", font_size)
    except OSError:
        try:
            font = ImageFont.truetype("arial.ttf", font_size)
        except OSError:
            font = ImageFont.load_default()

    text = "M3M"
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (size - tw) // 2 - bbox[0]
    y = (size - th) // 2 - bbox[1]
    draw.text((x + 1, y + 1), text, fill=(0, 0, 0, 120), font=font)  # shadow
    draw.text((x, y), text, fill=(255, 255, 255), font=font)

    return img


def create_icon(out: Path = Path("icon.ico")) -> None:
    sizes = [256, 128, 64, 48, 32, 16]
    frames = [_make_frame(s) for s in sizes]
    frames[0].save(
        out,
        format="ICO",
        sizes=[(s, s) for s in sizes],
        append_images=frames[1:],
    )
    print(f"icon.ico written ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    create_icon()
