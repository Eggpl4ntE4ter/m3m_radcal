"""Subprocess worker for interactive panel ROI drawing.

Invoked as:
    python -m m3m_radcal._roi_worker <image_path> <result_json>
    M3M_RadCal.exe --_roi-worker <image_path> <result_json>   (frozen exe)

Runs on its own main thread so matplotlib TkAgg can open a proper window
independently of any parent process's thread or event loop (e.g. Gradio).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("TkAgg")  # must precede pyplot import; we own this process

import matplotlib.pyplot as plt
import numpy as np
import rasterio


def run(image_path: Path, result_path: Path) -> None:
    with rasterio.open(image_path) as src:
        image = src.read(1).astype(np.float32)

    p2, p98 = float(np.percentile(image, 2)), float(np.percentile(image, 98))
    if p98 > p2:
        image = np.clip((image - p2) / (p98 - p2), 0.0, 1.0)

    _fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(image, cmap="gray", vmin=0, vmax=1)
    ax.set_title(
        f"{image_path.name}\n"
        "Left-click to place vertices  •  Backspace/right-click to undo"
        "  •  Enter to confirm",
        fontsize=9,
    )
    plt.tight_layout()

    # ginput blocks until Enter; returns list of (x, y) floats for each click.
    vertices = plt.ginput(n=-1, timeout=0, show_clicks=True)
    plt.close()

    result_path.write_text(
        json.dumps([[v[0], v[1]] for v in vertices]), encoding="utf-8"
    )


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(
            "Usage: python -m m3m_radcal._roi_worker <image_path> <result_json>",
            file=sys.stderr,
        )
        sys.exit(1)
    run(Path(sys.argv[1]), Path(sys.argv[2]))
