"""Subprocess worker for interactive panel outline drawing.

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
from typing import Any

import numpy as np
import rasterio

_HELP_NEW = (
    "Click the corners of the panel's calibrated surface, then the first corner "
    "again to close.\nEnter = accept     Esc = start over     Drag a corner to adjust"
)
_HELP_EDIT = (
    "Outline copied from the previous band. Enter = accept if it fits.\n"
    "Shift+drag = move it     Drag a corner = adjust     Esc = start over"
)


class OutlineEditor:
    """A polygon editor that can start from an existing outline."""

    def __init__(
        self, fig: Any, image: np.ndarray, title: str, initial: list[list[float]]
    ) -> None:
        from matplotlib.widgets import PolygonSelector

        self.accepted: list[list[float]] | None = None
        self._closed = len(initial) >= 3
        self._fig = fig
        self._title = title
        self._ax = fig.add_subplot()
        self._ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        self._selector = PolygonSelector(
            self._ax,
            self._on_closed,
            useblit=False,
            props={"color": "#ffcc00", "linewidth": 2},
        )
        if self._closed:
            self._selector.verts = [(x, y) for x, y in initial]
        self._set_help(_HELP_EDIT if self._closed else _HELP_NEW)
        fig.canvas.mpl_connect("key_press_event", self._on_key)

    def _on_closed(self, *_vertices: Any) -> None:
        self._closed = True

    def _set_help(self, text: str) -> None:
        self._ax.set_title(f"{self._title}\n{text}", fontsize=10)

    def _on_key(self, event: Any) -> None:
        if event.key == "enter":
            if self._closed:
                self.accepted = [[float(x), float(y)] for x, y in self._selector.verts]
                self._close()
            else:
                self._set_help("Close the outline first: click the first corner again.")
                self._fig.canvas.draw_idle()
        elif event.key == "escape":
            self._closed = False
            self._set_help(_HELP_NEW)
            self._fig.canvas.draw_idle()

    def _close(self) -> None:
        import matplotlib.pyplot as plt

        plt.close(self._fig)


def _bring_to_front(fig: Any) -> None:
    """Keep the window from opening hidden behind the browser."""
    window = fig.canvas.manager.window
    window.lift()
    window.attributes("-topmost", True)
    window.after(500, lambda: window.attributes("-topmost", False))
    window.focus_force()


def _stretch(image: np.ndarray) -> np.ndarray:
    low, high = np.percentile(image, (2, 98))
    if high <= low:
        return image
    return np.asarray(np.clip((image - low) / (high - low), 0.0, 1.0))


def run(image_path: Path, result_path: Path) -> None:
    import matplotlib

    matplotlib.use("TkAgg")  # must precede pyplot import; we own this process
    import matplotlib.pyplot as plt

    request = json.loads(result_path.read_text(encoding="utf-8"))
    with rasterio.open(image_path) as src:
        image = _stretch(src.read(1).astype(np.float32))

    fig = plt.figure(figsize=(11, 8.5), layout="constrained")
    editor = OutlineEditor(fig, image, image_path.name, request.get("initial", []))
    _bring_to_front(fig)
    plt.show()
    result_path.write_text(json.dumps(editor.accepted or []), encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(
            "Usage: python -m m3m_radcal._roi_worker <image_path> <result_json>",
            file=sys.stderr,
        )
        sys.exit(1)
    run(Path(sys.argv[1]), Path(sys.argv[2]))
