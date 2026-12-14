"""Tiling geometry for small-object training and sliced inference (pure functions).

An image is first rescaled so its long side is `long_side` px, then covered by `tile`x`tile`
windows overlapping by at least `overlap` px. With overlap > largest insect + 2*margin, every
insect lies fully inside at least one tile, away from that tile's interior borders.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class TileSpec:
    long_side: int = 3072
    tile: int = 1024
    overlap: int = 320

    @property
    def tag(self) -> str:
        return f"L{self.long_side}_T{self.tile}_O{self.overlap}"


@dataclass(frozen=True)
class Window:
    x0: int
    y0: int
    x1: int
    y1: int


def scale_factor(w: int, h: int, long_side: int) -> float:
    return long_side / max(w, h)


def _starts(length: int, tile: int, overlap: int) -> list[int]:
    if length <= tile:
        return [0]
    n = math.ceil((length - overlap) / (tile - overlap))
    step = (length - tile) / (n - 1)
    return [round(i * step) for i in range(n)]


def windows(w: int, h: int, tile: int, overlap: int) -> tuple[Window, ...]:
    """Windows covering a (w, h) image; edge windows are flush with the border (stride <= tile - overlap)."""
    return tuple(Window(x, y, min(x + tile, w), min(y + tile, h))
                 for y in _starts(h, tile, overlap) for x in _starts(w, tile, overlap))


def clip_box(box: tuple[float, float, float, float], win: Window,
             min_visible: float) -> tuple[float, float, float, float] | None:
    """Box (x1,y1,x2,y2, scaled-image px) clipped to the window, in window coords; None if
    less than `min_visible` of its area falls inside."""
    x1, y1, x2, y2 = box
    cx1, cy1 = max(x1, win.x0), max(y1, win.y0)
    cx2, cy2 = min(x2, win.x1), min(y2, win.y1)
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    area = (x2 - x1) * (y2 - y1)
    if area <= 0 or (cx2 - cx1) * (cy2 - cy1) / area < min_visible:
        return None
    return (cx1 - win.x0, cy1 - win.y0, cx2 - win.x0, cy2 - win.y0)


def global_view_min_side(spec: TileSpec) -> float:
    """Objects whose long side (at `long_side` scale) exceeds this are taken from the whole-image
    view; smaller ones are guaranteed to fit fully inside some tile."""
    return spec.overlap / 2


def touches_interior_border(box: tuple[float, float, float, float], win: Window,
                            img_w: int, img_h: int, margin: float) -> bool:
    """True if a box (window coords) is within `margin` of a window edge that is not an image edge."""
    x1, y1, x2, y2 = box
    tw, th = win.x1 - win.x0, win.y1 - win.y0
    return ((win.x0 > 0 and x1 < margin) or (win.y0 > 0 and y1 < margin)
            or (win.x1 < img_w and x2 > tw - margin) or (win.y1 < img_h and y2 > th - margin))
