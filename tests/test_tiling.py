import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ppv2.tiling import Window, clip_box, touches_interior_border, windows  # noqa: E402


@pytest.mark.parametrize("w,h", [(1253, 3072), (3072, 2048), (3072, 1415), (900, 700), (1024, 3072)])
def test_windows_cover_image_with_min_overlap(w, h):
    ws = windows(w, h, 1024, 320)
    assert min(x.x0 for x in ws) == 0 and min(x.y0 for x in ws) == 0
    assert max(x.x1 for x in ws) == w and max(x.y1 for x in ws) == h
    xs = sorted({x.x0 for x in ws})
    ys = sorted({x.y0 for x in ws})
    assert all(b - a <= 1024 - 320 for a, b in zip(xs, xs[1:]))
    assert all(b - a <= 1024 - 320 for a, b in zip(ys, ys[1:]))


def test_every_small_object_is_interior_in_some_tile():
    w, h, d, margin = 1253, 3072, 250, 8
    ws = windows(w, h, 1024, 320)
    for x in range(0, w - d, 37):
        for y in range(0, h - d, 53):
            box = (x, y, x + d, y + d)
            ok = False
            for win in ws:
                c = clip_box(box, win, 1.0)
                if c is not None and not touches_interior_border(c, win, w, h, margin):
                    ok = True
                    break
            assert ok, box


def test_clip_box_visibility_rule():
    win = Window(100, 0, 200, 100)
    assert clip_box((90, 10, 110, 20), win, 0.5) == (0, 10, 10, 20)   # exactly half visible
    assert clip_box((80, 10, 110, 20), win, 0.5) is None              # a third visible
    assert clip_box((300, 10, 310, 20), win, 0.5) is None
