import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pestpatrol_tiled as pt  # noqa: E402
from ppv2 import tiling  # noqa: E402

META = {"names": "{0: 'ST', 1: 'OI'}",
        "pestpatrol_tile_spec": json.dumps({"long_side": 2048, "tile": 1024, "overlap": 320}),
        "pestpatrol_thresholds": json.dumps({"ST": 0.60, "OI": 0.55})}


class _Input:
    name = "images"


class _Meta:
    def __init__(self, meta):
        self.custom_metadata_map = meta


class FakeSession:
    """Returns the given rows for every input image, recording input shapes."""

    def __init__(self, rows, meta=META):
        self.rows, self.meta, self.shapes = np.array(rows, np.float32), meta, []

    def get_inputs(self):
        return [_Input()]

    def get_modelmeta(self):
        return _Meta(self.meta)

    def run(self, _outputs, feeds):
        x = feeds["images"]
        self.shapes.append(x.shape)
        assert x.dtype == np.float32 and x.max() <= 1.0
        out = np.zeros((x.shape[0], 10, 6), np.float32)
        out[:, :len(self.rows)] = self.rows
        return [out]


@pytest.mark.parametrize("w,h", [(3072, 2304), (2304, 3072), (3072, 1024), (3072, 900), (1000, 700), (4000, 3000)])
def test_tiling_copy_matches_ppv2(w, h):
    spec = tiling.TileSpec()
    assert [tuple(vars(v).values()) for v in pt.windows(w, h, spec.tile, spec.overlap)] == \
           [tuple(vars(v).values()) for v in tiling.windows(w, h, spec.tile, spec.overlap)]
    assert pt.scale_factor(w, h, 3072) == tiling.scale_factor(w, h, 3072)
    assert pt.global_view_min_side(pt.TileSpec()) == tiling.global_view_min_side(spec)
    win = pt.Window(704, 0, 1728, 1024)
    for box in [(2, 10, 30, 40), (10, 10, 1022, 40), (500, 500, 520, 530)]:
        assert pt.touches_interior_border(box, win, w, h, 4.0) == \
               tiling.touches_interior_border(box, tiling.Window(704, 0, 1728, 1024), w, h, 4.0)


def test_pad_to_stride_centres_and_keeps_aligned_images():
    out, off = pt.pad_to_stride(np.zeros((700, 1024, 3), np.uint8))
    assert out.shape == (704, 1024, 3) and off == (0, 2)
    assert out[0, 0, 0] == 114 and out[2, 0, 0] == 0
    same, off = pt.pad_to_stride(np.zeros((768, 1024, 3), np.uint8))
    assert same.shape == (768, 1024, 3) and off == (0, 0)


def test_decode_unpads_clips_and_filters():
    out = np.array([[10, 12, 50, 40, 0.9, 1], [0, 0, 5, 5, 0.0005, 0], [990, 2, 1030, 30, 0.6, 0]], np.float32)
    d = pt.decode(out, offset=(0, 2), size=(1024, 700), conf=0.001)
    assert d.shape == (2, 6)
    np.testing.assert_allclose(d[0], [10, 10, 50, 38, 0.9, 1], rtol=1e-6)
    assert d[1, 2] == 1024 and d[1, 1] == 0


def test_nms_classwise_suppresses_within_class_only():
    dets = np.array([[0, 0, 10, 10, 0.9, 0],
                     [1, 1, 10, 10, 0.8, 0],    # IoU 0.81 with the first, same class -> dropped
                     [1, 1, 10, 10, 0.7, 1],    # other class -> kept
                     [20, 20, 30, 30, 0.5, 0]], np.float32)
    np.testing.assert_array_equal(pt.nms_classwise(dets, 0.5)[:, 4], np.array([0.9, 0.7, 0.5], np.float32))
    assert pt.nms_classwise(np.zeros((0, 6), np.float32), 0.5).shape == (0, 6)


def test_model_info_reads_metadata_and_fails_without_it():
    info = pt.model_info(FakeSession([]))
    assert info.spec == pt.TileSpec(2048, 1024, 320)
    assert info.thresholds == {0: 0.60, 1: 0.55} and info.names == {0: "ST", 1: "OI"}
    with pytest.raises(ValueError, match="pestpatrol_thresholds"):
        pt.model_info(FakeSession([], meta={k: v for k, v in META.items() if k != "pestpatrol_thresholds"}))


def test_apply_thresholds_and_counts_are_per_class():
    dets = np.array([[0, 0, 1, 1, 0.65, 0], [0, 0, 1, 1, 0.58, 0], [0, 0, 1, 1, 0.56, 1]], np.float32)
    kept = pt.apply_thresholds(dets, {0: 0.60, 1: 0.55})
    assert pt.counts(kept, {0: "ST", 1: "OI"}) == {"ST": 1, "OI": 1}


def test_predict_tiled_maps_tile_boxes_to_original_pixels():
    rgb = np.zeros((1536, 2048, 3), np.uint8)  # already at long_side 2048: scale 1
    sess = FakeSession([[100, 100, 120, 130, 0.8, 1]])
    d = pt.predict_tiled(sess, rgb, pt.TileSpec(2048, 1024, 320))
    # 3 x 2 tiles of 1024 in one batch, then the whole-image view at 1024 x 768
    assert sess.shapes == [(6, 3, 1024, 1024), (1, 3, 768, 1024)]
    # one box per tile at its own offset; the small global-view box (60 px < overlap/2) is dropped
    assert {(round(x), round(y)) for x, y in d[:, :2]} == {(100 + x, 100 + y) for x in (0, 512, 1024) for y in (0, 512)}


def test_predict_annotate_writes_labels_and_counts(tmp_path):
    rgb = np.zeros((1536, 2048, 3), np.uint8)
    sess = FakeSession([[100, 100, 120, 130, 0.8, 1], [300, 300, 320, 330, 0.58, 0]])  # OI kept, ST below 0.60
    jpg, n_st, n_oi = pt.predict_annotate(sess, rgb, str(tmp_path), "trap.txt")
    assert (n_st, n_oi) == (0, 6) and jpg[:2] == b"\xff\xd8"
    lines = (tmp_path / "labels" / "trap.txt").read_text().splitlines()
    assert len(lines) == 6 and all(ln.startswith("1 ") and ln.endswith(" 0.80") for ln in lines)
