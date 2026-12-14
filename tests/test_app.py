"""Smoke tests for the browser app (needs the `app` extra and the ONNX model in weights/)."""

import importlib.util
import io
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("flask")
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "weights" / "pestpatrol_v2_yolo26s_tiles.onnx"
if not MODEL.is_file():
    pytest.skip("ONNX model not in weights/", allow_module_level=True)

spec = importlib.util.spec_from_file_location("ppapp", ROOT / "app" / "app.py")
ppapp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ppapp)


@pytest.fixture(scope="module")
def client():
    return ppapp.create_app(MODEL).test_client()


def png_bytes(w=800, h=600, color=(230, 220, 40), exif_rotate=False):
    im = Image.fromarray(np.full((h, w, 3), color, np.uint8))
    buf = io.BytesIO()
    if exif_rotate:  # orientation 6 = rotate 90 degrees clockwise to display
        exif = Image.Exif()
        exif[0x0112] = 6
        im.save(buf, "JPEG", exif=exif)
    else:
        im.save(buf, "PNG")
    return buf.getvalue()


def test_index_shows_thresholds(client):
    r = client.get("/")
    assert r.status_code == 200
    assert b"Detect" in r.data and b"ST 0.60" in r.data and b"OI 0.55" in r.data


def test_detect_on_empty_trap(client):
    r = client.post("/detect", data={"photo": (io.BytesIO(png_bytes()), "trap.png")})
    assert r.status_code == 200
    d = r.get_json()
    assert d["counts"] == {"ST": 0, "OI": 0} and d["detections"] == []
    assert (d["width"], d["height"]) == (800, 600)
    assert d["image"].startswith("data:image/jpeg;base64,")


def test_exif_orientation_applied():
    rgb = ppapp.read_rgb(png_bytes(800, 600, exif_rotate=True))
    assert rgb.shape == (800, 600, 3)


def gif_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (230, 220, 40)).save(buf, "GIF")
    return buf.getvalue()


def test_rejects_images_above_pixel_limit():
    with pytest.raises(ValueError, match="megapixels"):
        ppapp.read_rgb(png_bytes(800, 600), max_pixels=800 * 600 - 1)
    assert ppapp.read_rgb(png_bytes(800, 600), max_pixels=800 * 600).shape == (600, 800, 3)


@pytest.mark.parametrize("payload,name", [(b"not an image", "x.jpg"), (b"hello", "notes.txt"), (gif_bytes(), "trap.jpg")])
def test_rejects_bad_uploads(client, payload, name):
    r = client.post("/detect", data={"photo": (io.BytesIO(payload), name)})
    assert r.status_code == 400 and "error" in r.get_json()


def test_rejects_missing_file(client):
    assert client.post("/detect", data={}).status_code == 400
