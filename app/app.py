"""Browser check of the PEST PATROL v2 model: upload a trap photo, see the detected insects.

    uv sync --extra app
    uv run python app/app.py              # then open http://127.0.0.1:5050

Local use only (Flask development server bound to 127.0.0.1). Inference runs on this machine with
the ONNX model in weights/, which also carries the tile layout and the per-class thresholds; no
image leaves the computer.
"""

from __future__ import annotations

import argparse
import base64
import io
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, request
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pestpatrol_tiled as pp  # noqa: E402

DEFAULT_MODEL = ROOT / "weights" / "pestpatrol_v2_yolo26s_tiles.onnx"
ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
MAX_UPLOAD_MB = 50
MAX_PIXELS = 50_000_000  # checked before decoding; a 50 MP RGB image is ~150 MB in memory
ALLOWED_FORMATS = {"JPEG", "PNG", "TIFF", "BMP", "WEBP"}  # decoded format, not the file name
CSS_COLORS = {name: "#%02x%02x%02x" % rgb for name, rgb in pp.COLORS.items()}


def read_rgb(data: bytes, max_pixels: int = MAX_PIXELS) -> np.ndarray:
    """Decode an uploaded image to RGB, applying the EXIF orientation that phone photos carry.

    Format and size are checked on the header, before the pixels are decoded."""
    with Image.open(io.BytesIO(data)) as im:
        if im.format not in ALLOWED_FORMATS:
            raise ValueError(f"unsupported image format {im.format}; use one of {', '.join(sorted(ALLOWED_FORMATS))}")
        w, h = im.size
        if w * h > max_pixels:
            raise ValueError(f"image of {w}x{h} px is larger than {max_pixels / 1e6:.0f} megapixels")
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))


def to_data_url(rgb: np.ndarray, quality: int = 90) -> str:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def analyze(session, rgb: np.ndarray) -> dict:
    """Detections at the model's operating thresholds, as JSON-ready data plus the annotated image."""
    names = pp.model_info(session).names
    t0 = time.perf_counter()
    dets = pp.detect(session, rgb)
    seconds = time.perf_counter() - t0
    rows = sorted(
        ({"class": names[int(c)], "confidence": round(float(s), 3), "box": [round(float(v)) for v in (x1, y1, x2, y2)]}
         for x1, y1, x2, y2, s, c in dets),
        key=lambda r: -r["confidence"],
    )
    h, w = rgb.shape[:2]
    return {"counts": pp.counts(dets, names), "detections": rows, "seconds": round(seconds, 2),
            "width": w, "height": h, "image": to_data_url(pp.draw(rgb, dets, names))}


def page(thresholds: dict[str, float]) -> str:
    thr = ", ".join(f"{n} {t:.2f}" for n, t in thresholds.items())
    chips = "".join(f'<span class="chip" style="--c:{c}">{n}</span>' for n, c in CSS_COLORS.items())
    return PAGE.replace("{{THRESHOLDS}}", thr).replace("{{LEGEND}}", chips)


def create_app(model_path: Path) -> Flask:
    session = pp.load_session(str(model_path))
    info = pp.model_info(session)
    html = page({info.names[c]: t for c, t in info.thresholds.items()})
    app = Flask(__name__)
    app.json.sort_keys = False  # type: ignore[attr-defined]  # DefaultJSONProvider; counts in class order (ST, OI)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
    one_at_a_time = threading.Lock()  # decoding and inference hold large arrays: no parallel runs

    @app.get("/")
    def index():
        return html

    @app.post("/detect")
    def detect():
        f = request.files.get("photo")
        if f is None or not f.filename:
            return jsonify(error="No photo uploaded."), 400
        if Path(f.filename).suffix.lower() not in ALLOWED_EXT:
            return jsonify(error=f"Unsupported file type; use one of {', '.join(sorted(ALLOWED_EXT))}."), 400
        data = f.read()
        with one_at_a_time:
            try:
                rgb = read_rgb(data)
            except (ValueError, UnidentifiedImageError, Image.DecompressionBombError, OSError) as e:
                return jsonify(error=f"Cannot read the image: {e}"), 400
            return jsonify(analyze(session, rgb))

    @app.errorhandler(413)
    def too_large(_):
        return jsonify(error=f"File larger than {MAX_UPLOAD_MB} MB."), 413

    return app


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>PEST PATROL v2: trap check</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 body{font-family:system-ui,sans-serif;margin:1.5rem auto;max-width:1200px;padding:0 1rem;color:#222}
 h1{font-size:1.3rem;margin:0 0 .3rem} p.note{color:#555;font-size:.9rem;margin:.2rem 0 1rem}
 form{display:flex;gap:.6rem;align-items:center;flex-wrap:wrap;margin-bottom:1rem}
 button{padding:.45rem 1.2rem;font-size:1rem;cursor:pointer}
 #status{color:#555} #status.err{color:#b00020}
 .chip{display:inline-block;padding:.1rem .55rem;margin-right:.4rem;border:2px solid var(--c);border-radius:4px;font-weight:600}
 #counts{font-size:1.1rem;margin:.4rem 0 .8rem} #counts b{font-size:1.3rem}
 #view{overflow:auto;max-height:80vh;border:1px solid #ccc;cursor:zoom-in}
 #view img{display:block;margin:0 auto;max-width:100%;max-height:calc(80vh - 2px)}
 #view.zoom{cursor:zoom-out} #view.zoom img{max-width:none;max-height:none}
 table{border-collapse:collapse;margin-top:1rem;font-size:.9rem} td,th{padding:.25rem .7rem;border-bottom:1px solid #ddd;text-align:right}
 td:nth-child(2),th:nth-child(2){text-align:left}
</style></head><body>
<h1>PEST PATROL v2: detect <i>S. titanus</i> (ST) and <i>O. ishidae</i> (OI) on a trap photo</h1>
<p class="note">Legend: {{LEGEND}} Each box shows the class and the model's confidence score (0&ndash;1, not an accuracy).
Boxes are shown above the operating thresholds chosen in cross-validation ({{THRESHOLDS}}). Inference runs on this computer.</p>
<form id="f"><input type="file" name="photo" accept="image/*" required><button type="submit">Detect</button>
<span id="status"></span></form>
<div id="out" hidden><div id="counts"></div>
<div id="view" title="Click to zoom"><img id="img" alt="annotated trap photo"></div>
<table><thead><tr><th>#</th><th>Class</th><th>Confidence</th><th>x1</th><th>y1</th><th>x2</th><th>y2</th></tr></thead>
<tbody id="rows"></tbody></table></div>
<script>
const f=document.getElementById('f'), st=document.getElementById('status'), view=document.getElementById('view');
const out=document.getElementById('out'), file=f.querySelector('input'), btn=f.querySelector('button');
const clear=()=>{out.hidden=true; st.className=''; st.textContent='';};
view.onclick=()=>view.classList.toggle('zoom');
file.onchange=clear;
f.onsubmit=async e=>{
  e.preventDefault();
  const body=new FormData(f);  // before disabling: disabled inputs are not submitted
  clear(); st.textContent='Running the model (a few seconds)...'; file.disabled=btn.disabled=true;
  try{
    const r=await fetch('detect',{method:'POST',body}); const d=await r.json();
    if(!r.ok) throw new Error(d.error||r.statusText);
    document.getElementById('counts').innerHTML=Object.entries(d.counts).map(([k,v])=>`${k}: <b>${v}</b>`).join(' &nbsp; ');
    document.getElementById('img').src=d.image; view.classList.remove('zoom');
    document.getElementById('rows').innerHTML=d.detections.map((x,i)=>
      `<tr><td>${i+1}</td><td>${x.class}</td><td>${x.confidence.toFixed(2)}</td>${x.box.map(v=>`<td>${v}</td>`).join('')}</tr>`).join('');
    out.hidden=false;
    const n=d.detections.length; st.textContent=`${n} insect${n===1?'':'s'}, ${d.width}x${d.height} px, ${d.seconds} s`;
  }catch(err){st.className='err'; st.textContent='Error: '+err.message;}
  finally{file.disabled=btn.disabled=false;}
};
</script></body></html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="ONNX model exported by build_handover.py")
    ap.add_argument("--port", type=int, default=5050)
    args = ap.parse_args()
    if not args.model.is_file():
        sys.exit(f"model not found: {args.model}")
    create_app(args.model).run(host="127.0.0.1", port=args.port, threaded=True)  # this computer only


if __name__ == "__main__":
    main()
