"""VSoul Annotation Studio — local FastAPI backend.

EVALUATION ONLY. Serves the original source photograph for human annotation,
persists polygons, and exports native-resolution masks.

Deliberately imports NOTHING from `pipelines/`: ground truth must never be
seeded from, or validated against, a model prediction.

Start (Windows):

    .venv\\Scripts\\python.exe -m tools.annotation_studio.server

then open http://127.0.0.1:8011
"""
from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.annotation_studio.rasterize import (  # noqa: E402
    LEAF_CLASSES, Shape, export, rasterize_shapes,
)

HERE = Path(__file__).resolve().parent
STATIC = HERE / "static"

# The ORIGINAL PA_04 photograph (§5: load the original source only).
SOURCE = ROOT / "test_dataset" / "test_images" / "T016-T020" / "no_bows.png"
STORE = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_13" / "annotations_human"
STORE.mkdir(parents=True, exist_ok=True)
SAVE_FILE = STORE / "annotation_session.json"
EXPORT_DIR = STORE / "export"

app = FastAPI(title="VSoul Annotation Studio")


class Payload(BaseModel):
    classes: Dict[str, Any] = {}
    rasters: Dict[str, str] = {}
    approval_status: str = "PROVISIONAL"


def _decode_raster(data_url: str, size) -> np.ndarray:
    """Decode a canvas dataURL into a boolean mask at source resolution."""
    b64 = data_url.split(",", 1)[-1]
    im = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGBA")
    if im.size != size:
        im = im.resize(size, Image.NEAREST)
    return np.array(im)[:, :, 3] > 10


def _merge(payload: Payload, size) -> Dict[str, Any]:
    """Convert brush rasters into polygon contours so one format is exported.

    Brush strokes are traced to contours rather than stored as bitmaps, so the
    saved annotation is a single editable polygon document.
    """
    import cv2

    classes: Dict[str, Any] = {k: list(v) for k, v in (payload.classes or {}).items()}
    for cls, url in (payload.rasters or {}).items():
        if cls not in LEAF_CLASSES:
            continue
        mask = _decode_raster(url, size)
        if not mask.any():
            continue
        cont, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        shapes = classes.setdefault(cls, [])
        for c in cont:
            pts = c.reshape(-1, 2)
            if len(pts) >= 3:
                shapes.append({"points": [[float(x), float(y)] for x, y in pts],
                               "holes": []})
    return {"classes": classes, "approval_status": payload.approval_status}


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (STATIC / "index.html").read_text(encoding="utf-8")


@app.get("/api/source")
def source_meta() -> JSONResponse:
    if not SOURCE.exists():
        raise HTTPException(404, f"source not found: {SOURCE}")
    with Image.open(SOURCE) as im:
        w, h = im.size
    return JSONResponse({"name": SOURCE.name, "width": w, "height": h,
                         "path": str(SOURCE)})


@app.get("/api/source/image")
def source_image() -> FileResponse:
    if not SOURCE.exists():
        raise HTTPException(404, "source not found")
    return FileResponse(SOURCE, media_type="image/png")


@app.get("/api/annotation")
def get_annotation() -> JSONResponse:
    if SAVE_FILE.exists():
        return JSONResponse(json.loads(SAVE_FILE.read_text(encoding="utf-8")))
    return JSONResponse({"classes": {}, "rasters": {},
                         "approval_status": "PROVISIONAL"})


@app.post("/api/save")
def save(p: Payload) -> JSONResponse:
    SAVE_FILE.write_text(json.dumps(p.model_dump(), indent=2), encoding="utf-8")
    return JSONResponse({"ok": True, "path": str(SAVE_FILE)})


@app.post("/api/export")
def do_export(p: Payload) -> JSONResponse:
    if not SOURCE.exists():
        raise HTTPException(404, "source not found")
    rgb = np.array(Image.open(SOURCE).convert("RGB"))
    h, w = rgb.shape[:2]
    annotation = _merge(p, (w, h))
    manifest = export(annotation, SOURCE, EXPORT_DIR, source_rgb=rgb)
    SAVE_FILE.write_text(json.dumps(p.model_dump(), indent=2), encoding="utf-8")
    return JSONResponse({"ok": True, "out_dir": str(EXPORT_DIR),
                         "manifest": manifest})


app.mount("/", StaticFiles(directory=str(STATIC)), name="static")


if __name__ == "__main__":
    print(f"VSoul Annotation Studio\n  source : {SOURCE}\n  store  : {STORE}")
    print("  open   : http://127.0.0.1:8011\n")
    uvicorn.run(app, host="127.0.0.1", port=8011, log_level="warning")
