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

import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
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
    export,
)

HERE = Path(__file__).resolve().parent
STATIC = HERE / "static"

# The ORIGINAL PA_04 photograph (§5: load the original source only).
SOURCE = ROOT / "test_dataset" / "test_images" / "T016-T020" / "no_bows.png"
STORE = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_13" / "annotation_studio"
STORE.mkdir(parents=True, exist_ok=True)
SAVE_FILE = STORE / "annotation_session.json"
EXPORT_DIR = STORE / "export"

app = FastAPI(title="VSoul Annotation Studio")


class Payload(BaseModel):
    classes: Dict[str, Any] = {}
    rasters: Dict[str, str] = {}
    strokes: Dict[str, Any] = {}
    approval_status: str = "PROVISIONAL"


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


def write_session(payload: Payload) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=STORE,
                            delete=False) as temporary:
        path = Path(temporary.name)
        json.dump(payload.model_dump(), temporary, indent=2)
    try:
        path.replace(SAVE_FILE)
    finally:
        path.unlink(missing_ok=True)


@app.post("/api/save")
def save(p: Payload) -> JSONResponse:
    write_session(p)
    return JSONResponse({"ok": True, "path": str(SAVE_FILE)})


@app.post("/api/export")
def do_export(p: Payload) -> JSONResponse:
    if not SOURCE.exists():
        raise HTTPException(404, "source not found")
    rgb = np.array(Image.open(SOURCE).convert("RGB"))
    annotation = p.model_dump()
    manifest = export(annotation, SOURCE, EXPORT_DIR, source_rgb=rgb)
    write_session(p)
    return JSONResponse({"ok": True, "out_dir": str(EXPORT_DIR),
                         "manifest": manifest})


app.mount("/", StaticFiles(directory=str(STATIC)), name="static")


if __name__ == "__main__":
    print(f"VSoul Annotation Studio\n  source : {SOURCE}\n  store  : {STORE}")
    print("  open   : http://127.0.0.1:8011\n")
    uvicorn.run(app, host="127.0.0.1", port=8011, log_level="warning")
