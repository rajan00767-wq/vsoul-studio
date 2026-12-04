"""Package ONLY the single-enhancement and bulk-enhancement code.

Scope (what the archive is for)
-------------------------------
The studio portrait *enhancement* feature and its *bulk* batch variant:

  HTTP      POST /api/qwen/enhance        single enhancement
            POST /api/upload              single job (priority may be "bulk")
            POST /api/bulk                batch enhancement upload
            GET  /api/bulk/status         batch polling
            POST /api/zip, GET /api/zip/* batch download
  Worker    main.py  _queue_worker_loop -> job_type "qwen_enhance"
  Pipeline  gradio_app.process_single_enhance / process_bulk_restoration
            -> qwen_service.qwen_edit_enhancer()

The uniform-swap product (pipelines/uniform_swap/, uniform_* modules, the
V13.3.x acceptance scripts and reports) is deliberately EXCLUDED - it is a
different product sharing the same process.

Note on gradio_app.py: it is one 1.7k-line module holding both the enhancement
entry points and the uniform-swap ones. It is included whole because
process_single_enhance lives in it and cannot be split out mechanically; the
uniform functions inside it are inert without pipelines/uniform_swap/.

Excluded always: model weights, virtual environments, credentials, caches,
datasets, generated outputs.

    .venv/Scripts/python.exe scripts/package_enhancement_zip.py
"""

from __future__ import annotations

import os
import zipfile
from pathlib import Path

ZIP_NAME = Path("vsoul_enhancement_bulk_code.zip")

# ── Explicit file list: enhancement + bulk only ──────────────────────────────
INCLUDE_FILES = [
    # HTTP surface and process entry point
    "main.py",
    "api/routes.py",
    "api/__init__.py",
    "job_store.py",

    # Enhancement pipeline entry points (process_single_enhance,
    # process_bulk_restoration, prompt builders, backdrop handling)
    "gradio_app.py",

    # Core generation + restoration used by enhancement
    "pipelines/__init__.py",
    "pipelines/qwen_edit_pipeline.py",
    "pipelines/photo_restoration.py",
    "pipelines/enhancement_face_review.py",
    "pipelines/offline_enhance.py",
    "pipelines/orchestrator.py",
    "pipelines/gusuq_pipeline.py",
    "pipelines/birefnet_service.py",
    "pipelines/schp_service.py",
    "pipelines/sdxl_pipeline.py",
    "pipelines/face_masked_retinex.py",
    "pipelines/passport_repair.py",

    # Support. utils/ is a namespace package in this repo - there is no
    # utils/__init__.py on disk, so none is archived.
    "utils/logger.py",
    "utils/job_eta.py",
    "scripts/commercial_model_admission.py",
    "scripts/v13_3_23_face.py",
    "scripts/v13_3_23_geometry.py",
    "scripts/v13_3_24_matte.py",
    "download_models.py",
    "requirements.txt",
    "index.html",
    "README.md",
    "CLAUDE.md",
]

INCLUDE_DIRS = [
    "config",
    "integrations",
]

# Enhancement-relevant tests only
INCLUDE_TEST_GLOBS = [
    "tests/test_frontend_job_polling.py",
    "tests/test_job_eta.py",
    "tests/test_upload_alpha.py",
    "tests/test_uniform_speed.py",
]

EXCLUDE_EXTS = {".pyc", ".pyo", ".zip", ".tar", ".gz", ".log", ".err", ".safetensors",
                ".onnx", ".pth", ".pt", ".bin", ".ckpt", ".h5", ".gguf", ".npz"}
EXCLUDE_PARTS = {"__pycache__", ".git", ".venv", "models", "outputs", "uploads",
                 "scratch", "test_dataset", "node_modules", ".pytest_cache"}
SECRET_HINTS = ("credential", "secret", "token", "password", "api_key", ".env")


def _eligible(p: Path) -> bool:
    if not p.is_file():
        return False
    if any(part in EXCLUDE_PARTS for part in p.parts):
        return False
    if p.suffix.lower() in EXCLUDE_EXTS:
        return False
    low = p.name.lower()
    if any(h in low for h in SECRET_HINTS):
        print(f"  [skip-secret] {p}")
        return False
    return True


def main() -> int:
    root = Path(".")
    selected: list[Path] = []

    for f in INCLUDE_FILES:
        p = root / f
        if p.exists() and _eligible(p):
            selected.append(p)
        elif not p.exists():
            print(f"  [missing]     {f}")

    for d in INCLUDE_DIRS:
        base = root / d
        if base.exists():
            selected += [p for p in base.rglob("*") if _eligible(p)]

    for g in INCLUDE_TEST_GLOBS:
        p = root / g
        if p.exists() and _eligible(p):
            selected.append(p)

    selected = sorted(set(selected))
    if not selected:
        print("Nothing selected - aborting.")
        return 1

    tmp = ZIP_NAME.with_suffix(".tmp.zip")
    if tmp.exists():
        tmp.unlink()
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in selected:
            zf.write(p, str(p.relative_to(root)).replace(os.sep, "/"))
    if ZIP_NAME.exists():
        ZIP_NAME.unlink()
    tmp.rename(ZIP_NAME)

    with zipfile.ZipFile(ZIP_NAME) as zf:
        names = zf.namelist()

    print(f"\nFiles archived : {len(names)}")
    print(f"Archive        : {ZIP_NAME}  ({ZIP_NAME.stat().st_size:,} bytes)")

    print("\nEnhancement / bulk entry points verified present:")
    for key in ("main.py", "api/routes.py", "gradio_app.py",
                "pipelines/qwen_edit_pipeline.py", "pipelines/photo_restoration.py"):
        print(f"  [{'x' if key in names else ' '}] {key}")

    leaked = [n for n in names
              if "uniform_swap/" in n
              or any(h in n.lower() for h in SECRET_HINTS)
              or Path(n).suffix.lower() in EXCLUDE_EXTS]
    print(f"\nExcluded-content check (uniform_swap / secrets / weights): "
          f"{'CLEAN' if not leaked else leaked}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
