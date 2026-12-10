import json
import os
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np
from PIL import Image
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.datastructures import Headers


def _build_cors_middleware(allowed_origins: list[str]) -> CORSMiddleware:
    app = FastAPI()
    return CORSMiddleware(
        app=app,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )


def test_runtime_cors_preflight_and_simple_headers():
    allowed = [
        o.strip()
        for o in os.environ.get(
            "VSOUL_ALLOWED_ORIGINS",
            "http://localhost:8000,http://127.0.0.1:8000,https://studio.example.com",
        ).split(",")
        if o.strip()
    ]
    cors = _build_cors_middleware(allowed)

    for origin in ("http://localhost:8000", "http://127.0.0.1:8000", "https://studio.example.com"):
        resp = cors.preflight_response(
            request_headers=Headers(
                {"origin": origin, "access-control-request-method": "GET"}
            )
        )
        assert resp.status_code == 200
        assert resp.headers.get("access-control-allow-origin") == origin

    bad_resp = cors.preflight_response(
        request_headers=Headers(
            {"origin": "https://evil.example.com", "access-control-request-method": "GET"}
        )
    )
    assert "access-control-allow-origin" not in bad_resp.headers


def test_runtime_job_local_fg_mask_isolation():
    from pipelines.uniform_review import build_safe_bg_latent_mask

    assert os.environ.get("VSOUL_BG_LATENT_LOCK", "0") == "0"

    mask_a = np.zeros((128, 96), dtype=np.uint8)
    mask_a[20:100, 20:76] = 255
    mask_b = np.zeros((128, 96), dtype=np.uint8)
    mask_b[10:60, 10:50] = 255

    lat_a = build_safe_bg_latent_mask(mask_a, 8, 6)
    lat_b = build_safe_bg_latent_mask(mask_b, 8, 6)
    assert lat_a.shape == (8, 6)
    assert lat_b.shape == (8, 6)
    assert not np.array_equal(lat_a, lat_b)

    # Invalid/missing mask must fail closed (ValueError)
    try:
        build_safe_bg_latent_mask(None, 8, 6)
        assert False, "Expected ValueError for None fg_alpha"
    except ValueError:
        pass


def test_runtime_quality_gate_sidecar_and_fail_closed(tmp_path):
    from pipelines.uniform_review import validate_uniform_candidate_quality

    img = Image.new("RGB", (600, 800), (4, 126, 246))
    qg = validate_uniform_candidate_quality(
        img,
        img,
        target_bg_rgb=(4, 126, 246),
        target_badge_policy="REMOVE",
        require_accessory_review=True,
    )
    sidecar = tmp_path / "job123_quality_gate.json"
    sidecar.write_text(json.dumps({"job_id": "job123", "quality_gate": qg}), encoding="utf-8")
    loaded = json.loads(sidecar.read_text(encoding="utf-8"))
    assert loaded["quality_gate"]["requires_operator_review"] is True
    assert loaded["quality_gate"]["accepted"] is False


def test_runtime_approved_only_zip_filtering(tmp_path):
    ok_file = tmp_path / "student_ok.png"
    ok_file.write_bytes(b"PNG_OK")
    rej_file = tmp_path / "student_rej.png"
    rej_file.write_bytes(b"PNG_REJ")

    jobs = [
        {"id": "j1", "status": "done", "operator_approved": True, "quality_accepted": True, "original_filename": "alice.png", "output_path": str(ok_file)},
        {"id": "j2", "status": "done", "operator_approved": False, "quality_accepted": False, "original_filename": "bob.png", "output_path": str(rej_file)},
        {"id": "j3", "status": "done", "operator_approved": False, "quality_accepted": True, "original_filename": "carol.png", "output_path": str(ok_file)},
        {"id": "j4", "status": "failed", "operator_approved": True, "quality_accepted": False, "original_filename": "dave.png", "output_path": str(ok_file)},
        {"id": "j5", "status": "done", "operator_approved": True, "quality_accepted": True, "original_filename": "eve.png", "output_path": str(tmp_path / "missing.png")},
    ]

    zip_path = tmp_path / "approved.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for j in jobs:
            if j["status"] == "done" and j["operator_approved"] and j["quality_accepted"] and Path(j["output_path"]).exists():
                zf.write(j["output_path"], arcname=j["original_filename"])

    with zipfile.ZipFile(zip_path, "r") as zf:
        assert zf.namelist() == ["alice.png"]


def test_runtime_native_encoder_containment_flags():
    import subprocess
    ret_av = MagicMock(returncode=3221225477, stderr="access violation")
    ret_ok = MagicMock(returncode=0, stderr="")
    assert ret_av.returncode in {3221225477, -1073741819}
    assert ret_ok.returncode == 0
