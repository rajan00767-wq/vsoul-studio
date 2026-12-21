"""FastAPI routes integrating api/pilot_privacy.py into the commercial pilot workflow."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Response, UploadFile

from api.pilot_privacy import (
    OperatorIdentity,
    assert_tenant_access,
    delete_student_artifacts,
    emit_audit_event,
    enforce_retention_policy,
    require_guardian_authorization,
    tenant_storage_path,
)

router = APIRouter(prefix="/pilot", tags=["pilot-privacy"])

_DEFAULT_STORAGE = Path("outputs/pilot_storage")
_DEFAULT_AUDIT_LOG = Path("outputs/pilot_audit.jsonl")

# Registry of issued operator tokens (populated by deployment/app startup or tests)
_TOKEN_REGISTRY: dict[str, OperatorIdentity] = {}


def get_storage_root() -> Path:
    return Path(os.environ.get("VSOUL_PILOT_STORAGE_DIR", str(_DEFAULT_STORAGE)))


def get_audit_log_path() -> Path:
    return Path(os.environ.get("VSOUL_PILOT_AUDIT_LOG", str(_DEFAULT_AUDIT_LOG)))


def register_operator_token(token: str, identity: OperatorIdentity) -> None:
    _TOKEN_REGISTRY[token] = identity


def clear_operator_tokens() -> None:
    _TOKEN_REGISTRY.clear()


def require_actor(x_pilot_token: str | None = Header(default=None)) -> OperatorIdentity:
    if not x_pilot_token or x_pilot_token not in _TOKEN_REGISTRY:
        raise HTTPException(status_code=401, detail="Authentication required")
    return _TOKEN_REGISTRY[x_pilot_token]


@router.post("/schools/{tenant_id}/upload")
def pilot_upload(
    tenant_id: str,
    job_id: str = Form(...),
    guardian_authorized: bool = Form(False),
    authorization_ref: str = Form(""),
    student_name: str = Form(""),
    image: UploadFile = File(...),
    actor: OperatorIdentity = Depends(require_actor),
):
    try:
        assert_tenant_access(actor, tenant_id, required_roles={"OPERATOR", "SCHOOL_ADMIN", "SYSTEM"})
        auth_ref = require_guardian_authorization(
            {"guardian_authorized": guardian_authorized, "authorization_ref": authorization_ref}
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc

    job_dir = tenant_storage_path(get_storage_root(), tenant_id, job_id)
    job_dir.mkdir(parents=True, exist_ok=True)
    raw_bytes = image.file.read()
    (job_dir / "source.png").write_bytes(raw_bytes)
    (job_dir / "thumbnail.png").write_bytes(raw_bytes[:64])
    (job_dir / "temp_work.tmp").write_bytes(b"tmp")
    (job_dir / "generated_selected.png").write_bytes(raw_bytes)
    meta: dict[str, Any] = {
        "job_id": job_id,
        "tenant_id": tenant_id,
        "authorization_ref": auth_ref,
        "approved": False,
        "student_name": student_name,
    }
    (job_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    emit_audit_event(
        get_audit_log_path(),
        "pilot_upload",
        actor,
        tenant_id,
        {"job_id": job_id, "student_name": student_name, "auth_ref": auth_ref},
    )
    return {"status": "uploaded", "job_id": job_id, "tenant_id": tenant_id}


@router.get("/schools/{tenant_id}/jobs/{job_id}")
def pilot_get_job(tenant_id: str, job_id: str, actor: OperatorIdentity = Depends(require_actor)):
    try:
        assert_tenant_access(actor, tenant_id)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    meta_path = tenant_storage_path(get_storage_root(), tenant_id, job_id) / "metadata.json"
    if not meta_path.is_file():
        raise HTTPException(status_code=404, detail="Job not found")
    return json.loads(meta_path.read_text(encoding="utf-8"))


@router.post("/schools/{tenant_id}/jobs/{job_id}/approve")
def pilot_approve_job(tenant_id: str, job_id: str, actor: OperatorIdentity = Depends(require_actor)):
    try:
        assert_tenant_access(actor, tenant_id, required_roles={"OPERATOR", "SCHOOL_ADMIN"})
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    meta_path = tenant_storage_path(get_storage_root(), tenant_id, job_id) / "metadata.json"
    if not meta_path.is_file():
        raise HTTPException(status_code=404, detail="Job not found")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["approved"] = True
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    emit_audit_event(get_audit_log_path(), "pilot_approve", actor, tenant_id, {"job_id": job_id})
    return {"status": "approved", "job_id": job_id}


@router.get("/schools/{tenant_id}/jobs/{job_id}/export")
def pilot_export_job(tenant_id: str, job_id: str, actor: OperatorIdentity = Depends(require_actor)):
    try:
        assert_tenant_access(actor, tenant_id, required_roles={"OPERATOR", "SCHOOL_ADMIN", "SYSTEM"})
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    job_dir = tenant_storage_path(get_storage_root(), tenant_id, job_id)
    meta_path = job_dir / "metadata.json"
    out_path = job_dir / "generated_selected.png"
    if not meta_path.is_file() or not out_path.is_file():
        raise HTTPException(status_code=404, detail="Job not found")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not meta.get("approved"):
        raise HTTPException(status_code=403, detail="Unapproved image export rejected")
    emit_audit_event(get_audit_log_path(), "pilot_export", actor, tenant_id, {"job_id": job_id})
    return Response(content=out_path.read_bytes(), media_type="image/png")


@router.delete("/schools/{tenant_id}/jobs/{job_id}")
def pilot_delete_job(tenant_id: str, job_id: str, actor: OperatorIdentity = Depends(require_actor)):
    try:
        assert_tenant_access(actor, tenant_id, required_roles={"OPERATOR", "SCHOOL_ADMIN", "SYSTEM"})
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    deleted = delete_student_artifacts(get_storage_root(), tenant_id, job_id)
    emit_audit_event(get_audit_log_path(), "pilot_manual_delete", actor, tenant_id, {"job_id": job_id, "deleted": deleted})
    return {"deleted": deleted, "job_id": job_id}


@router.post("/schools/{tenant_id}/retention/cleanup")
def pilot_retention_cleanup(
    tenant_id: str,
    retention_days: int = 30,
    actor: OperatorIdentity = Depends(require_actor),
):
    try:
        assert_tenant_access(actor, tenant_id, required_roles={"SCHOOL_ADMIN", "SYSTEM"})
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    deleted = enforce_retention_policy(get_storage_root(), tenant_id, retention_days)
    emit_audit_event(get_audit_log_path(), "pilot_retention_cleanup", actor, tenant_id, {"deleted_count": len(deleted)})
    return {"deleted": deleted}
