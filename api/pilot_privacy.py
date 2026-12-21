"""Commercial pilot privacy, RBAC, tenant isolation, retention, and audit controls."""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path
import shutil
import time
from typing import Any


VALID_ROLES = {"SCHOOL_ADMIN", "OPERATOR", "SYSTEM"}
_PII_KEYS = {"student_name", "embedding", "face_embedding", "image_bytes", "source_image", "raw_image"}


@dataclass(frozen=True)
class OperatorIdentity:
    operator_id: str
    tenant_id: str
    role: str

    def __post_init__(self) -> None:
        if self.role not in VALID_ROLES:
            raise ValueError(f"Unsupported role: {self.role}")


@dataclass
class SchoolPilotConfig:
    tenant_id: str
    school_name: str
    retention_days: int = 30
    output_size: tuple[int, int] = (600, 800)
    background_rgb: tuple[int, int, int] = (4, 126, 246)
    uniform_reference_sha256: str = ""
    authorized_operators: set[str] = field(default_factory=set)


def assert_tenant_access(actor: OperatorIdentity, target_tenant_id: str, required_roles: set[str] | None = None) -> None:
    """Enforce strict school/tenant isolation and role-based authorization."""
    if actor.role != "SYSTEM" and actor.tenant_id != target_tenant_id:
        raise PermissionError(f"Cross-tenant access denied: {actor.tenant_id} != {target_tenant_id}")
    if required_roles is not None and actor.role not in required_roles:
        raise PermissionError(f"Role {actor.role} lacks required permissions {sorted(required_roles)}")


def tenant_storage_path(storage_root: Path, tenant_id: str, job_id: str) -> Path:
    """Return a path strictly scoped under the tenant's isolated directory."""
    safe_tenant = "".join(c for c in tenant_id if c.isalnum() or c in ("-", "_"))
    safe_job = "".join(c for c in job_id if c.isalnum() or c in ("-", "_"))
    if not safe_tenant or not safe_job:
        raise ValueError("Invalid tenant_id or job_id")
    root_resolved = storage_root.resolve()
    target = (root_resolved / safe_tenant / safe_job).resolve()
    if root_resolved not in target.parents:
        raise PermissionError("Path traversal blocked")
    return target


def require_guardian_authorization(record: dict[str, Any] | None) -> str:
    """Require documented school/guardian authorization before accepting student photos."""
    if not record or not record.get("guardian_authorized") or not record.get("authorization_ref"):
        raise PermissionError("Student/guardian authorization record is required")
    return str(record["authorization_ref"])


def redact_audit_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Strip student PII, raw image bytes, and facial embeddings from audit logs."""
    return {
        k: ("[REDACTED]" if k.lower() in _PII_KEYS else v)
        for k, v in payload.items()
    }


def emit_audit_event(audit_log_path: Path, event_type: str, actor: OperatorIdentity, tenant_id: str, details: dict[str, Any]) -> None:
    """Append a structured, PII-redacted audit record."""
    entry = {
        "ts": round(time.time(), 3),
        "event": event_type,
        "actor_id_hash": sha256(actor.operator_id.encode("utf-8")).hexdigest()[:16],
        "role": actor.role,
        "tenant_id": tenant_id,
        "details": redact_audit_payload(details),
    }
    audit_log_path.parent.mkdir(parents=True, exist_ok=True)
    with audit_log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, sort_keys=True) + "\n")


def delete_student_artifacts(storage_root: Path, tenant_id: str, job_id: str) -> bool:
    """Manually delete all stored student artifacts for a job."""
    job_dir = tenant_storage_path(storage_root, tenant_id, job_id)
    if job_dir.exists():
        shutil.rmtree(job_dir)
        return True
    return False


def enforce_retention_policy(storage_root: Path, tenant_id: str, retention_days: int, *, now: float | None = None) -> list[str]:
    """Delete expired tenant job directories older than `retention_days`."""
    if retention_days < 0:
        raise ValueError("retention_days must be non-negative")
    cutoff = (time.time() if now is None else now) - retention_days * 86400.0
    tenant_dir = (storage_root.resolve() / "".join(c for c in tenant_id if c.isalnum() or c in ("-", "_")))
    deleted: list[str] = []
    if not tenant_dir.is_dir():
        return deleted
    for child in tenant_dir.iterdir():
        if child.is_dir() and child.stat().st_mtime <= cutoff:
            shutil.rmtree(child)
            deleted.append(child.name)
    return deleted
