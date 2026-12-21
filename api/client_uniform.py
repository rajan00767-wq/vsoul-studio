"""Post-generation policy for new session-owned, admitted Studio requests only."""
import hashlib
import os
from pathlib import Path


def enabled():
    return (os.getenv("VSOUL_LOCAL_DESKTOP") == "1" and not os.getenv("VSOUL_PUBLIC_RELEASE_ENABLED")
            and os.getenv("VSOUL_CLIENT_POST_REVIEW", "0") == "0")


def eligible(job):
    meta = job.get("metadata")
    if not enabled() or not isinstance(meta, dict):
        return False
    return bool(
        meta.get("client_direct") is True and meta.get("type") in ("uniform_swap","local_enhance")
        and meta.get("engine") == "qwen-image-edit"
        and job.get("owner_session_hash") and job.get("owner_session_salt")
        and job.get("status") in ("queued", "processing")
        and not any(record.get(key) for record in (job, meta)
                    for key in ("private_qualification", "internal_pilot_authorized", "hold",
                                "review_required", "diagnostic_path", "school_id_operator_review",
                                "identity_validation_hold", "defects", "school_id_review"))
        and all(str(record.get("school_id_delivery_eligible", True)).lower() in ("1", "true")
                for record in (job, meta))
    )


def complete(store, job_id, path, original_name, owner):
    """Publish only the finished file to its owning session, without claiming approval."""
    from api.commercial_release import _verify_public_uniform
    _verify_public_uniform()
    current = store.get_job(job_id, strict=True) or {}
    kind = "enhance" if (current.get("metadata") or {}).get("type") == "local_enhance" else "uniform"
    final = Path(path).resolve(strict=True)
    root = (Path("scratch/client_exports") / job_id).resolve()
    if (final.parent.parent != root or not final.parent.name.startswith("export_")
            or final.name not in {f"qwen_{kind}_{job_id}_{v}.png" for v in ("selected","transparent")}):
        raise ValueError("Expected the finished Studio export for this job")
    digest = hashlib.sha256(final.read_bytes()).hexdigest()
    job = store.get_job(job_id, strict=True) or {}
    if job.get("status") == "cancelled":
        return
    if not eligible(job) or job.get("owner_session_hash") != owner:
        raise RuntimeError("Client job is no longer eligible")
    store.update_job(job_id, strict=True, status="done", stage="done", progress=100,
                     output_path=final.as_posix(), original_filename=original_name,
                     result_url=f"/api/download/{job_id}", message="Portrait ready",
                     school_id_review={"status": "skipped", "candidate_sha256": digest})


def expire_client_files(cutoff):
    """Only touch new direct-client runs, never review or pilot evidence."""
    import re
    import logging
    root = Path(__file__).resolve().parents[1] / "scratch/client_exports"
    if not root.is_dir() or root.resolve() != root:
        return
    for job in root.iterdir():
        if not re.fullmatch(r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}", job.name):
            continue
        if not job.is_dir() or job.resolve() != job:
            continue
        for run in job.glob("export_*"):
            if not run.is_dir() or run.resolve() != run:
                continue
            try:
                marker = run / ".client-expiry"
                if not marker.is_file() or marker.is_symlink() or marker.read_text() != job.name:
                    continue
                items = list(run.iterdir())
                if any(not f.is_file() or f.is_symlink() or f.stat().st_mtime >= cutoff for f in items):
                    continue
                for f in items:
                    if f != marker:
                        f.unlink()
                marker.unlink()
                run.rmdir()
            except (OSError, UnicodeError):
                logging.getLogger(__name__).warning("Unable to expire a managed client run")
