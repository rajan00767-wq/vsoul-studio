"""Select stable, approved outputs for the existing batch ZIP endpoint."""

import hashlib
import json
import logging
import os
from pathlib import Path
import tempfile
import zipfile

from api import session_ownership

logger = logging.getLogger(__name__)


def approved_entries(job_ids, get_job, *, requesting_cookie=None):
    """requesting_cookie is optional and additive: omitting it (every
    existing caller before Session 36) reproduces the exact prior
    behaviour. When a job is a normal Studio uniform_swap job, it is only
    included if requesting_cookie owns it -- this is what prevents a
    mixed-owner ZIP request from exposing another session's photograph;
    every other job type is unaffected (see is_normal_studio_job)."""
    entries, seen = [], set()
    for job_id in job_ids:
        job = get_job(job_id)
        if not job or job.get("status") != "done" or not job.get("output_path"):
            continue
        # Private qualification approvals are never customer delivery entries.
        if str(job.get("private_qualification", "")).lower() in {"true", "1"}:
            continue
        if not session_ownership.require_ownership(requesting_cookie, job):
            continue
        original = job.get("metadata", {}).get("original_filename") or job.get("original_filename")
        stem = Path(original).stem if original else job_id[:8]
        name = f"{stem}.png"
        suffix = 0
        while name.casefold() in seen:
            suffix += 1
            name = f"{stem}_{suffix}.png"
        seen.add(name.casefold())
        entries.append((name, job["output_path"]))
    return entries


def approved_archive_key(entries):
    return hashlib.sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest()[:20]


def build_approved_archive(entries, destination, *, verify_hashes=None):
    """verify_hashes is optional: {path_str: expected_sha256}. When an
    entry's path has a recorded hash, its bytes are read once, verified,
    and (on success) written with writestr from that same buffer -- so
    verification and the delivered bytes can never diverge. An entry with
    no recorded hash (every pre-Session-36 caller, and any non-uniform_swap
    job today) falls back to the original write-from-disk behaviour,
    unchanged."""
    verify_hashes = verify_hashes or {}
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    added = skipped = 0
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".zip.tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED) as archive:
            for name, path in entries:
                try:
                    expected = verify_hashes.get(str(path))
                    if expected is not None:
                        data = Path(path).read_bytes()
                        if not data:
                            skipped += 1
                            continue
                        if hashlib.sha256(data).hexdigest() != expected:
                            logger.warning("Rejecting ZIP entry %s: approved-artifact hash mismatch", name)
                            skipped += 1
                            continue
                        archive.writestr(name, data)
                    else:
                        if not Path(path).stat().st_size:
                            skipped += 1
                            continue
                        archive.write(path, arcname=name)
                    added += 1
                except (OSError, ValueError) as exc:
                    logger.warning("Skipping ZIP entry %s: %s", name, exc)
                    skipped += 1
        if added:
            os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return added, skipped
