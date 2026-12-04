"""Select stable, approved outputs for the existing batch ZIP endpoint."""

import hashlib
import json
import logging
import os
from pathlib import Path
import tempfile
import zipfile

logger = logging.getLogger(__name__)


def approved_entries(job_ids, get_job):
    entries, seen = [], set()
    for job_id in job_ids:
        job = get_job(job_id)
        if not job or job.get("status") != "done" or not job.get("output_path"):
            continue
        # Private qualification approvals are never customer delivery entries.
        if str(job.get("private_qualification", "")).lower() in {"true", "1"}:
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


def build_approved_archive(entries, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    added = skipped = 0
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".zip.tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED) as archive:
            for name, path in entries:
                try:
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
