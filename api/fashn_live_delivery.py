"""Launch the admitted live FASHN worker. This module imports no ML stack."""

import asyncio
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SCOPE = ROOT / "outputs/production_acceptance/v13_3_28"


def review_live_fashn(person, garment, background, job_id, *, destination, school_id_profile=None):
    if os.getenv("VSOUL_ENABLE_FASHN_LIVE_REVIEW") != "1":
        raise RuntimeError("The isolated live FASHN engine is disabled")
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", job_id):
        raise ValueError("Invalid job ID")
    if not person or not garment:
        raise ValueError("Two existing image files are required")
    person, garment = Path(person).resolve(), Path(garment).resolve()
    if not person.is_file() or not garment.is_file():
        raise ValueError("Two existing image files are required")
    if re.fullmatch(r"\s*\d{1,3}(\s*,\s*\d{1,3}){2}\s*", background):
        channels = list(map(int, background.split(",")))
        if max(channels) > 255:
            raise ValueError("Invalid RGB value")
        background = "#" + "".join(f"{v:02x}" for v in channels)
    elif not re.fullmatch(r"(?i:white|blue|green|grey|transparent|#[0-9a-f]{6})", background):
        raise ValueError("Invalid background")
    school_runtime = os.getenv("VSOUL_SCHOOL_ID_RUNTIME") == "1"
    scope = SCOPE.with_name("v13_3_29") if school_runtime else SCOPE
    host = scope / ("host/vsoul_v1329_python.exe" if school_runtime else "host/vsoul_v1328_python.exe")
    evidence = scope / "jobs" / job_id
    if not host.is_file() or not (scope / "wfp_probe_events.json").is_file() or not (
        scope / "wfp_temporary_state.json").is_file():
        raise RuntimeError("Live FASHN requires an active isolated WFP scope")
    if evidence.exists():
        raise RuntimeError("Live job directory already exists")
    console = scope / f"{job_id}_worker.log"
    with console.open("xb") as log:
        command = [str(host), "-B", str(ROOT / "scripts/v13_3_28_live.py"), "live", "--person", str(person),
                   "--garment", str(garment), "--output", str(evidence), "--background", background]
        if school_id_profile is not None:
            command.extend(("--school-id-profile", json.dumps(school_id_profile)))
        process = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=900,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if process.returncode:
        raise RuntimeError(f"Live FASHN exited with code {process.returncode}. See {console.name}.")
    result = json.loads((evidence / "live_result.json").read_bytes())
    claim = json.loads((evidence / "generation_claim.json").read_bytes())
    if (result["cached"] is not False or claim["cached"] is not False or result["pid"] != claim["pid"]
            or hashlib.sha256((evidence / "raw.png").read_bytes()).hexdigest() != result["raw"]["sha256"]):
        raise RuntimeError("Missing or invalid live inference receipt")
    candidate = evidence / ("school_id.png" if school_id_profile is not None else "passport.png")
    if not candidate.is_file():
        candidate = evidence / "master.png"
    destination.mkdir(parents=True, exist_ok=True)
    diagnostic = destination / f"{job_id}_fashn_live_review.png"
    with diagnostic.open("xb") as stream:
        stream.write(candidate.read_bytes())
    return diagnostic, result["framing"]


async def complete_live_job(job_id, job, store, *, destination):
    metadata = job["metadata"]
    options = {"school_id_profile": metadata["school_id_profile"]} if "school_id_profile" in metadata else {}
    diagnostic, framing = await asyncio.to_thread(
        review_live_fashn, job.get("input_path"), metadata.get("uniform_path"),
        str(metadata.get("bg_color") or "4,126,246"), job_id, destination=destination, **options,
    )
    if (store.get_job(job_id) or {}).get("status") == "cancelled":
        return
    store.update_job(
        job_id, status="needs_review", stage="needs_review", progress=100,
        message="Live FASHN candidate requires photographic review",
        diagnostic_path=diagnostic.as_posix(), output_path="", result_url="",
        original_filename=job.get("original_filename") or metadata.get("download_name") or "person.png",
        defects=framing.get("reasons", []) or ["photographic_quality_unqualified"],
    )
