"""Launch the admitted live FASHN worker. This module imports no ML stack."""

import asyncio
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
from threading import RLock

ROOT = Path(__file__).resolve().parents[1]
SCOPE = ROOT / "outputs/production_acceptance/v13_3_28"
_resident = None
_resident_lock = RLock()


def close_resident():
    global _resident
    with _resident_lock:
        process, _resident = _resident, None
        if process is not None:
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def _dispatch_resident(host, scope, evidence, payload):
    global _resident
    with _resident_lock:
        if _resident is None or _resident.poll() is not None:
            close_resident()
            with (scope / "resident_worker.log").open("ab") as log:
                _resident = subprocess.Popen(
                    [str(host), "-B", str(ROOT / "scripts/v13_3_28_live.py"), "resident"],
                    cwd=ROOT, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
        try:
            _resident.stdin.write(json.dumps(payload).encode("utf-8") + b"\n")
            _resident.stdin.flush()
            deadline = time.monotonic() + 900
            while time.monotonic() < deadline:
                try:
                    return json.loads((evidence / "live_result.json").read_bytes())
                except (FileNotFoundError, json.JSONDecodeError):
                    if _resident.poll() is not None:
                        error = evidence.with_suffix(".failure.json")
                        detail = json.loads(error.read_bytes())["error"] if error.exists() else "host exited"
                        raise RuntimeError(f"Resident FASHN failed: {detail}")
                time.sleep(.2)
            raise TimeoutError("Resident FASHN job timed out")
        except Exception:
            close_resident()
            raise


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
    phase1_manifest = os.getenv("VSOUL_PHASE1_INTAKE_MANIFEST")
    if phase1_manifest:
        from api.school_id_phase1 import reviewed_source_file

        reviewed_source_file(person, phase1_manifest)
    if re.fullmatch(r"\s*\d{1,3}(\s*,\s*\d{1,3}){2}\s*", background):
        channels = list(map(int, background.split(",")))
        if max(channels) > 255:
            raise ValueError("Invalid RGB value")
        background = "#" + "".join(f"{v:02x}" for v in channels)
    elif not re.fullmatch(r"(?i:white|blue|green|grey|transparent|#[0-9a-f]{6})", background):
        raise ValueError("Invalid background")
    version = {"1": "29", "30": "30", "32": "32"}.get(os.getenv("VSOUL_SCHOOL_ID_RUNTIME"), "28")
    scope = SCOPE.with_name(f"v13_3_{version}")
    host = scope / f"host/vsoul_v13{version}_python.exe"
    evidence = scope / "jobs" / job_id
    if not host.is_file() or not (scope / "wfp_probe_events.json").is_file() or not (
        scope / "wfp_temporary_state.json").is_file():
        raise RuntimeError("Live FASHN requires an active isolated WFP scope")
    if evidence.exists():
        raise RuntimeError("Live job directory already exists")
    if os.getenv("VSOUL_FASHN_RESIDENT") == "1":
        result = _dispatch_resident(host, scope, evidence, {"person": str(person), "garment": str(garment),
                                    "output": str(evidence), "background": background, "school": school_id_profile})
    else:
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
    if not candidate.is_file() and result.get("delivery_eligible") is False:
        candidate = evidence / "raw.png"
    destination.mkdir(parents=True, exist_ok=True)
    diagnostic = destination / f"{job_id}_fashn_live_review.png"
    with diagnostic.open("xb") as stream:
        stream.write(candidate.read_bytes())
    framing = result["framing"]
    if "delivery_eligible" in result:
        framing["delivery_eligible"] = result["delivery_eligible"]
    return diagnostic, framing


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
        **({"school_id_delivery_eligible": framing["delivery_eligible"]} if "delivery_eligible" in framing else {}),
    )
