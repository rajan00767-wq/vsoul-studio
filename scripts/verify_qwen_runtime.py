"""Limited-token Windows evidence runner. It never clears a release gate or runs diffusion."""

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import time
from urllib.request import ProxyHandler, build_opener
from uuid import uuid4


def write(directory, name, value):
    (directory / name).write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def assert_external_denied():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(5)
        try:
            probe.connect(("1.1.1.1", 443))
        except OSError as error:
            if getattr(error, "winerror", None) != 10013:
                raise RuntimeError(f"External probe did not return a policy denial: {error}") from error
            return {"destination": "1.1.1.1:443", "winerror": error.winerror}
    raise RuntimeError("The dedicated Python executable reached the external probe")


def wait_for(check, child, timeout=90):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if child.poll() is not None:
            raise RuntimeError(f"Application process terminated with code {child.returncode}")
        try:
            result = check()
            if result:
                return result
        except OSError:
            pass
        time.sleep(0.25)
    raise RuntimeError("Timed out waiting for the application")


def serve(config_path):
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    evidence = Path(config["evidence"])
    audit_stream = (evidence / "application_audit.jsonl").open("x", encoding="utf-8")
    restricted = {"insightface", "fashn_human_parser", "gfpgan", "codeformer"}

    def audit(event, args):
        entry = None
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            path = os.fsdecode(args[0])
            if re.search(r"\.(onnx|task|gguf|safetensors|pt|pth|bin)$", path, re.I):
                entry = {"event": "weight_open_attempt", "path": path}
                if any(name in path.lower() for name in ("license-quarantine", "buffalo_l", "schp", "catvton", "inswapper")):
                    entry["blocked"] = True
        elif event == "import" and args[0].split(".")[0] in restricted:
            entry = {"event": "restricted_import", "module": args[0], "blocked": True}
        elif event == "socket.connect":
            entry = {"event": "socket_connect", "address": repr(args[1])}
        elif event == "subprocess.Popen":
            entry = {"event": "subprocess", "executable": str(args[0])}
        if entry:
            audit_stream.write(json.dumps(entry) + "\n")
            audit_stream.flush()
            if entry.get("blocked"):
                raise RuntimeError(f"Restricted runtime attempt: {entry}")

    sys.addaudithook(audit)
    import job_store
    import uvicorn

    job_store.REDIS_URL = f"redis://127.0.0.1:6379/{config['redis_database']}"
    uvicorn.run("main:app", host="127.0.0.1", port=config["port"])


def run(config_path):
    import redis
    import psutil

    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    root, evidence = Path(config["root"]), Path(config["evidence"])
    if not os.path.samefile(sys.executable, config["worker"]):
        raise RuntimeError(f"Unexpected runtime executable: {sys.executable}")
    denial = assert_external_denied()
    subprocess_denial = subprocess.run(
        [sys.executable, __file__, "--denial"], check=True, capture_output=True, text=True, timeout=15,
    )
    write(evidence, "python_egress.json", {"parent": denial, "actual_child": json.loads(subprocess_denial.stdout)})
    if config.get("gpu_local_use_review"):
        from scripts.qwen_gpu_load_preflight import preflight

        preflight(Path(config["gpu_local_use_review"]), evidence)
        return
    db = redis.Redis(host="127.0.0.1", port=6379, db=config["redis_database"], socket_timeout=2)
    if not db.ping() or db.dbsize():
        raise RuntimeError("Start local Redis and select an empty nonzero database")
    port = config["port"]
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", port))
    url = f"http://127.0.0.1:{port}/"
    opener = build_opener(ProxyHandler({}))
    with (evidence / "application.log").open("wb") as log:
        child = subprocess.Popen([sys.executable, __file__, "--serve", str(config_path)],
                                 cwd=root, stdout=log, stderr=subprocess.STDOUT)
        try:
            def frontend():
                with opener.open(url, timeout=2) as response:
                    return response.status == 200

            wait_for(frontend, child)
            browser = [
                config["browser"], "--headless=new", "--disable-gpu", "--no-first-run",
                "--disable-background-networking", "--no-proxy-server",
                "--dump-dom",
            ]
            page = subprocess.run([*browser, f"--user-data-dir={evidence / 'edge_local'}", url],
                                  capture_output=True, timeout=45)
            if page.returncode or b"uniform-collar-type" not in page.stdout:
                raise RuntimeError("Edge did not render the real application")
            denied = subprocess.run([*browser, f"--user-data-dir={evidence / 'edge_external'}", "https://1.1.1.1/"],
                                    capture_output=True, timeout=45)
            if b"ERR_NETWORK_ACCESS_DENIED" not in denied.stdout + denied.stderr:
                raise RuntimeError("Edge did not report an explicit OS network access denial")
            write(evidence, "browser_egress.json", {"loopback": url, "rendered": True, "external_denial": "ERR_NETWORK_ACCESS_DENIED"})

            env = dict(os.environ)
            env["PYTHONPATH"] = str(root)
            from api.commercial_release import _REQUIRED_OFFLINE_ARTIFACTS

            absent = evidence / "isolated_missing_artifact"
            absent.mkdir()
            originals = {path: digest(root / path) for path in _REQUIRED_OFFLINE_ARTIFACTS}
            for path in _REQUIRED_OFFLINE_ARTIFACTS[1:]:
                target = absent / path
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(root / path, target)
            check = subprocess.run(
                [sys.executable, __file__, "--missing"], cwd=absent, env=env,
                capture_output=True, text=True, timeout=30, check=True,
            )
            missing = json.loads(check.stdout)
            if missing["missing_artifacts"] != [_REQUIRED_OFFLINE_ARTIFACTS[0].as_posix()]:
                raise RuntimeError(f"Expected exactly one unavailable artifact: {missing}")
            if any(digest(root / path) != sha256 for path, sha256 in originals.items()):
                raise RuntimeError("A provisioned artifact changed during the isolated check")
            write(evidence, "missing_artifact.json", missing)

            # Exercise the actual worker without inventing a local authorization.
            import job_store
            job_store.REDIS_URL = f"redis://127.0.0.1:6379/{config['redis_database']}"
            job_id = str(uuid4())
            job_store.create_job(job_id, {"job_id": job_id, "status": "queued",
                                          "metadata": {"type": "qwen_uniform_internal_qualification"}})
            job_store.push_to_queue_priority(job_id)
            def failed_job():
                job = job_store.get_job(job_id) or {}
                return job if job.get("status") == "failed" else None

            job = wait_for(failed_job, child, 30)
            if not job.get("error_message", "").startswith("QUALIFICATION_BLOCKED"):
                raise RuntimeError(f"Unexpected worker outcome: {job}")
            write(evidence, "redis_worker.json", job)
            observations = [
                json.loads(line)
                for line in (evidence / "application_audit.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            if any(item.get("blocked") for item in observations):
                raise RuntimeError("A restricted import or model-open attempt was intercepted. See application_audit.jsonl")
            proc = psutil.Process(child.pid)
            modules = sorted({mapping.path for mapping in proc.memory_maps()
                              if mapping.path.lower().endswith((".exe", ".dll", ".pyd"))})
            write(evidence, "cold_application.json", {
                "status": "application_started_under_verified_egress_denial",
                "python": sys.executable, "python_sha256": digest(sys.executable),
                "edge_sha256": digest(config["browser"]), "native_modules_mapped": modules,
                "observed_model_open_attempts": [item["path"] for item in observations
                                                 if item["event"] == "weight_open_attempt"],
                "qwen_weight_initialization": "blocked_pending_local_admission",
                "qwen_inference_calls": 0,
            })
        finally:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


if __name__ == "__main__":
    if sys.argv[1] == "--denial":
        print(json.dumps(assert_external_denied()))
    elif sys.argv[1] == "--serve":
        serve(Path(sys.argv[2]))
    elif sys.argv[1] == "--missing":
        import asyncio
        from fastapi import HTTPException
        from api.commercial_release import _REQUIRED_OFFLINE_ARTIFACTS, require_model_workflow_release

        try:
            asyncio.run(require_model_workflow_release())
        except HTTPException as error:
            if error.status_code != 403:
                raise
            absent = [p.as_posix() for p in _REQUIRED_OFFLINE_ARTIFACTS if not p.is_file()]
            print(json.dumps({"status": error.status_code, "detail": error.detail,
                              "missing_artifacts": absent, "original_files_moved": False}))
        else:
            raise RuntimeError("The missing-artifact release check did not fail closed")
    else:
        run(Path(sys.argv[1]))
