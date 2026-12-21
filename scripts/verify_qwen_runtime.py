"""Limited-token Windows verification and authorized private qualification runner."""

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
from uuid import UUID, uuid4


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


def run_photo(config, evidence):
    import asyncio
    import secrets

    import psutil
    import redis

    from scripts.commercial_model_admission import offline_environment

    os.environ.update(offline_environment())
    job_ids = [str(UUID(config["photo_job_id"]))]
    if config.get("warm_photo_job_id"):
        job_ids.append(str(UUID(config["warm_photo_job_id"])))
    if len(set(job_ids)) != len(job_ids):
        raise RuntimeError("Cold and warm jobs must have distinct permits")
    jobs = []
    for job_id in job_ids:
        directory = Path(config["root"]) / "scratch" / "uniform_qualification" / job_id
        authorization = directory / "authorization.json"
        grant = json.loads(authorization.read_bytes())
        conditional = grant.get("conditional_operator_authorization") or {}
        if (grant["job_id"] != job_id or conditional.get("max_inferences") != 1
                or conditional.get("private") is not True or not conditional.get("operator")
                or (directory / "consumed").exists() or (directory / "terminal_receipt.json").exists()):
            raise RuntimeError("An unconsumed private authorization is required for each job")
        jobs.append((job_id, directory, authorization, grant))
    if len(jobs) == 2:
        first, second = (entry[3] for entry in jobs)
        pinned = ("runtime_sha256", "source_sha256", "original_portrait_sha256", "reference_sha256",
                  "garment_detail_sha256", "seed", "steps", "direct_studio_background",
                  "accessory_states", "uniform_specification", "generation_setup", "original_upload")
        if any(first.get(key) != second.get(key) for key in pinned) or first.get("original_upload") is not True:
            raise RuntimeError("Benchmark permits must bind identical reviewed inputs and settings")
        os.environ["VSOUL_STUDIO_RESIDENT_QUALIFICATION"] = "1"

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    password = secrets.token_hex(32)
    with (evidence / "redis.log").open("x", encoding="utf-8") as log:
        server = subprocess.Popen(
            [config["redis_executable"], "--bind", "127.0.0.1", "--port", str(port),
             "--save", "", "--appendonly", "no", "--dir", str(evidence), "--requirepass", password],
            stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        try:
            db = redis.Redis(host="127.0.0.1", port=port, password=password,
                             db=config["redis_database"], socket_timeout=2, decode_responses=True)

            def redis_ready():
                try:
                    return db.ping()
                except redis.ConnectionError:
                    return False

            wait_for(redis_ready, server, timeout=15)
            if db.config_get("bind").get("bind") != "127.0.0.1" or db.dbsize():
                raise RuntimeError("Qualification Redis must be an empty loopback-only instance")
            import job_store
            job_store.REDIS_URL = f"redis://:{password}@127.0.0.1:{port}/{config['redis_database']}"
            import main
            from pipelines.qwen_uniform_qualification import inspect_qualification
            from scripts.queue_qwen_uniform_qualification import main as submit

            if not job_store.health_check():
                raise RuntimeError("The application worker cannot connect to qualification Redis")
            async def submit_one(job_id, directory, authorization, grant):
                execution = {
                    "job_id": job_id, "worker": sys.executable, "worker_pid": os.getpid(),
                    "python_sha256": digest(sys.executable), "redis_bind": "127.0.0.1",
                    "redis_port": port, "redis_worker_connected": True, "customer_delivery": False,
                    "process_rss_before_job": psutil.Process().memory_info().rss,
                }
                write(directory, "worker_execution.json", execution)
                write(evidence, "photographic_execution.json", execution)
                grant.update(operator_authorized=True, expires_at=time.time() + 300,
                             review_status="Activated for one private execution")
                tmp = authorization.with_suffix(".tmp")
                tmp.write_text(json.dumps(grant, indent=2) + "\n", encoding="utf-8")
                tmp.replace(authorization)
                try:
                    permit = inspect_qualification(job_id)
                    if not grant.get("original_upload"):
                        sys.argv = ["queue_qwen_uniform_qualification", job_id]
                        submit()
                    else:
                        import io
                        from fastapi import UploadFile
                        from api.private_operator import issue_grant
                        from api.private_review import submit_private_qualification

                        token = issue_grant(job_id, ["execute"],
                                            operator=grant["conditional_operator_authorization"]["operator"])
                        name = grant["image_use_confirmation"]["original_filename"]
                        original = directory / "original_portrait.png"
                        await submit_private_qualification(
                            job_id, UploadFile(io.BytesIO(original.read_bytes()), filename=name),
                            UploadFile(io.BytesIO(permit.reference.read_bytes()), filename="reference.png"),
                            grant["direct_studio_background"], 600, 800, token,
                        )
                except Exception:
                    grant.update(operator_authorized=False, expires_at=0)
                    tmp.write_text(json.dumps(grant, indent=2) + "\n", encoding="utf-8")
                    tmp.replace(authorization)
                    raise

            async def monitor_one(worker, job_id, directory):
                # The terminal receipt lived only in Redis, so a single unanswered
                # read lost it for good: Q05 generated correctly, the monitor read
                # None mid-diffusion and died, and redis_result.json was never
                # written for a job that had in fact succeeded. The worker now
                # records every terminal state to disk as it happens, so the
                # receipt survives independently of whether the monitor can read
                # Redis at that instant.
                terminal_receipt = directory / "terminal_receipt.json"
                terminal_states = {"qualification_review", "failed", "cancelled"}

                def record_terminal(record):
                    """Persist the first terminal state seen. Idempotent."""
                    if not record or record.get("status") not in terminal_states:
                        return False
                    if not terminal_receipt.exists():
                        tmp = terminal_receipt.with_suffix(".tmp")
                        tmp.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
                        tmp.replace(terminal_receipt)
                    return True

                original_update = job_store.update_job

                def update_and_record(jid, **fields):
                    original_update(jid, **fields)
                    if jid == job_id and fields.get("status") in terminal_states:
                        # Build the receipt from the fields written, not from a
                        # follow-up read, so it cannot depend on Redis answering.
                        record_terminal({"job_id": jid, **fields})

                job_store.update_job = update_and_record

                process = psutil.Process()
                peak_rss = peak_gpu = None
                unavailable = 0
                try:
                    while True:
                        try:
                            current = job_store.get_job(job_id, strict=True)
                        except job_store.JobStoreUnavailable:
                            # Redis is busy, not empty. Keep waiting; the
                            # on-disk receipt is the authority on completion.
                            unavailable += 1
                            current = None
                        rss = process.memory_info().rss
                        for child in process.children(recursive=True):
                            if child.pid != server.pid:
                                try:
                                    rss += child.memory_info().rss
                                except psutil.NoSuchProcess:
                                    pass
                        peak_rss = max(peak_rss or 0, rss)
                        if shutil.which("nvidia-smi"):
                            sample = await asyncio.to_thread(
                                subprocess.run, ["nvidia-smi", "--query-gpu=memory.used",
                                                 "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, timeout=10,
                                creationflags=subprocess.CREATE_NO_WINDOW,
                            )
                            values = sample.stdout.splitlines()
                            if sample.returncode == 0 and values and values[0].strip().isdigit():
                                peak_gpu = max(peak_gpu or 0, int(values[0]))
                        write(directory, "execution_memory.json", {
                            "peak_process_tree_rss_bytes_sampled": peak_rss,
                            "peak_device_used_mib_sampled": peak_gpu,
                            "job_store_unavailable_polls": unavailable,
                        })
                        record_terminal(current)
                        if terminal_receipt.exists():
                            receipt = json.loads(terminal_receipt.read_bytes())
                            if current:
                                write(directory, "redis_result.json", current)
                            status = receipt["status"]
                            # A missing or non-review terminal state is a
                            # failure, never a pass. Private outputs must also
                            # stay unpublished: a result_url or output_path on
                            # a qualification job means it escaped review.
                            if (status != "qualification_review" or receipt.get("result_url")
                                    or receipt.get("output_path")):
                                raise RuntimeError(f"Private qualification ended with {status}")
                            return
                        if worker.done():
                            # The worker stopped without any terminal state.
                            # Never report success from silence.
                            raise RuntimeError(
                                "Worker stopped before recording a terminal job state")
                        await asyncio.sleep(0.5)
                finally:
                    job_store.update_job = original_update

            async def run_jobs():
                worker = asyncio.create_task(main._queue_worker_loop())
                try:
                    for job_id, directory, authorization, grant in jobs:
                        await submit_one(job_id, directory, authorization, grant)
                        await monitor_one(worker, job_id, directory)
                finally:
                    worker.cancel()
                    await worker
                    if len(jobs) == 2:
                        from pipelines.qwen_studio_background import close_qualification_pipeline

                        await asyncio.to_thread(close_qualification_pipeline)
                    write(evidence, "worker_shutdown.json", {"worker_pid": os.getpid(), "queue_worker_stopped": worker.done()})

            asyncio.run(run_jobs())
        finally:
            server.terminate()
            server.wait(timeout=10)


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
    if config.get("photo_job_id"):
        run_photo(config, evidence)
        return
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

            control = subprocess.run(
                [sys.executable, __file__, "--check-pilot-artifacts"], cwd=root, env=env,
                capture_output=True, text=True, timeout=30, check=True,
            )
            control_result = json.loads(control.stdout)
            if control_result["status"] != 200 or control_result["missing_artifacts"]:
                raise RuntimeError(f"Provisioned pilot artifact control failed: {control_result}")
            absent = evidence / "isolated_missing_artifact"
            absent.mkdir()
            originals = {path: digest(root / path) for path in _REQUIRED_OFFLINE_ARTIFACTS}
            for path in _REQUIRED_OFFLINE_ARTIFACTS[1:]:
                target = absent / path
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(root / path, target)
            check = subprocess.run(
                [sys.executable, __file__, "--check-pilot-artifacts"], cwd=absent, env=env,
                capture_output=True, text=True, timeout=30, check=True,
            )
            missing = json.loads(check.stdout)
            if (missing["status"] != 403 or
                    missing["missing_artifacts"] != [_REQUIRED_OFFLINE_ARTIFACTS[0].as_posix()]):
                raise RuntimeError(f"Expected exactly one unavailable artifact: {missing}")
            if any(digest(root / path) != sha256 for path, sha256 in originals.items()):
                raise RuntimeError("A provisioned artifact changed during the isolated check")
            write(evidence, "missing_artifact.json", {**missing, "provisioned_control": control_result})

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
    elif sys.argv[1] == "--check-pilot-artifacts":
        import asyncio
        import secrets
        from types import SimpleNamespace
        from fastapi import HTTPException
        from api.commercial_release import _REQUIRED_OFFLINE_ARTIFACTS, require_internal_pilot_release

        # Exercise the same pilot dependency in this isolated subprocess, with
        # no HTTP listener, queue submission or public release flag.
        token = secrets.token_urlsafe()
        os.environ["VSOUL_PUBLIC_RELEASE_ENABLED"] = "0"
        os.environ["VSOUL_INTERNAL_PILOT_ENABLED"] = "1"
        os.environ["VSOUL_INTERNAL_PILOT_TOKEN"] = token
        request = SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"),
                                  headers={"X-VSoul-Pilot-Auth": token}, state=SimpleNamespace())
        absent = [p.as_posix() for p in _REQUIRED_OFFLINE_ARTIFACTS if not p.is_file()]
        try:
            asyncio.run(require_internal_pilot_release(request))
        except HTTPException as error:
            print(json.dumps({"status": error.status_code, "detail": error.detail,
                              "missing_artifacts": absent, "original_files_moved": False}))
        else:
            if request.state.internal_pilot_authorized is not True:
                raise RuntimeError("The artifact gate did not authorize the provisioned control")
            print(json.dumps({"status": 200, "missing_artifacts": absent}))
    else:
        run(Path(sys.argv[1]))
