"""Run the four approved portraits with one V13.3.25 Windows isolation scope."""

import argparse
import json
import os
from pathlib import Path
import shutil
import socket
import sys
from threading import Event, Thread
from time import perf_counter

from commercial_model_admission import Artifact, checked_file
import v13_3_24_gpu as base

DEST = base.ACCEPT / "v13_3_25"
HOST = DEST / "host/vsoul_v1325_python.exe"
RULE = "VSoul-V13-3-25-Isolated-Host-Outbound"
CASES = {
    "pilot-2956c4c3ca236ec2": "7fa5d8973c11097a8021ed96c0c4695309acfc8feea51478e7a537ab79c39523",
    "pilot-c4b24da06340d85c": "bf363fa21e70fc688704e0a016a76a17197c00dfd523221f099c30f46ac81baf",
    "pilot-e9c53862cae6c1bb": "baf06873ab16e7ff681391f0a48c22e9640e9089909a35f9ab719020bae15ddd",
    "pilot-f3e347666b311d00": "b4b71c1117ef4fb16d07dc6d3483d0adf402dc17a80e80e791ef31d7ae4824eb",
}


def read(path):
    return json.loads(path.read_bytes())


def admitted_photos():
    intake = read(DEST / "cohort_intake.json")
    if set(intake["existing_assets"]) != set(CASES):
        raise RuntimeError("Unexpected cohort")
    sources = {}
    for name, digest in CASES.items():
        item = intake["existing_assets"][name]
        if item["sha256"] != digest or item["frozen_exact_match"] is not False:
            raise RuntimeError(f"Unauthorized portrait: {name}")
        sources[name] = checked_file(base.ROOT, item["source"], digest)
    garment = checked_file(base.ACCEPT, "v13_3_17/A/02_target_uniform.png",
                           "f15d4a4b48da2b67c14c9e54bfe7098601e2e244bdd0d9cad39901cbced783e9")
    return sources, garment


def active_scope():
    if base.process_image() != HOST.resolve():
        raise RuntimeError("Use the dedicated V13.3.25 native host")
    state = read(DEST / "wfp_temporary_state.json")
    if Path(state["program"]).resolve() != HOST.resolve() or state["rule"] != RULE:
        raise RuntimeError("The saved firewall scope targets a different executable")


def verify_event(file, pid):
    events = read(DEST / file)
    events = [events] if isinstance(events, dict) else events
    if not any(int(e["process_id"]) == pid and e["event_id"] == 5157
               and e["application"].lower().endswith("\\vsoul_v1325_python.exe")
               and e["destination"] == base.PROBE_TARGET[0] and str(e["port"]) == str(base.PROBE_TARGET[1])
               for e in events):
        raise RuntimeError(f"No matching WFP deny event for PID {pid} in {file}")


def probe():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as connection:
        connection.settimeout(3)
        code = connection.connect_ex(base.PROBE_TARGET)
    receipt = {"pid": os.getpid(), "process_image": str(base.process_image()),
               "target": list(base.PROBE_TARGET), "winsock_code": code}
    base.write_json(DEST / "os_probe.json", receipt)
    if code != 10013:
        raise RuntimeError(f"Expected Winsock 10013, got {code}")


def face_provider():
    from v13_3_23_face import FaceProvider

    root = base.ACCEPT / "v13_3_23"
    entries = read(root / "face_admission_manifest.json")["artifacts"]
    return FaceProvider(root / "provisioned", {k: Artifact(**v) for k, v in entries.items()})


def generate():
    from PIL import Image

    sources, garment_path = admitted_photos()
    reviewed = base.load_reviewed()
    for name, digest in read(base.FORK / "build_manifest.json")["sha256"].items():
        checked_file(base.FORK, name, digest)
    torch, _, dlls = base.gpu_runtime()
    sys.path.insert(0, str(base.FORK / "src"))
    from fashn_vton import TryOnPipeline
    import pynvml

    pynvml.nvmlInit()
    gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
    if pynvml.nvmlDeviceGetMemoryInfo(gpu).used > 700 * 2**20:
        raise RuntimeError("GPU is occupied")
    started = perf_counter()
    pipe = TryOnPipeline(weights_dir=str(base.WEIGHT_ROOT), device="cuda", reviewed=reviewed)
    torch.cuda.synchronize()
    load_seconds = perf_counter() - started
    dwpose, denoise = pipe.pose_model, pipe._sample
    sessions = dwpose.pose_estimation
    if any(s.get_providers()[0] != "CUDAExecutionProvider" for s in (sessions.session_det, sessions.session_pose)):
        raise RuntimeError("DWPose CUDA provider unavailable")
    with Image.open(garment_path) as im:
        garment = im.convert("RGB")
    for case, path in sources.items():
        directory = DEST / case
        directory.mkdir(exist_ok=True)
        receipt = directory / "generation_claim.json"
        if receipt.exists():
            continue
        shutil.copyfile(path, directory / "original.png")
        shutil.copyfile(garment_path, directory / "uniform_reference.png")
        timings = {}
        peak = [0]
        stop = Event()

        def timed(label, function, *args, **kwargs):
            start = perf_counter()
            value = function(*args, **kwargs)
            torch.cuda.synchronize()
            timings[label] = perf_counter() - start
            return value

        def monitor():
            while not stop.is_set():
                peak[0] = max(peak[0], pynvml.nvmlDeviceGetMemoryInfo(gpu).used)
                stop.wait(.15)

        pipe.pose_model = lambda *a, **k: timed("pose", dwpose, *a, **k)
        pipe._sample = lambda *a, **k: timed("denoise", denoise, *a, **k)
        with Image.open(path) as im:
            person = im.convert("RGB")
        with receipt.open("x", encoding="utf-8") as stream:
            json.dump({"pid": os.getpid(), "seed": 42, "steps": 30}, stream)
        torch.cuda.reset_peak_memory_stats()
        watcher = Thread(target=monitor, daemon=True)
        watcher.start()
        try:
            photo = timed("tryon", pipe, person, garment, category="tops", garment_photo_type="flat-lay",
                          segmentation_free=True, num_timesteps=30, seed=42, guidance_scale=1.5).images[0]
            timed("raw_export", photo.save, directory / "raw.png")
            base.write_json(directory / "generation_metrics.json", {
                "pid": os.getpid(), "reused_models": case != next(iter(sources)), "shared_load_seconds": load_seconds,
                "seconds": timings, "gpu_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                "gpu_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
                "sampled_device_peak_mib": peak[0] / 2**20,
                "raw": base.fingerprint(directory / "raw.png"),
            })
            print(f"{case}: raw complete in {timings['tryon']:.2f} s", flush=True)
        except Exception as exc:
            base.write_json(directory / "generation_error.json", {"pid": os.getpid(), "error": str(exc)})
            print(f"{case}: {exc}", flush=True)
        finally:
            stop.set()
            watcher.join()
    pynvml.nvmlShutdown()
    dlls.close()


def matte():
    from v13_3_24_matte import LocalMatte, export_white

    sources, _ = admitted_photos()
    previous = {case: read(DEST / case / "generation_metrics.json") for case in sources
                if (DEST / case / "generation_metrics.json").is_file()}
    if not previous:
        raise RuntimeError("No completed raw portraits")
    for pid in {x["pid"] for x in previous.values()}:
        verify_event("wfp_generation_events.json", pid)
    shutil.copyfile(DEST / "wfp_generation_events.json", DEST / "wfp_fashn_events.json")
    torch, _, dlls = base.gpu_runtime()
    reviewed = read(base.EVIDENCE / "birefnet_admission.json")["artifacts"]
    started = perf_counter()
    model = LocalMatte(base.EVIDENCE / "birefnet_package", {k: Artifact(**v) for k, v in reviewed.items()}, "cuda")
    provider = face_provider()
    torch.cuda.synchronize()
    load_seconds = perf_counter() - started
    for case in previous:
        path = sources[case]
        directory = DEST / case
        raw = checked_file(directory, "raw.png", previous[case]["raw"]["sha256"])
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        matte_seconds = None

        def measure(rgb):
            nonlocal matte_seconds
            tick = perf_counter()
            alpha = model(rgb)
            torch.cuda.synchronize()
            matte_seconds = perf_counter() - tick
            return alpha

        try:
            outcome = export_white(path, raw, directory, provider, measure)
        except ValueError as exc:
            outcome = {"passport_status": "review_required", "error": str(exc)}
        total = perf_counter() - start
        outcome.update(pid=os.getpid(), shared_load_seconds=load_seconds,
                       matte_seconds=matte_seconds, matte_and_export_seconds=total,
                       export_and_diagnostics_seconds=total - matte_seconds if matte_seconds is not None else None,
                       gpu_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                       gpu_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
        base.write_json(directory / "matte_metrics.json", outcome)
        print(f"{case}: {outcome.get('passport_status', 'passport exported')}", flush=True)
    del model
    torch.cuda.empty_cache()
    pose_observations(previous, provider)
    dlls.close()


def pose_observations(cases, provider):
    import numpy as np
    from v13_3_23_geometry import assess, line_angle
    from v13_3_23_minimal import read_bgr

    base.load_reviewed()
    for name, digest in read(base.FORK / "build_manifest.json")["sha256"].items():
        checked_file(base.FORK, name, digest)
    sys.path.insert(0, str(base.FORK / "src"))
    from fashn_vton.dwpose.wholebody import Wholebody

    detector = Wholebody(str(base.WEIGHT_ROOT / "dwpose"), device="cuda:0")
    if any(s.get_providers()[0] != "CUDAExecutionProvider" for s in (detector.session_det, detector.session_pose)):
        raise RuntimeError("DWPose CUDA provider unavailable for geometric observations")
    for case in cases:
        directory = DEST / case
        views = {}
        for name in ("original", "raw"):
            frame = read_bgr(directory / f"{name}.png")
            face = provider.inspect(frame, embed=False)
            start = perf_counter()
            xyz, confidence = detector(frame)
            sizing = frame.shape[1::-1]
            report = {"person_count": len(xyz), "face_status": face.status,
                      "face_confidence": face.confidence, "dwpose_seconds": perf_counter() - start,
                      "yaw": None, "pitch": None, "gaze": None, "route": "review_required"}
            shoulders = None
            if len(xyz) == 1:
                support = (confidence[0] > .3) & ((xyz[0] >= 0) & (xyz[0] < sizing)).all(axis=1)
                report["facial_points_supported"] = int(np.count_nonzero(support[24:92]))
                if support[2] and support[5]:
                    shoulders = xyz[0][[2, 5]]
                    report["shoulder_tilt_degrees"] = line_angle(shoulders)
            if face.landmarks is not None:
                report.update(assess(sizing, face.landmarks, shoulders=shoulders))
            views[name] = report
        base.write_json(directory / "pose_observations.json", views)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "probe", "generate", "matte"))
    mode = parser.parse_args().mode
    if mode == "preflight":
        print("Verified", len(admitted_photos()[0]), "sources")
        return
    active_scope()
    base.restrict_to_one_process()
    if mode == "probe":
        probe()
        shutil.copyfile(DEST / "os_probe.json", DEST / "control_probe.json")
        return
    old_probe = read(DEST / "control_probe.json")
    if old_probe["winsock_code"] != 10013 or Path(old_probe["process_image"]).resolve() != HOST.resolve():
        raise RuntimeError("An isolated control probe is required")
    verify_event("wfp_probe_events.json", old_probe["pid"])
    probe()
    from v13_3_24_matte import metadata_only_access

    def guard(event, args):
        if mode != "matte" or not metadata_only_access(event, args, base.SITE):
            base.audit_guard(event, args)

    sys.addaudithook(guard)
    generate() if mode == "generate" else matte()


if __name__ == "__main__":
    main()
