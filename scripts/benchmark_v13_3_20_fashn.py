"""Run the pinned FASHN baseline in the isolated environment against local files."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--person", type=Path, required=True)
    parser.add_argument("--garment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warm", action="store_true")
    parser.add_argument("--masked", action="store_true", help="Test publisher parser-masked person conditioning")
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location(
        "vsoul_shared_gpu_lock", "C:/AI/vsoul-perf/services/gpu_lock.py"
    )
    locks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(locks)
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.update(HF_HOME=str((args.lab/"hf_cache").resolve()), HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    with locks.require_gpu("v13_3_20_fashn", timeout_s=120) as lock:
        if not lock.acquired:
            raise RuntimeError("Shared GPU lock could not be verified")
        memory, load = device_sample()
        if memory >= 700 or load >= 8:
            raise RuntimeError(f"GPU busy at admission ({memory} MiB, {load}%)")
        run(args)


def device_sample():
    value = subprocess.check_output(
        ["nvidia-smi","--query-gpu=memory.used,utilization.gpu","--format=csv,noheader,nounits"],
        text=True, timeout=8
    )
    return tuple(map(int,value.strip().split(",")))


def run(args):
    import hashlib
    try:
        import psutil
    except ImportError:
        psutil = None
    import torch
    import numpy as np
    import onnxruntime as ort
    from fashn_vton import TryOnPipeline
    from fashn_human_parser import FashnHumanParser
    from PIL import Image

    events = []
    torch.cuda.init()
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls(directory="")
    torch.cuda.reset_peak_memory_stats()

    def timed(label, function):
        start = perf_counter()
        try:
            return function()
        finally:
            torch.cuda.synchronize()
            events.append(dict(stage=label, seconds=perf_counter()-start,
                               device_mib=device_sample()[0], rss_mib=psutil.Process().memory_info().rss/2**20 if psutil else None))

    class LocalPipeline(TryOnPipeline):
        def _setup_hp_model(self):
            self.hp_model = FashnHumanParser(
                device="cuda", model_id=str((args.weights/"human-parser").resolve()),
            )

    report = {"segmentation_free": not args.masked, "steps": 30, "seed": 42, "guidance_scale": 1.5}
    try:
        pipe = timed("model_loading", lambda: LocalPipeline(weights_dir=str(args.weights), device="cuda"))
        native_pose = pipe.pose_model
        detector = native_pose.pose_estimation
        report["pose_onnx_providers"] = [detector.session_det.get_providers(), detector.session_pose.get_providers()]
        prediction = pipe.hp_model.predict
        sample = pipe._sample
        pipe.pose_model = lambda *a, **k: timed("dwpose", lambda: native_pose(*a, **k))
        pipe.hp_model = SimpleNamespace(predict=lambda *a, **k: timed("human_parse", lambda: prediction(*a, **k)))
        pipe._sample = lambda *a, **k: timed("denoising", lambda: sample(*a, **k))
        with Image.open(args.person) as file:
            person = file.convert("RGB")
        with Image.open(args.garment) as file:
            garment = file.convert("RGB")
        for name in (("cold", "warm") if args.warm else ("cold",)):
            result = timed(name, lambda: pipe(person_image=person, garment_image=garment,
                                                category="tops", garment_photo_type="flat-lay",
                                                segmentation_free=not args.masked))
            result.images[0].save(args.output/f"fashn_{name}_raw.png")
            report[f"{name}_size"] = result.images[0].size
        report["shoulder_tilt_2d"] = {}
        for label, image in (("source", person), ("result", result.images[0])):
            detection = timed("shoulder_audit", lambda: native_pose(np.asarray(image)[..., ::-1]))["bodies"]
            ids = detection["subset"]
            tilt = None
            if len(ids) == 1 and min(ids[0, 2], ids[0, 5]) >= 0:
                points = detection["candidate"][ids[0, [2, 5]].astype(int)] * image.size
                if ((points >= 0) & (points < image.size)).all():
                    points = points[np.argsort(points[:, 0])]
                    delta = points[1] - points[0]
                    tilt = float(np.degrees(np.arctan2(delta[1], delta[0])))
            report["shoulder_tilt_2d"][label] = tilt
    except BaseException as exc:
        report["failure"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        report.update(stages=events, peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                      peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                      weight_bytes=sum(f.stat().st_size for f in args.weights.rglob("*") if f.suffix in {".safetensors",".onnx"}),
                      person_sha256=hashlib.sha256(args.person.read_bytes()).hexdigest(),
                      garment_sha256=hashlib.sha256(args.garment.read_bytes()).hexdigest())
        (args.output/"performance.json").write_text(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
