"""Execute fresh parser-free uniform try-on and delivery in the isolated host."""

import argparse
import gc
import json
import os
from pathlib import Path
from threading import Event, Thread
from time import perf_counter
import sys

import v13_3_24_gpu as base
from commercial_model_admission import Artifact, checked_file
from v13_3_25_batch import face_provider
from v13_3_28_scope import enter, DEST, require_gpu_available


def live(person, garment, output, background, school=None, resident=None):
    from PIL import Image
    from PIL import ImageOps
    import numpy as np
    from v13_3_24_matte import LocalMatte
    from v13_3_26_delivery import composite, framing_plan, render_passport, validate_background
    from v13_3_27_edges import decontaminate
    from school_id_face_guard import face_gate

    output = output.resolve()
    if not output.is_relative_to(DEST / "jobs"):
        raise ValueError("Live output must be inside the isolated job directory")
    output.mkdir(parents=True, exist_ok=False)
    with Image.open(person) as src, Image.open(garment) as ref:
        if min(src.size + ref.size) < 64:
            raise ValueError("Inputs must be at least 64 pixels on each side")
        orientation = src.getexif().get(274, 1)
        source, reference = ImageOps.exif_transpose(src).convert("RGB"), ImageOps.exif_transpose(ref).convert("RGB")
    faces = face_provider()
    original = faces.inspect(np.asarray(source)[..., ::-1].copy())
    if school is not None:
        reason = face_gate(original, output_height=school.height)
        if reason:
            base.write_json(output / "input_rejection.json", {"reason": reason, "face_count": original.count})
            raise ValueError(f"School-ID source requires review: {reason}")
    reviewed = base.load_reviewed()
    for file, digest in json.loads((base.FORK / "build_manifest.json").read_bytes())["sha256"].items():
        checked_file(base.FORK, file, digest)
    if resident is None or "runtime" not in resident:
        runtime = base.gpu_runtime()
        sys.path.insert(0, str(base.FORK / "src"))
        if resident is not None:
            resident["runtime"] = runtime
    else:
        runtime = resident["runtime"]
    torch, _, dlls = runtime
    from fashn_vton import TryOnPipeline
    import pynvml

    pynvml.nvmlInit()
    gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
    if resident is None or "pipeline" not in resident:
        require_gpu_available(pynvml, gpu)
    peak, stop = [0], Event()

    def monitor():
        while not stop.is_set():
            peak[0] = max(peak[0], pynvml.nvmlDeviceGetMemoryInfo(gpu).used)
            stop.wait(.15)

    timings = {}

    def timed(name, function, *args, **kwargs):
        start = perf_counter()
        result = function(*args, **kwargs)
        torch.cuda.synchronize()
        timings[name] = perf_counter() - start
        return result

    torch.cuda.reset_peak_memory_stats()
    watcher = Thread(target=monitor, daemon=True)
    watcher.start()
    try:
        if resident is not None and "pipeline" in resident:
            pipeline = resident["pipeline"]
            timed("tryon_to_cuda", pipeline.tryon_model.to, "cuda")
        else:
            pipeline = timed("load", TryOnPipeline, weights_dir=str(base.WEIGHT_ROOT), device="cuda", reviewed=reviewed)
            if resident is not None:
                resident["pipeline"] = pipeline
        detector, denoiser = pipeline.pose_model, pipeline._sample
        sessions = detector.pose_estimation
        if any(s.get_providers()[0] != "CUDAExecutionProvider" for s in (sessions.session_det, sessions.session_pose)):
            raise RuntimeError("DWPose CUDA provider unavailable")
        if os.getenv("VSOUL_FASHN_TRACE") == "1":
            from v13_3_33_trace import hooks

            pipeline.pose_model, pipeline._sample = hooks(output, pipeline, torch, timed, orientation)
        else:
            pipeline.pose_model = lambda *a, **k: timed("pose", detector, *a, **k)
            pipeline._sample = lambda *a, **k: timed("denoise", denoiser, *a, **k)
        with (output / "generation_claim.json").open("x", encoding="utf-8") as receipt:
            json.dump({"pid": os.getpid(), "seed": 42, "steps": 30, "cached": False}, receipt)
        try:
            raw = timed("tryon", pipeline, source, reference, category="tops", garment_photo_type="flat-lay",
                        segmentation_free=True, seed=42, num_timesteps=30, guidance_scale=1.5).images[0]
        finally:
            pipeline.pose_model, pipeline._sample = detector, denoiser
        raw.save(output / "raw.png")
        source.save(output / "source.png")
        reference.save(output / "reference.png")
        rgb = np.asarray(raw)
        final = faces.inspect(rgb[..., ::-1].copy())
        output_height = school.height if school is not None else 531
        rejected_face = face_gate(final, output_height=output_height)
        if rejected_face:
            if resident is not None:
                timed("tryon_to_cpu", pipeline.tryon_model.to, "cpu")
                torch.cuda.empty_cache()
            base.write_json(output / "live_result.json", {
                "pid": os.getpid(), "cached": False, "status": "review_required",
                "source": base.fingerprint(person), "reference": base.fingerprint(garment),
                "raw": base.fingerprint(output / "raw.png"), "seconds": timings,
                "framing": {"status": "review_required", "reasons": [rejected_face]},
                "delivery_eligible": False, "face_count": final.count,
                "sface_diagnostic": faces.similarity(original, final),
                "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                "torch_peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
                "sampled_device_peak_mib": peak[0] / 2**20,
            })
            return
        if resident is not None:
            timed("tryon_to_cpu", pipeline.tryon_model.to, "cpu")
        del pipeline, detector, denoiser, sessions
        gc.collect()
        torch.cuda.empty_cache()
        manifest = json.loads((base.EVIDENCE / "birefnet_admission.json").read_bytes())["artifacts"]
        if resident is not None and "matte" in resident:
            matte_model = resident["matte"]
            timed("matte_to_cuda", matte_model.model.to, "cuda")
        else:
            matte_model = timed("matte_load", LocalMatte, base.EVIDENCE / "birefnet_package",
                                {n: Artifact(**v) for n, v in manifest.items()}, "cuda")
            if resident is not None:
                resident["matte"] = matte_model
        alpha = timed("matte", matte_model, rgb)
        if resident is not None:
            timed("matte_to_cpu", matte_model.model.to, "cpu")
            torch.cuda.empty_cache()
        alpha16 = np.rint(alpha * 65535).astype(np.uint16)
        Image.fromarray(alpha16).save(output / "foreground_alpha.png")
        foreground, _ = decontaminate(rgb, alpha16)
        lighting = {"status": "off"}
        if school is not None and school.lighting == "mild":
            from school_id_delivery import correct_lighting

            foreground, lighting = correct_lighting(foreground, alpha16)
        master = composite(foreground, alpha16, background)
        if not validate_background(master, alpha16, background):
            raise ValueError("Failed requested-background validation")
        dpi = (school.dpi, school.dpi) if school is not None else (300, 300)
        master.save(output / "master.png", dpi=dpi)
        plan = {"status": "review_required", "reason": f"face_{final.status}"}
        if final.status == "observed":
            options = {} if school is None else dict(size=(school.width, school.height),
                                                     headroom=school.headroom, chest=school.chest)
            plan = framing_plan(alpha16, final.landmarks[:2].mean(axis=0), float(final.box[3]),
                                min(source.width / raw.width, source.height / raw.height), **options)
            if plan["status"] == "framing_pass":
                name = "passport.png" if school is None else "school_id.png"
                size = {"size": options["size"]} if school is not None else {}
                render_passport(master, plan["crop_box"], background, **size).save(output / name, dpi=dpi)
        base.write_json(output / "live_result.json", {
            "pid": os.getpid(), "cached": False, "status": "review_required", "source": base.fingerprint(person),
            "reference": base.fingerprint(garment), "raw": base.fingerprint(output / "raw.png"),
            "seconds": timings, "sface_diagnostic": faces.similarity(original, final), "framing": plan,
            "delivery_eligible": plan["status"] == "framing_pass", "face_count": final.count,
            **({"school_id_lighting": lighting} if school is not None else {}),
            "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "torch_peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
            "sampled_device_peak_mib": peak[0] / 2**20,
        })
    finally:
        stop.set()
        watcher.join()
        pynvml.nvmlShutdown()
        if resident is None:
            dlls.close()


def serve_resident():
    from school_id_profile import SchoolIDProfile

    resident = {}
    try:
        for line in sys.stdin:
            request = json.loads(line)
            output = Path(request["output"]).resolve()
            if output.parent != DEST / "jobs":
                raise ValueError("Invalid resident output directory")
            try:
                school = SchoolIDProfile(**request["school"]) if request["school"] is not None else None
                live(Path(request["person"]), Path(request["garment"]), output, request["background"],
                     school, resident)
            except Exception as exc:
                # Retire a possibly damaged CUDA context without resubmitting a generated job.
                base.write_json(output.parent / f"{output.name}.failure.json", {"error": str(exc)})
                raise
    finally:
        if "runtime" in resident:
            resident["runtime"][2].close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("probe", "live", "resident"))
    parser.add_argument("--person", type=Path)
    parser.add_argument("--garment", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--background", default="white")
    parser.add_argument("--school-id-profile")
    args = parser.parse_args()
    if args.mode == "probe":
        enter(probe_only=True)
        return
    if args.mode == "resident":
        enter()
        serve_resident()
        return
    if not all(p is not None and p.is_file() for p in (args.person, args.garment)) or args.output is None:
        parser.error("Two existing image files and an output directory are required")
    enter()
    school = None
    if args.school_id_profile is not None:
        from school_id_profile import SchoolIDProfile

        school = SchoolIDProfile(**json.loads(args.school_id_profile))
    live(args.person, args.garment, args.output, args.background, school)


if __name__ == "__main__":
    main()
