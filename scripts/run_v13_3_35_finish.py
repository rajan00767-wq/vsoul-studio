"""Finish a specifically reviewed badge-free candidate without invoking Qwen again."""

import json
import os
import sys
from pathlib import Path
from time import perf_counter

from commercial_model_admission import Artifact, checked_file
from school_id_face_guard import face_gate
from v13_3_24_gpu import EVIDENCE, gpu_runtime
from v13_3_24_matte import LocalMatte
from v13_3_25_batch import face_provider
from v13_3_26_delivery import composite, framing_plan, render_passport, validate_background
from v13_3_27_edges import decontaminate
from v13_3_28_scope import DEST, enter, require_gpu_available


def run():
    run_started = perf_counter()
    enter()
    import numpy as np
    from PIL import Image
    import pynvml

    sys.path.insert(0, str(DEST.parents[2]))
    from api.school_id_phase1 import badge_free_review

    receipt = json.loads((DEST / "finishing_intake.json").read_bytes())
    if (receipt["identity_accessories_and_anatomy_reviewed"] is not True
            or badge_free_review(receipt["badge_free_findings"]) != "BADGE_FREE_CHECK_PASSED"):
        raise ValueError("Unresolved raw photographic quality")
    raw_path = checked_file(DEST, receipt["raw"], receipt["raw_sha256"])
    image = Image.open(raw_path).convert("RGB")
    rgb = np.asarray(image)
    face = face_provider().inspect(rgb[..., ::-1].copy())
    if face_gate(face, output_height=480):
        raise ValueError("Face does not qualify for finishing")
    torch, _, dlls = gpu_runtime()
    pynvml.nvmlInit()
    device = pynvml.nvmlDeviceGetHandleByIndex(0)
    try:
        require_gpu_available(pynvml, device)
        torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        artifacts = json.loads((EVIDENCE / "birefnet_admission.json").read_bytes())["artifacts"]
        matte = LocalMatte(EVIDENCE / "birefnet_package", {n: Artifact(**v) for n, v in artifacts.items()}, "cuda")
        torch.cuda.synchronize()
        load_seconds = perf_counter() - started
        started = perf_counter()
        alpha = np.rint(matte(rgb) * 65535).astype(np.uint16)
        torch.cuda.synchronize()
        matte_seconds = perf_counter() - started
        plan = framing_plan(alpha, face.landmarks[:2].mean(axis=0), float(face.box[3]),
                            min(receipt["source_size"][0] / image.width, receipt["source_size"][1] / image.height),
                            size=(384, 480), headroom=.07)
        if plan["status"] != "framing_pass":
            (DEST / "finishing_abstention.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
            raise ValueError("Framing requires review")
        destination = DEST / "finished_review"
        destination.mkdir(exist_ok=False)
        started = perf_counter()
        Image.fromarray(alpha).save(destination / "alpha.png")
        foreground, _ = decontaminate(rgb, alpha)
        for label, background in (("white", "white"), ("blue", "blue"), ("custom", "#E8F0F8")):
            master = composite(foreground, alpha, background)
            if not validate_background(master, alpha, background):
                raise ValueError(f"Composition failed for {label}")
            filename = Path(receipt["original_filename"]).name
            directory = destination / label
            directory.mkdir()
            render_passport(master, plan["crop_box"], background, size=(384, 480)).save(
                directory / filename, dpi=(240, 240))
        (destination / "receipt.json").write_text(json.dumps({
            "status": "review_required", "load_seconds": load_seconds, "matte_seconds": matte_seconds,
            "composition_and_export_seconds": perf_counter() - started,
            "total_seconds": perf_counter() - run_started,
            "pid": os.getpid(), "raw_sha256": receipt["raw_sha256"],
            "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "torch_peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
            "framing": plan, "original_filename": receipt["original_filename"],
        }, indent=2), encoding="utf-8")
    finally:
        pynvml.nvmlShutdown()
        dlls.close()


if __name__ == "__main__":
    run()
