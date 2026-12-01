"""Finish a hash-bound, visually reviewed raw without making another Qwen call."""
import json
import os
import sys
from time import perf_counter

import numpy as np
from PIL import Image

from commercial_model_admission import Artifact, checked_file
from run_v13_3_37_framing import ROOT, BACKGROUNDS, DEST, digest
from school_id_adaptive_framing import SchoolFrame, adaptive_plan, inspect_face, save_preview
from v13_3_24_gpu import EVIDENCE, gpu_runtime
from v13_3_24_matte import LocalMatte
from v13_3_25_batch import face_provider
from v13_3_26_delivery import composite, validate_background
from v13_3_27_edges import decontaminate
from v13_3_28_scope import VERSION, enter, require_gpu_available

sys.path.insert(0, str(ROOT))


def finish(case):
    from api.school_id_phase1 import GARMENT_CHECKS, PROTECTED_CHECKS, badge_free_review

    if VERSION != "37":
        raise ValueError("Use the V13.3.37 offline runtime")
    started = perf_counter()
    review = json.loads((DEST / f"{case}_raw_review.json").read_bytes())
    if (any(review["findings"].get(check) != "pass" for check in GARMENT_CHECKS + PROTECTED_CHECKS)
            or badge_free_review(review["badge_findings"]) != "BADGE_FREE_CHECK_PASSED"):
        raise ValueError("Raw review does not permit finishing")
    raw = checked_file(DEST, f"qwen_badge_free_{case}_a_corrected.png", review["raw_sha256"])
    enter()
    import pynvml

    profile = SchoolFrame()
    with Image.open(raw) as file:
        rgb = np.asarray(file.convert("RGB"))
    face = inspect_face(face_provider(), rgb)
    torch, _, dlls = gpu_runtime()
    pynvml.nvmlInit()
    try:
        device = pynvml.nvmlDeviceGetHandleByIndex(0)
        require_gpu_available(pynvml, device)
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        artifacts = json.loads((EVIDENCE / "birefnet_admission.json").read_bytes())["artifacts"]
        matte = LocalMatte(EVIDENCE / "birefnet_package", {k: Artifact(**v) for k, v in artifacts.items()}, "cuda")
        torch.cuda.synchronize()
        load = perf_counter() - start
        start = perf_counter()
        alpha = np.rint(matte(rgb) * 65535).astype(np.uint16)
        torch.cuda.synchronize()
        matte_seconds = perf_counter() - start
        start = perf_counter()
        output = DEST / "fresh_finishing" / case
        output.mkdir(parents=True, exist_ok=False)
        Image.fromarray(alpha).save(output / "alpha.png")
        plan = adaptive_plan(alpha, face, review["source_size"], profile, context_reviewed=True,
                             accessory_boxes=review.get("accessory_boxes", []))
        foreground, _ = decontaminate(rgb, alpha)
        paths = {}
        for label, bg in BACKGROUNDS.items():
            master = composite(foreground, alpha, bg)
            if not validate_background(master, alpha, bg):
                raise ValueError(f"Invalid background: {label}")
            master.save(output / f"{label}_master.png")
            if plan["status"] == "framing_pass":
                path = save_preview(master, plan, bg, profile, output / label, review["original_filename"])
                paths[label] = path.relative_to(DEST).as_posix()
        (output / "receipt.json").write_text(json.dumps({
            "pid": os.getpid(), "raw_sha256": digest(raw), "status": "review_required", "framing": plan,
            "load_seconds": load, "matte_seconds": matte_seconds, "export_seconds": perf_counter() - start,
            "total_seconds": perf_counter() - started, "previews": paths,
            "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "torch_peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        }, indent=2), encoding="utf-8")
    finally:
        pynvml.nvmlShutdown()
        dlls.close()


if __name__ == "__main__":
    finish(sys.argv[1])
