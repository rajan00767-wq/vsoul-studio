"""Compare existing and experimental finishing from one admitted matte per eligible raw."""
import argparse
import json
import os
import sys
from time import perf_counter

import numpy as np
from PIL import Image

from commercial_model_admission import Artifact, checked_file
from run_v13_3_36_cached_diagnostics import clean_edge, panel
from school_id_face_guard import face_gate
from v13_3_24_gpu import EVIDENCE, gpu_runtime
from v13_3_24_matte import LocalMatte
from v13_3_25_batch import face_provider
from v13_3_26_delivery import composite, framing_plan, render_passport, validate_background
from v13_3_27_edges import decontaminate
from v13_3_28_scope import DEST, VERSION, enter, require_gpu_available

BACKGROUND = {"white": "white", "blue": "blue", "custom": "#E8F0F8"}


def finish(raw, metadata, matte, detector, destination, size, dpi):
    started = perf_counter()
    rgb = np.asarray(Image.open(raw).convert("RGB"))
    face = detector.inspect(rgb[..., ::-1].copy())
    reason = face_gate(face, output_height=size[1])
    if reason and reason != "insufficient_face_resolution":
        return {"status": "review_required", "reason": reason}
    alpha = np.rint(matte(rgb) * 65535).astype(np.uint16)
    matte_seconds = perf_counter() - started
    scale = min(source / out for source, out in zip(metadata["source_size"], rgb.shape[1::-1]))
    plan = framing_plan(alpha, face.landmarks[:2].mean(axis=0), float(face.box[3]), scale,
                        size=size, headroom=.07, chest=1.16)
    if reason:
        plan = {**plan, "status": "review_required",
                "reasons": sorted({*plan.get("reasons", ()), reason})}
    if plan["status"] == "framing_pass" and metadata.get("must_keep_visible"):
        left, top, right, bottom = plan["crop_box"]
        required_left, required_top, required_right, required_bottom = metadata["must_keep_visible"]
        if (required_left < left or required_top < top
                or required_right > right or required_bottom > bottom):
            plan = {**plan, "status": "review_required",
                    "required_visible_bounds": [required_left, required_top, required_right, required_bottom],
                    "reasons": [*plan.get("reasons", ()), "crop_would_clip_reviewed_hair_or_accessories"]}
    destination.mkdir(parents=True, exist_ok=True)
    Image.fromarray(alpha).save(destination / "alpha.png")
    prior, _ = decontaminate(rgb, alpha)
    trial, eligible = clean_edge(rgb, alpha)
    changed_vs_existing = np.any(trial != prior, axis=2)
    for label, color in BACKGROUND.items():
        views = []
        masters = []
        for method, foreground in (("existing", prior), ("experimental", trial)):
            master = composite(foreground, alpha, color)
            if not validate_background(master, alpha, color):
                raise ValueError(f"Background composition failed for {label}")
            masters.append((method.capitalize(), master))
            folder = destination / "masters" / method
            folder.mkdir(parents=True, exist_ok=True)
            master.save(folder / f"{label}.png")
            if plan["status"] == "framing_pass":
                preview = render_passport(master, plan["crop_box"], color, size=size)
                folder = destination / method / label
                folder.mkdir(parents=True, exist_ok=True)
                preview.save(folder / metadata["original_filename"], dpi=(dpi, dpi))
                views.append((method.capitalize(), preview))
        if views:
            panel(destination / f"{label}_finishing_comparison.png", views)
        for feature, (left, top, right, bottom) in metadata["edge_regions"].items():
            regions = [("Raw", Image.fromarray(rgb)),
                       ("Alpha", Image.fromarray((alpha / 257).astype(np.uint8))), *masters]
            panel(destination / f"{label}_{feature}_edge_comparison.png", [
                (title, photo.crop((left, top, right, bottom)).resize((140, 180), Image.Resampling.NEAREST).convert("RGB"))
                for title, photo in regions])
    counts = {}
    for label, (left, top, right, bottom) in metadata["edge_regions"].items():
        region = np.s_[top:bottom, left:right]
        counts[label] = {
            "candidate_pixels": int(eligible[region].sum()),
            "changed_vs_existing": int(changed_vs_existing[region].sum()),
            "partial_alpha_pixels": int(((alpha[region] > 327) & (alpha[region] < 65207)).sum()),
        }
    return {"status": "review_required", "framing": plan, "matte_stage_seconds": matte_seconds,
            "elapsed_seconds": perf_counter() - started, "rgb_eligible_pixels": int(eligible.sum()),
            "rgb_eligible_by_review_region": counts, "size": size, "dpi": dpi,
            "raw_sha256": metadata["raw_sha256"], "alpha_shared": True}


def main(size, dpi):
    if VERSION != "36":
        raise ValueError("Use the dedicated V13.3.36 runtime")
    started = perf_counter()
    enter()
    sys.path.insert(0, str(DEST.parents[2]))
    from api.school_id_phase1 import badge_free_review
    import pynvml

    intake = json.loads((DEST / "finishing_approval.json").read_bytes())
    selected = []
    for case, info in intake.items():
        if info.get("visually_qualified_for_review") is True and badge_free_review(info["badge_findings"]) == "BADGE_FREE_CHECK_PASSED":
            if os.path.basename(info["original_filename"]) != info["original_filename"]:
                raise ValueError("Expected an original filename, without a directory")
            raw = checked_file(DEST, f"qwen_badge_free_{case}_a_corrected.png", info["raw_sha256"])
            selected.append((case, info, raw))
    if not selected:
        raise ValueError("No raw photographs qualify for finishing")
    torch, _, dlls = gpu_runtime()
    pynvml.nvmlInit()
    try:
        device = pynvml.nvmlDeviceGetHandleByIndex(0)
        require_gpu_available(pynvml, device)
        torch.cuda.reset_peak_memory_stats()
        loading = perf_counter()
        artifacts = json.loads((EVIDENCE / "birefnet_admission.json").read_bytes())["artifacts"]
        matte = LocalMatte(EVIDENCE / "birefnet_package", {k: Artifact(**v) for k, v in artifacts.items()}, "cuda")
        detector = face_provider()
        torch.cuda.synchronize()
        load_seconds = perf_counter() - loading
        destination = DEST / "fresh_finishing"
        destination.mkdir(exist_ok=True)
        cases = {case: finish(raw, info, matte, detector, destination / case, size, dpi)
                 for case, info, raw in selected}
        (destination / "receipt.json").write_text(json.dumps({
            "pid": os.getpid(), "cases": cases, "load_seconds": load_seconds,
            "total_seconds": perf_counter() - started,
            "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "torch_peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        }, indent=2), encoding="utf-8")
    finally:
        pynvml.nvmlShutdown()
        dlls.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, nargs=2, default=(384, 480))
    parser.add_argument("--dpi", type=int, default=240)
    args = parser.parse_args()
    if min(*args.size, args.dpi) <= 0:
        parser.error("Dimensions and DPI must be positive")
    main(tuple(args.size), args.dpi)
