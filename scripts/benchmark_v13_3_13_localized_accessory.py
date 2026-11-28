"""Offline localized accessory benchmark with Meta's SAM 2.1 Tiny."""
import argparse
from contextlib import nullcontext
from functools import partial
import json
from pathlib import Path
import sys
import time
import subprocess

import cv2
import numpy as np
import psutil
from PIL import Image, ImageDraw

from diagnose_v13_3_13_quality_ceiling import (
    FROZEN, JOINT, OUT as CEILING, aligned_bow_components, digest, read, save, tint,
)
from evaluate_v13_3_13_hair_correction import blend, evaluate, measure_identity, score
from pipelines.uniform_swap.experimental_hair_ownership import (
    Ownership, apply_ownership_alpha, resolve_hair_ownership,
)
from pipelines.uniform_swap.ontology_registry import SCHP_CLOTHING_CLASSES

OUT = FROZEN.parent / "accessory_benchmark"
SETUP = FROZEN.parent / "accessory_benchmark_setup"
write = partial(save, directory=OUT)
ARMS = ("S0", "S1", "S2", "S3", "S4")
KERNEL = np.ones((3, 3), np.uint8)


def dilate(mask, radius):
    return cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)) > 0


def points(mask, count, spacing):
    distance = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1),
                                     cv2.DIST_L2, 5)[1:-1, 1:-1].copy()
    result = []
    for _ in range(count):
        _, weight, _, (x, y) = cv2.minMaxLoc(distance)
        if weight < 1:
            break
        result.append([x, y])
        cv2.circle(distance, (x, y), spacing, 0, -1)
    return result


def proposals(cache, recovery):
    """Form source-local regions from automatic overlap, anatomy and edge cues."""
    schp, bis = cache["schp"], cache["bisenet"]
    matte = cache["matte"] > 20
    hair = (schp == 2) & (bis == 17)
    skin = cache["head_neck"] | ((schp == 13) & np.isin(bis, [1, 14]))
    cloth = np.isin(schp, list(SCHP_CLOTHING_CLASSES)) & (bis == 16)
    legacy, accepted = cache["legacy_accessory"], cache["accessory"]
    strong = ((legacy & recovery) | (accepted & recovery) | (legacy & accepted))
    strong &= matte & ~hair & ~skin
    scale = max(1, round(min(matte.shape) / 100))
    _, groups, stats, _ = cv2.connectedComponentsWithStats(dilate(strong, 2 * scale).astype(np.uint8))
    grad_x = cv2.Sobel(cv2.cvtColor(cache["source"], cv2.COLOR_RGB2GRAY), cv2.CV_32F, 1, 0)
    grad_y = cv2.Sobel(cv2.cvtColor(cache["source"], cv2.COLOR_RGB2GRAY), cv2.CV_32F, 0, 1)
    edges = cv2.magnitude(grad_x, grad_y)
    plans = []
    support = matte & (legacy | accepted | recovery)
    near_hair = dilate(hair, 6 * scale)
    for index, (x, y, w, h, _) in enumerate(stats[1:], 1):
        core = strong & (groups == index)
        if core.sum() < max(12, scale ** 2):
            continue
        # Require either anatomical contact or independent proposal agreement.
        if not np.any(core & near_hair) and not np.any(core & legacy & accepted & recovery):
            continue
        pad = max(4 * scale, int(.28 * max(w, h)))
        x0, y0, x1, y1 = max(0, x-pad), max(0, y-pad), min(matte.shape[1], x+w+pad), min(matte.shape[0], y+h+pad)
        crop = np.s_[y0:y1, x0:x1]
        local_core = core[crop]
        outside = cloth[crop] & ~dilate(support[crop], 2 * scale)
        negative = ~matte[crop] | hair[crop] | skin[crop] | outside
        negative &= ~dilate(local_core, scale)
        candidates = points(local_core, 5, max(scale, min(w, h) // 4))
        # Prefer negative interiors rather than ambiguous high-gradient boundaries.
        negative &= edges[crop] <= np.percentile(edges[crop], 85)
        negatives = []
        for cue in (hair[crop], skin[crop], outside, ~matte[crop]):
            negatives.extend(points(negative & cue, 2, 2 * scale))
        prompt_box = (int(x-x0), int(y-y0), int(x+w-x0-1), int(y+h-y0-1))
        plans.append(dict(box=(int(x0), int(y0), int(x1), int(y1)), prompt_box=prompt_box, core=local_core,
                          positive=candidates, negative=negatives, negatives=negative,
                          support=support[crop], forbid=(hair | skin | ~matte)[crop],
                          outside_cloth=outside, edges=edges[crop]))
    return plans


def classical(image, plan):
    seed = plan["core"]
    labels = np.full(seed.shape, cv2.GC_PR_BGD, np.uint8)
    labels[plan["support"]] = cv2.GC_PR_FGD
    labels[plan["negatives"] | plan["forbid"]] = cv2.GC_BGD
    labels[seed] = cv2.GC_FGD
    if not np.any(labels == cv2.GC_BGD):
        labels[[0, -1]] = cv2.GC_BGD
        labels[seed] = cv2.GC_FGD
    if not np.any(labels == cv2.GC_BGD):
        return seed.copy()
    state = (np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64))
    cv2.grabCut(image.copy(), labels, None, *state, 2, cv2.GC_INIT_WITH_MASK)
    return (labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)


def candidate_score(mask, predicted_iou, plan):
    area = max(1, int(mask.sum()))
    seed = plan["core"]
    boundary = mask & ~(cv2.erode(mask.astype(np.uint8), KERNEL) > 0)
    edge = float(np.mean(plan["edges"][boundary]) / 255) if boundary.any() else 0.
    features = {
        "predicted_iou": float(predicted_iou),
        "seed_coverage": float((mask & seed).sum() / seed.sum()),
        "proposal_agreement": float((mask & plan["support"]).sum() / area),
        "hair_skin_or_background_fraction": float((mask & plan["forbid"]).sum() / area),
        "unseeded_garment_fraction": float((mask & plan["outside_cloth"]).sum() / area),
        "edge_support": min(1., edge),
    }
    f = features
    value = (.5*f["predicted_iou"] + .8*f["seed_coverage"] + .4*f["proposal_agreement"]
             + .2*f["edge_support"] - 1.2*f["hair_skin_or_background_fraction"]
             - .9*f["unseeded_garment_fraction"])
    return {"score": value, **features}


def load_model(device):
    sys.path[:0] = [str(SETUP / "sam2"), str(SETUP / "deps")]
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    checkpoint = SETUP / "sam2.1_hiera_tiny.pt"
    start = time.perf_counter()
    model = build_sam2("configs/sam2.1/sam2.1_hiera_t.yaml", str(checkpoint),
                       device=device, apply_postprocessing=False)
    predictor = SAM2ImagePredictor(model)
    if device == "cuda":
        torch.cuda.synchronize()
    return torch, predictor, {
        "seconds": time.perf_counter() - start,
        "source_commit": subprocess.check_output(["git", "-C", str(SETUP / "sam2"), "rev-parse", "HEAD"],
                                                text=True).strip(),
        "checkpoint_bytes": checkpoint.stat().st_size, "checkpoint_sha256": digest(checkpoint),
        "official_source": "https://github.com/facebookresearch/sam2",
        "official_checkpoint": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt",
        "config": "configs/sam2.1/sam2.1_hiera_t.yaml",
        "source_license_sha256": digest(SETUP / "sam2/LICENSE"),
        "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
    }


def profile_modules(torch, predictor, device):
    stages = {}
    for key, module in (("encoder", predictor.model.image_encoder),
                        ("mask_decoder", predictor.model.sam_mask_decoder)):
        if device == "cuda":
            first, last = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            module.register_forward_pre_hook(lambda *_, event=first: event.record())
            module.register_forward_hook(lambda *_, event=last: event.record())
            stages[key] = first.elapsed_time, last
    return stages


def predict_case(cache, baseline, engine, device, destination):
    wall_start = time.perf_counter()
    start = time.perf_counter()
    plans = proposals(cache, baseline)
    prompt_ms = (time.perf_counter() - start)*1000
    result = {name: np.zeros_like(baseline) for name in ARMS}
    result["S0"] = baseline.copy()
    records = []
    raw_candidates = {}
    prompt_rgb = cache["source"].copy()
    bench_ms = {"prompt": prompt_ms, "encode": [], "S2_decode": [], "S3_decode": [],
                "S4_decode": [], "S4_select": [], "S1_classical": [], "encoder_gpu": [],
                **{f"{name}_mask_decoder_gpu": [] for name in ("S2", "S3", "S4")}}
    for index, plan in enumerate(plans):
        x0, y0, x1, y1 = plan["box"]
        roi = np.s_[y0:y1, x0:x1]
        rgb = cache["source"][roi]
        start = time.perf_counter()
        s1 = classical(rgb, plan)
        bench_ms["S1_classical"].append((time.perf_counter()-start)*1000)
        result["S1"][roi] |= s1
        raw_candidates[f"region{index}_S1"] = s1
        local_results = {"S1": s1}
        scores = {}
        cv2.rectangle(prompt_rgb, (x0, y0), (x1-1, y1-1), (38, 182, 250), 1)
        bx0, by0, bx1, by1 = plan["prompt_box"]
        cv2.rectangle(prompt_rgb, (bx0+x0, by0+y0), (bx1+x0, by1+y0), (255, 204, 50), 1)
        for group, color in (("positive", (0, 255, 90)), ("negative", (255, 40, 40))):
            for x, y in plan[group]:
                cv2.circle(prompt_rgb, (x+x0, y+y0), 4, color, -1)
        if engine is not None:
            torch, predictor, module_times = engine
            sync = torch.cuda.synchronize if device == "cuda" else lambda: None
            precision = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()
            with torch.inference_mode(), precision:
                sync()
                start = time.perf_counter()
                predictor.set_image(np.ascontiguousarray(rgb))
                sync()
                bench_ms["encode"].append((time.perf_counter()-start)*1000)
                if module_times:
                    elapsed, end = module_times["encoder"]
                    bench_ms["encoder_gpu"].append(float(elapsed(end)))
                for name in ("S2", "S3", "S4"):
                    neg = [] if name == "S2" else plan["negative"]
                    xy = np.asarray(plan["positive"] + neg, np.float32)
                    labels = np.asarray([1] * len(plan["positive"]) + [0] * len(neg), np.int32)
                    start = time.perf_counter()
                    masks, quality, _ = predictor.predict(point_coords=xy, point_labels=labels,
                        box=np.asarray(plan["prompt_box"], np.float32), multimask_output=name == "S4")
                    sync()
                    bench_ms[f"{name}_decode"].append((time.perf_counter()-start)*1000)
                    if module_times:
                        elapsed, end = module_times["mask_decoder"]
                        bench_ms[f"{name}_mask_decoder_gpu"].append(float(elapsed(end)))
                    masks = masks.astype(bool)
                    start = time.perf_counter()
                    values = [candidate_score(mask, q, plan) for mask, q in zip(masks, quality)]
                    best = max(range(len(values)), key=lambda i: values[i]["score"])
                    if name == "S4":
                        bench_ms["S4_select"].append((time.perf_counter()-start)*1000)
                    scores[name] = {"selected": best, "candidates": values}
                    local_results[name] = masks[best]
                    for i, mask in enumerate(masks):
                        raw_candidates[f"region{index}_{name}_{i}"] = mask
        for name, mask in local_results.items():
            result[name][roi] |= mask
        records.append({"xyxy": plan["box"], "positive_crop_xy": plan["positive"],
                        "negative_crop_xy": plan["negative"], "prompt_box_crop_xyxy": plan["prompt_box"],
                        "scores": scores})
    if engine is None:
        result = {name: result[name] for name in ("S0", "S1")}
    bench_ms["instrumented_total_excluding_file_io"] = (time.perf_counter()-wall_start)*1000
    for arm in result:
        stage_ms = bench_ms["prompt"] + sum(bench_ms["S1_classical"]) if arm == "S1" else 0.
        if arm in ("S2", "S3", "S4"):
            stage_ms = bench_ms["prompt"] + sum(bench_ms["encode"]) + sum(bench_ms[f"{arm}_decode"])
            if arm == "S4":
                stage_ms += sum(bench_ms["S4_select"])
        bench_ms[f"{arm}_stage_sum"] = stage_ms
    if destination is not None:
        save("prompts", prompt_rgb, directory=destination)
        if raw_candidates:
            np.savez_compressed(destination / "raw_candidate_masks.npz", **raw_candidates)
        for name, mask in result.items():
            save(f"{name}_selected", mask, directory=destination)
    return result, {"plans": records, "milliseconds": bench_ms}


def fixture_inputs(fixture):
    from pipelines.uniform_swap.accessory_discovery import run
    from tests.test_accessory_v2 import _ev

    hair, garment, face = fixture.hair_mask, fixture.garment_mask, fixture.face_mask
    evidence = _ev(fixture)
    proposal = run(evidence, enable_texture_evidence=True)["accessory_mask"]
    inputs = {"source": fixture.rgb, "hair": hair, "accessory": proposal,
              "legacy_accessory": proposal, "head_neck": face, "face": face,
              "schp": np.where(face, 13, np.where(hair, 2, np.where(garment, 5, 0))),
              "bisenet": np.where(face, 1, np.where(hair, 17, np.where(garment, 16, 0))),
              "matte": fixture.foreground_alpha,
              "garment_alpha": garment.astype(np.uint8)*255}
    # Use the same available proposal in the two slots when a fixture has
    # only one extractor. These fixtures test a supplied synthetic prior.
    return inputs, proposal


def fixture_cases():
    from dataclasses import replace
    from tests.fixtures_accessory import all_fixtures, pos_long_braid_over_garment, pos_partially_occluded
    from tests.fixtures_accessory_v2 import all_fixtures_v2, pos_checked_bow
    fixtures = all_fixtures() + all_fixtures_v2()
    checked = pos_checked_bow()
    # Extend the existing check grid into the garment without copying the bow.
    y, x = np.indices(checked.hair_mask.shape)
    contact = checked.garment_mask & ~checked.hair_mask & ~checked.accessory_truth
    rgb = checked.rgb.copy()
    rgb[contact & ((x % 17 < 6) | (y % 17 < 6))] = (192, 204, 230)
    fixtures.append(replace(checked, name="checked_bow_with_checked_garment", rgb=rgb))
    multi = pos_partially_occluded()
    # Combine two translated copies, a synthetic multiple-accessory stress.
    values = {key: np.concatenate([getattr(multi, key), np.flip(getattr(multi, key), axis=1)], axis=1)
              for key in ("rgb", "hair_mask", "garment_mask", "face_mask", "accessory_truth",
                          "forbidden", "foreground_alpha")}
    fixtures.append(replace(multi, name="multiple_accessories_two_subjects", **values))
    braid = pos_long_braid_over_garment()
    hair = cv2.erode(braid.hair_mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    fixtures.append(replace(braid, name="thin_braid_prior", hair_mask=hair))
    light = multi.rgb.copy()
    light[multi.hair_mask] = (183, 156, 109)
    fixtures.append(replace(multi, name="light_hair_occluded_ribbon", rgb=light))
    grad = np.linspace(.42, 1.45, braid.rgb.shape[1])[None, :, None]
    fixtures.append(replace(braid, name="simulated_sunlight_and_shadow",
                            rgb=(braid.rgb * grad).clip(0, 255).astype(np.uint8)))
    return fixtures


def discovery_metrics(mask, baseline, truth, valid, components):
    report = score(mask, truth["bow_complete"], valid)
    report.update({
        "mask_pixels": int(mask.sum()),
        "new_genuine_bow_pixels": int((mask & ~baseline & valid & truth["bow_complete"]).sum()),
        "new_original_dress_pixels": int((mask & ~baseline & valid & truth["original_dress"]).sum()),
        "dress_pixels": int((mask & valid & truth["original_dress"]).sum()),
        "skin_pixels": int((mask & valid & truth["exposed_skin"]).sum()),
        "hair_pixels": int((mask & valid & (truth["scalp_hair"] | truth["upper_braid"]
                                            | truth["lower_braid"])).sum()),
        "components": {name: score(mask, part, valid)["recall"] for name, part in components.items()},
    })
    return report


def cached_photo(name, mask, cache, truth, baseline_owner):
    # Preserve all unrelated Recovery ownership and reuse its alpha pipeline.
    # The only added contender is the benchmark mask.
    accepted = mask & (cache["matte"] > 20) & ~cache["head_neck"] & ~baseline_owner.reject_skin
    accepted &= ~((cache["schp"] == 2) & (cache["bisenet"] == 17))
    start = time.perf_counter()
    ownership = Ownership(baseline_owner.hair & ~accepted, accepted,
                          baseline_owner.reject_skin, baseline_owner.garment & ~accepted,
                          baseline_owner.uncertain & ~accepted)
    skin, joint = apply_ownership_alpha(ownership, cache["matte"], cache["head_neck"],
        cache["hair"] | cache["accessory"], cache["joint_alpha"], cache["skin_alpha"], mode="D")
    prep_ms = (time.perf_counter() - start)*1000
    start = time.perf_counter()
    result = blend(cache, skin, joint)
    rgb_ms = (time.perf_counter() - start)*1000
    result_metrics = evaluate(name, cache, truth, ownership.hair, ownership.accessory,
                              result, output_dir=OUT)
    bow = truth["bow_complete"] & ~(truth["ambiguous"] | truth["overlap_contested"])
    delta = np.abs(result[0].astype(np.int16) - cache["source"]).max(axis=2)
    result_metrics["evaluated_bow_majority_and_source_RGB_match_px"] = int(
        (bow & (result[3] >= 128) & (delta <= 8)).sum())
    result_metrics.update(ownership_alpha_ms=prep_ms, compositor_blend_ms=rgb_ms)
    write(f"{name}_accepted_ownership", accepted)
    return result_metrics


def comparison(promising):
    for suffix in ("composite", "crop_bow", "crop_braid", "crop_wedge"):
        frames = [("R1 frozen Recovery", read(CEILING / f"R1_{suffix}.png"))]
        frames.extend((f"{arm} automatic", read(OUT / f"{arm}_{suffix}.png")) for arm in promising)
        frames.append(("R4 DIAGNOSTIC ONLY", read(CEILING / f"R4_{suffix}.png")))
        height, width = frames[0][1].shape[:2]
        sheet = Image.new("RGB", (len(frames)*width, height+25), (22, 24, 29))
        draw = ImageDraw.Draw(sheet)
        for i, (label, rgb) in enumerate(frames):
            sheet.paste(Image.fromarray(rgb), (i*width, 25))
            draw.text((i*width+6, 6), label, fill="white")
        sheet.save(OUT / f"R1_automatic_R4_{suffix}.png")


def prepare_real_inputs():
    """Prepare non-frozen portrait smoke inputs in a separate process."""
    from build_v13_3_13_evidence import accessory_for, semantic_masks
    from pipelines.uniform_swap.accessory_discovery import build_evidence, run
    from pipelines.uniform_swap.image_normalizer import normalize_portrait_aspect_ratio
    from pipelines.uniform_swap.ownership_boundary_refinement import refine_ownership
    from pipelines.uniform_swap.semantic_parser import semantic_parser

    for name in ("blue_bg_bows", "blue_bg_girl"):
        path = Path("test_dataset/extra_images") / f"{name}.png"
        photo, _, meta = normalize_portrait_aspect_ratio(Image.open(path), target_size=(800, 1024))
        source = np.array(photo)
        job = f"benchmark_reference_{name}"
        fallback = ""
        try:
            parse, layer, cloth = semantic_masks(source, job)
            prior, _, _ = accessory_for("H", source, parse, layer, cloth)
            hair, legacy = layer["original_hair_mask"], layer["original_accessory_mask"]
            skin = layer["authentic_head_neck_mask"]
            discovery = prior
        except ValueError as exc:
            if "truth value of an array" not in str(exc):
                raise
            # The existing legacy extractor can hit an array-valued predicate.
            # Preserve production code and document the smoke-only fallback.
            fallback = str(exc)
            parse = semantic_parser.parse_source(source, job_id=job)
            schp, bis = parse["schp_labels"], parse["bisenet_parsing"]
            skin, hair = np.isin(bis, [1, 14]), (schp == 2) | (bis == 17)
            cloth = np.isin(schp, list(SCHP_CLOTHING_CLASSES)) | (bis == 16)
            fx, fy, ex, ey = meta["face_info"]["bbox"]
            evidence = build_evidence(
                rgb=source, hair_mask=hair, garment_mask=cloth, face_mask=bis == 1,
                neck_mask=bis == 14, face_center=((fx+ex)/2, (fy+ey)/2),
                face_height=ey-fy, face_width=ex-fx, chin_y=ey,
                hair_prob=parse["schp_hair_prob"], garment_prob=parse["schp_clothing_prob"],
                foreground_alpha=parse["birefnet_alpha"])
            discovery = run(evidence, enable_texture_evidence=True,
                            enable_partitioning=True)["accessory_mask"]
            prior = refine_ownership(source, discovery, cloth, hair,
                                     foreground=evidence.foreground).accessory_mask
            legacy = np.zeros_like(hair)
        np.savez_compressed(SETUP / f"real_{name}.npz", source=source, hair=hair,
            legacy_accessory=legacy, accessory=discovery, prior=prior, head_neck=skin,
            schp=parse["schp_labels"], bisenet=parse["bisenet_parsing"],
            matte=parse["birefnet_alpha"], source_sha256=digest(path), fallback=fallback)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--classical-only", action="store_true")
    parser.add_argument("--no-fixtures", action="store_true")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--prepare-real", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    if args.prepare_real:
        SETUP.mkdir(exist_ok=True, parents=True)
        prepare_real_inputs()
        return
    cv2.setRNGSeed(2026)
    process = psutil.Process()
    initial_rss = process.memory_info().rss
    import torch
    if args.device == "cuda" and not args.classical_only:
        gpu_initial = list(torch.cuda.mem_get_info())
        torch.cuda.reset_peak_memory_stats()
    engine, model_report = None, None
    if not args.classical_only:
        torch, predictor, model_report = load_model(args.device)
        engine = torch, predictor, profile_modules(torch, predictor, args.device)
    frozen_path = FROZEN / "shared_inputs.npz"
    with np.load(frozen_path) as frozen:
        cache = dict(frozen)
    keys = ("hair", "accessory", "legacy_accessory", "schp", "bisenet",
            "matte", "head_neck", "face", "garment_alpha")
    baseline_owner = resolve_hair_ownership(cache["source"], **{key: cache[key] for key in keys},
                                            mode="D", recover_accessory=True)
    assert np.array_equal(baseline_owner.accessory, read(JOINT / "D_recovery_accessory.png") > 0)
    masks, cold = predict_case(cache, baseline_owner.accessory, engine, args.device, OUT)
    warm = [predict_case(cache, baseline_owner.accessory, engine, args.device, None)[1]["milliseconds"]
            for _ in range(3)]
    # Load genuine evaluation labels only after inference and hypothesis selection.
    with np.load(FROZEN / "aligned_annotations.npz") as frozen:
        truth = dict(frozen)
    alignment = json.loads((FROZEN / "alignment.json").read_text(encoding="utf-8"))
    components = {key: value & truth["bow_complete"]
                  for key, value in aligned_bow_components(cache, alignment).items()}
    valid = np.logical_or.reduce([truth[key] for key in (
        "bow_complete", "scalp_hair", "upper_braid", "lower_braid", "original_dress", "exposed_skin")])
    valid &= ~(truth["ambiguous"] | truth["overlap_contested"])
    metrics = {
        "model": model_report, "frozen_inputs_sha256": digest(frozen_path), "cold": cold, "warm_ms": warm,
        "Qwen_loaded": False, "fixture_scope": "synthetic supplied semantic inputs",
        "discovery": {}, "photo": {}, "fixtures": {},
    }
    for name, mask in masks.items():
        metrics["discovery"][name] = discovery_metrics(mask, masks["S0"], truth, valid, components)
        fp = mask & ~truth["bow_complete"] & valid
        fn = ~mask & truth["bow_complete"] & valid
        write(f"{name}_fp", fp)
        write(f"{name}_fn", fn)
        write(f"{name}_fp_fn_overlay", tint(tint(cache["source"], fp), fn, (0, 165, 255)))
    metrics["composite_gate"] = "Measured discovery IoU exceeds S0 and recall is no lower. Benchmark arms only."
    baseline = metrics["discovery"]["S0"]
    for name, mask in masks.items():
        raw = metrics["discovery"][name]
        if raw["iou"] > baseline["iou"] and raw["recall"] >= baseline["recall"]:
            metrics["photo"][name] = cached_photo(name, mask, cache, truth, baseline_owner)
    if not args.no_fixtures:
        fixture_path = OUT / "fixtures"
        fixture_path.mkdir(exist_ok=True)
        for fixture in fixture_cases():
            inputs, prior = fixture_inputs(fixture)
            dest = fixture_path / fixture.name
            dest.mkdir(exist_ok=True)
            predictions, telemetry = predict_case(inputs, prior, engine, args.device, dest)
            metrics["fixtures"][fixture.name] = {
                "kind": fixture.kind, "plans": telemetry["plans"], "timing": telemetry["milliseconds"],
                "arms": {name: {"mask_pixels": int(mask.sum()),
                                "forbidden_pixels": int((mask & fixture.forbidden).sum()),
                                **score(mask, fixture.accessory_truth, np.ones_like(mask))}
                         for name, mask in predictions.items()},
            }
    metrics["real_portrait_smoke"] = {}
    for local_inputs in sorted(SETUP.glob("real_*.npz")):
        with np.load(local_inputs) as frozen:
            portrait = dict(frozen)
        destination = OUT / local_inputs.stem
        destination.mkdir(exist_ok=True)
        save("source", portrait["source"], directory=destination)
        predictions, telemetry = predict_case(
            portrait, portrait["prior"], engine, args.device, destination)
        metrics["real_portrait_smoke"][local_inputs.stem] = {
            "input_cache_sha256": digest(local_inputs),
            "source_sha256": str(portrait["source_sha256"]),
            "legacy_extractor_failure": str(portrait["fallback"]),
            "evaluation": "visual only, no dense reference labels",
            "mask_pixels": {key: int(value.sum()) for key, value in predictions.items()},
            **telemetry,
        }
    metrics["memory"] = {"process_initial_rss_bytes": initial_rss,
                         "process_final_rss_bytes": process.memory_info().rss,
                         "process_peak_working_set_bytes": getattr(process.memory_info(), "peak_wset", None)}
    if args.device == "cuda" and engine is not None:
        metrics["memory"].update(cuda_initial_free_total_bytes=gpu_initial,
                                 cuda_final_free_total_bytes=list(torch.cuda.mem_get_info()),
                                 cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                 cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved())
    if engine is not None:
        del engine, predictor
        if args.device == "cuda":
            torch.cuda.empty_cache()
    if metrics["photo"]:
        identity_results = dict(metrics["photo"])
        measure_identity(cache, identity_results, arms=tuple(metrics["photo"]), output_dir=OUT)
        metrics["source_landmarks"] = identity_results["source_landmarks"]
        for name, record in metrics["photo"].items():
            stage = float(np.median([times[f"{name}_stage_sum"] for times in warm]))
            record["warm_segmentation_plus_ownership_alpha_ms"] = stage + record["ownership_alpha_ms"]
            record["warm_segmentation_plus_cached_render_ms"] = (
                record["warm_segmentation_plus_ownership_alpha_ms"] + record["compositor_blend_ms"])
    comparison(metrics["photo"])
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({k: metrics[k] for k in ("model", "discovery", "memory")}, indent=2))


if __name__ == "__main__":
    main()
