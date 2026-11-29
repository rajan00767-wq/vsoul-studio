"""Isolated Configuration H presence and prompt reliability benchmark."""
from contextlib import nullcontext
from functools import partial
import json
import shutil
import time

import cv2
import numpy as np
import psutil
from PIL import Image, ImageDraw

import benchmark_v13_3_13_localized_accessory as previous
from diagnose_v13_3_13_quality_ceiling import FROZEN, JOINT, OUT as CEILING, digest, read, save, tint
from evaluate_v13_3_13_hair_correction import measure_identity, score
from pipelines.uniform_swap.experimental_hair_ownership import _repeats_on_garment, resolve_hair_ownership
from pipelines.uniform_swap.identity_extractor import identity_extractor
from pipelines.uniform_swap.ontology_registry import SCHP_CLOTHING_CLASSES

OUT = FROZEN.parent / "accessory_presence"
BASE = previous.OUT
SETUP = previous.SETUP
write = partial(save, directory=OUT)
ARMS = ("P0", "P1", "P2", "P3")
NEGATIVES = ("hair", "skin", "garment", "background")


def scope(plan):
    x0, y0, x1, y1 = plan["box"]
    return np.s_[y0:y1, x0:x1]


def evidence(cache, plan):
    crop = scope(plan)
    schp, bis = cache["schp"][crop], cache["bisenet"][crop]
    return {
        "hair": (schp == 2) & (bis == 17),
        "skin": cache["head_neck"][crop] | np.isin(bis, tuple(range(1, 14)) + (14,)),
        "garment": np.isin(schp, tuple(SCHP_CLOTHING_CLASSES)) & (bis == 16),
        "background": cache["matte"][crop] <= 20,
    }


def largest_component(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return labels == (1 + int(np.argmax(stats[1:, 4]))) if count > 1 else mask


def footprint_on_samples(rgb, plan, valid=None):
    """Fit GrabCut without synthetic rows or columns from a transformed ROI."""
    if valid is None or valid.all():
        return previous.classical(rgb, plan)
    result = np.zeros_like(valid)
    rows, cols = np.nonzero(valid)
    if len(rows) == 0:
        return result
    sampled = np.s_[rows.min():rows.max()+1, cols.min():cols.max()+1]
    local_valid = valid[sampled]
    local = dict(plan)
    for key in ("core", "support", "negatives", "forbid"):
        local[key] = plan[key][sampled] & local_valid
    local["forbid"] |= ~local_valid
    result[sampled] = previous.classical(rgb[sampled], local) & local_valid
    return result


def region_features(cache, plan, cues, *, valid_domain=None):
    crop, seed = scope(plan), plan["core"]
    rgb = cache["source"][crop]
    valid = np.ones_like(seed) if valid_domain is None else valid_domain[crop]
    seed = seed & valid
    seed_area = max(1, int(seed.sum()))
    cues = {name: mask & valid for name, mask in cues.items()}
    footprint = largest_component(footprint_on_samples(rgb, plan, valid) & ~cues["background"] & valid)
    area = max(1, np.count_nonzero(footprint))
    rim = footprint & ~(cv2.erode(footprint.astype(np.uint8), previous.KERNEL,
                                 borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0)
    ring = previous.dilate(footprint, 3) & ~footprint & valid
    local_lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    cross, inside = [], []
    for a, b, ma, mb, sampled in (
        (local_lab[1:], local_lab[:-1], footprint[1:], footprint[:-1], valid[1:] & valid[:-1]),
        (local_lab[:, 1:], local_lab[:, :-1], footprint[:, 1:], footprint[:, :-1], valid[:, 1:] & valid[:, :-1]),
    ):
        edge = np.linalg.norm(a-b, axis=2)
        cross.extend(edge[(ma ^ mb) & sampled])
        inside.extend(edge[ma & mb & sampled])
    typical = float(np.percentile(inside, 75)) if len(inside) else 0.
    # Relative to this object, a strong boundary is more than local texture.
    separation = float(np.mean(np.asarray(cross) > max(4., 1.5*typical))) if len(cross) else 0.
    silhouette = ring & cues["background"]
    cloth_outside = cues["garment"] & ~footprint
    contours, _ = cv2.findContours(footprint.astype(np.uint8), cv2.RETR_EXTERNAL,
                                  cv2.CHAIN_APPROX_SIMPLE)
    perimeter = sum(cv2.arcLength(contour, True) for contour in contours)
    repeated = ((cues["garment"] & footprint).sum() / area > .65
                and _repeats_on_garment(rgb, footprint, (0, 0), cloth_outside))
    vals = {
        "footprint_pixels": int(footprint.sum()),
        "seed_continuity": float((footprint & seed).sum() / seed_area),
        "hair_attachment_rim": float((rim & previous.dilate(cues["hair"], 3)).sum()/max(1,rim.sum())),
        "skin_near_seed_fraction": float((seed & previous.dilate(cues["skin"], 4)).sum()/seed_area),
        "boundary_strength_fraction": separation,
        "shape_compactness": min(1., float(4*np.pi*area/max(1., perimeter)**2)),
        "silhouette_ring_fraction": float(silhouette.sum()/max(1,ring.sum())),
        "garment_ring_fraction": float((ring & cues["garment"]).sum()/max(1,ring.sum())),
        "garment_pattern_repeated": bool(repeated),
        "semantic_overlap": {name: float((mask & footprint).sum()/area) for name, mask in cues.items()},
        "legacy_seed_overlap": float((seed & cache["legacy_accessory"][crop]).sum()/seed_area),
        "H_seed_overlap": float((seed & cache["accessory"][crop]).sum()/seed_area),
    }
    return footprint, vals


def judgment(f, *, independent_garment=False):
    overlap = f["semantic_overlap"]
    if f["skin_near_seed_fraction"] >= .35 or overlap["skin"] >= .2:
        return "reject", "seed or footprint intersects independently identified facial/skin anatomy"
    if f["garment_pattern_repeated"]:
        return "reject", "footprint repeats a spatial pattern on adjacent garment"
    semantic_continuation = (overlap["garment"] >= .65 and f["garment_ring_fraction"] >= .25
                             and f["silhouette_ring_fraction"] < .1)
    if semantic_continuation and not independent_garment:
        return "reject", "garment consensus crosses the footprint boundary with no exposed silhouette"
    if f["garment_ring_fraction"] >= .5 and f["boundary_strength_fraction"] < .45:
        return "reject", "continuous garment around footprint and weak independent boundary"
    if f["hair_attachment_rim"] < .03 or f["seed_continuity"] < .55:
        return "abstain", "weak hair attachment or fragmented seed support"
    if f["boundary_strength_fraction"] < .32 or f["shape_compactness"] < .09:
        return "abstain", "no sufficiently independent closed object boundary"
    if (not independent_garment and overlap["garment"] >= .65
            and f["silhouette_ring_fraction"] < .1 and f["boundary_strength_fraction"] < .5):
        return "abstain", "garment overlap with insufficient independent separation"
    return "accept", "attached coherent seed with separate image boundary"


def corroborated_judgment(features):
    """Use RGB separation when the independently extracted source seed agrees."""
    return judgment(features, independent_garment=features["legacy_seed_overlap"] > .5)


def prior_inputs():
    with np.load(FROZEN / "shared_inputs.npz") as inputs:
        cache = dict(inputs)
    keys = ("hair", "accessory", "legacy_accessory", "schp", "bisenet",
            "matte", "head_neck", "face", "garment_alpha")
    baseline = resolve_hair_ownership(cache["source"], **{key: cache[key] for key in keys},
                                      mode="D", recover_accessory=True)
    cases = {"PA_04": (cache, baseline.accessory, BASE)}
    for name, stem in (("PA_13", "blue_bg_bows"), ("PA_16", "blue_bg_girl")):
        with np.load(SETUP / f"real_{stem}.npz") as inputs:
            portrait = dict(inputs)
        cases[name] = (portrait, portrait["prior"], BASE / f"real_{stem}")
    return cases, baseline


def legacy_experiment(cases):
    result = {}
    for name, (cache, _, _) in cases.items():
        schp, bis = cache["schp"], cache["bisenet"]
        # Use the existing face detector on the same frozen source through the
        # extractor; no semantic model or diffusion run is required.
        parsed = {"schp_labels": schp, "bisenet_res": {"parsing": bis},
                  "birefnet_alpha": cache["matte"], "experimental_accessory_discovery": False}
        status = {}
        for enabled in (False, True):
            try:
                layer = identity_extractor.extract(cache["source"], parse_data={
                    **parsed, "experimental_scalar_crown_vibrancy": enabled},
                    job_id=f"presence_{name}", save_debug=False)
            except ValueError as exc:
                if "truth value of an array" not in str(exc) or enabled:
                    raise
                status["unchanged_error"] = str(exc)
                continue
            mask = layer["original_accessory_mask"]
            status["experimental_pixels" if enabled else "default_pixels"] = int(mask.sum())
            if enabled:
                write(f"{name}_experimental_legacy", mask)
                if "default_pixels" in status:
                    status["exact_legacy_mask_parity"] = bool(np.array_equal(default, mask))
            else:
                default = mask.copy()
            status["face_bbox"] = [int(v) for v in layer["face_bbox"]]
        result[name] = status
    return result


def negative_categories(cache, plan):
    cue = evidence(cache, plan)
    selected = {}
    maximum = 2 * max(1, round(min(cache["source"].shape[:2]) / 100))
    # Match the exact frozen prompt generation, including its narrower skin label.
    frozen_groups = (cue["hair"], cache["head_neck"][scope(plan)] |
                     ((cache["schp"][scope(plan)] == 13) &
                      np.isin(cache["bisenet"][scope(plan)], [1, 14])),
                     plan["outside_cloth"], cue["background"])
    for name, group in zip(NEGATIVES, frozen_groups):
        selected[name] = previous.points(plan["negatives"] & group, 2, maximum)
    assert sum(selected.values(), []) == plan["negative"]
    return selected


def mask_overlay(path, rgb, mask, label):
    picture = Image.fromarray(tint(rgb, mask, (50, 207, 143)))
    canvas = Image.new("RGB", (picture.width, picture.height+23), (21, 26, 32))
    canvas.paste(picture, (0, 23))
    ImageDraw.Draw(canvas).text((5, 5), label, fill="white")
    canvas.save(path)


def run_case(case, cache, prior, engine, destination=None, *, frozen=None, audit=False):
    torch, predictor = engine
    start = time.perf_counter()
    plans = previous.proposals(cache, prior)
    initial_ms = (time.perf_counter()-start)*1000
    masks = {arm: np.zeros_like(prior) for arm in (*ARMS, *NEGATIVES, "all_negatives")}
    timings = dict(localization_ms=initial_ms, presence_ms=0., encoder_ms=0.,
                   **{f"{name}_decoder_ms": 0. for name in ARMS})
    records = []
    arrays = {}
    photo = cache["source"]
    locations = photo.copy()
    for index, plan in enumerate(plans):
        roi = scope(plan)
        rgb = photo[roi]
        start = time.perf_counter()
        cues = evidence(cache, plan)
        footprint, features = region_features(cache, plan, cues)
        decision, reason = judgment(features)
        categories = negative_categories(cache, plan)
        positive = previous.points(plan["core"] & footprint & ~previous.dilate(cues["skin"], 2),
                                   5, max(2, min(footprint.shape)//14))
        if decision == "accept" and not positive:
            decision, reason = "abstain", "independent footprint supplies no anatomically safe positive seed"
        # Require clearance from both the seed proposals and image object.
        # Garment parser labels are not reliable negatives across a ribbon.
        # Only use background or corroborated anatomy outside both envelopes.
        unsafe = previous.dilate(footprint | plan["support"], 5)
        justified = [[x, y] for category in ("hair", "skin", "background")
                     for x, y in categories[category] if not unsafe[y, x] and cues[category][y, x]]
        timings["presence_ms"] += (time.perf_counter()-start)*1000

        x0, y0, x1, y1 = plan["box"]
        bx0, by0, bx1, by1 = plan["prompt_box"]
        colour = {"accept": (40, 230, 100), "reject": (240, 70, 70), "abstain": (244, 189, 54)}[decision]
        cv2.rectangle(locations, (x0, y0), (x1-1, y1-1), colour, 2)
        cv2.rectangle(locations, (x0+bx0, y0+by0), (x0+bx1, y0+by1), (230,230,230), 1)
        cv2.putText(locations, f"{index} {decision}", (x0+3, y0+15), cv2.FONT_HERSHEY_SIMPLEX,
                    .43, colour, 1, cv2.LINE_AA)
        for x, y in plan["positive"]:
            cv2.circle(locations, (x0+x, y0+y), 3, (0,255,100), -1)
        for x, y in plan["negative"]:
            cv2.circle(locations, (x0+x, y0+y), 3, (255,35,45), -1)

        cache_key = f"region{index}_S2_0"
        frozen_mask = frozen[cache_key] if frozen is not None else None
        decoded = {}
        scores = {}
        if frozen_mask is not None:
            decoded["P0"] = frozen_mask
        if decision == "accept" or audit or frozen_mask is None:
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                torch.cuda.synchronize()
                start = time.perf_counter()
                predictor.set_image(np.ascontiguousarray(rgb))
                torch.cuda.synchronize()
                encoder_elapsed = (time.perf_counter()-start)*1000
                if decision == "accept":
                    timings["encoder_ms"] += encoder_elapsed

                def decode(key, pos, neg):
                    start = time.perf_counter()
                    mm, quality, _ = predictor.predict(
                        point_coords=np.asarray(pos+neg, np.float32),
                        point_labels=np.asarray([1]*len(pos)+[0]*len(neg), np.int32),
                        box=np.asarray(plan["prompt_box"], np.float32), multimask_output=False)
                    torch.cuda.synchronize()
                    if key in ARMS:
                        timings[f"{key}_decoder_ms"] += (time.perf_counter()-start)*1000
                    mask = mm[0].astype(bool)
                    decoded[key] = mask
                    scores[key] = previous.candidate_score(mask, quality[0], plan)
                    return mask

                if frozen_mask is None:
                    decode("P0", plan["positive"], [])
                if decision == "accept":
                    p1 = decode("P1", plan["positive"], [])
                    if frozen_mask is not None:
                        assert np.array_equal(p1, frozen_mask), (case, index)
                    clipped = decode("P2", positive, [])
                    if justified:
                        decode("P3", positive, justified)
                    else:
                        decoded["P3"] = clipped.copy()
                        scores["P3"] = {**scores["P2"], "reused_P2_no_eligible_negative": True}

                if audit:
                    for key, negative in categories.items():
                        if negative:
                            decode(key, plan["positive"], negative)
                        else:
                            decoded[key] = decoded["P0"].copy()
                        if case == "PA_04":
                            for number, point in enumerate(negative):
                                decode(f"point_{key}_{number}", plan["positive"], [point])
                    decode("all_negatives", plan["positive"], plan["negative"])

        for name, mask in decoded.items():
            if name in masks:
                masks[name][roi] |= mask
            if destination is not None:
                arrays[f"region{index}_{name}"] = mask
        record = dict(id=index, crop_xyxy=plan["box"], box_crop_xyxy=plan["prompt_box"],
                      decision=decision, reason=reason, features=features,
                      frozen_positives=plan["positive"], frozen_negatives=categories,
                      validated_positives=positive, justified_negatives=justified, scores=scores)
        records.append(record)
        if destination is not None:
            for label, mask in {"seed": plan["core"], "boundary_footprint": footprint,
                                "legacy": cache["legacy_accessory"][roi], **cues}.items():
                arrays[f"region{index}_{label}"] = mask
            if case.startswith("PA_"):
                region_path = destination / f"region_{index}"
                region_path.mkdir(exist_ok=True)
                save("source", rgb, directory=region_path)
                save("prompts", locations[roi], directory=region_path)
                for arm in ARMS:
                    if arm in decoded:
                        mask_overlay(region_path / f"{arm}.png", rgb, decoded[arm], f"{arm} | {decision}")
                (region_path / "assessment.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    for name in ARMS[1:]:
        timings[f"{name}_warm_stage_sum_ms"] = (timings["localization_ms"] + timings["presence_ms"]
                                                + timings["encoder_ms"] + timings[f"{name}_decoder_ms"])
        if name == "P3":
            timings[f"{name}_warm_stage_sum_ms"] += timings["P2_decoder_ms"]
    if destination is not None:
        save("source", photo, directory=destination)
        save("region_decisions_and_prompts", locations, directory=destination)
        for key in ("schp", "bisenet", "matte"):
            save(key, cache[key].astype(np.uint8), directory=destination)
        save("legacy", cache["legacy_accessory"], directory=destination)
        for name in ARMS:
            save(f"{name}_mask", masks[name], directory=destination)
            mask_overlay(destination / f"{name}_overlay.png", photo, masks[name], name)
        if arrays:
            np.savez_compressed(destination / "region_masks.npz", **arrays)
    return masks, {"regions": records, "timing": timings,
                   "counts": {key: sum(r["decision"] == key for r in records)
                              for key in ("accept", "reject", "abstain")}}


def eval_negative_points(case_path, valid, bow, records):
    evidence_path = case_path / "region_masks.npz"
    result = []
    with np.load(evidence_path) as arrays:
        for rec in records:
            i = rec["id"]
            x0, y0, x1, y1 = rec["crop_xyxy"]
            roi = np.s_[y0:y1, x0:x1]
            positive_truth = bow[roi] & valid[roi]
            p0 = arrays[f"region{i}_P0"]
            for category, points in rec["frozen_negatives"].items():
                for number, (x, y) in enumerate(points):
                    mask = arrays[f"region{i}_point_{category}_{number}"]
                    result.append({"region":i, "category":category, "source_xy":[x+x0,y+y0],
                        "evaluated":bool(valid[y+y0,x+x0]), "inside_evaluated_bow":bool(positive_truth[y,x]),
                        "bow_pixels_delta_from_P0":int((mask & positive_truth).sum()-(p0 & positive_truth).sum()),
                        "selected_other_pixels_delta":int((mask & ~positive_truth).sum() -
                                                          (p0 & ~positive_truth).sum())})
    return result


def photographs(promoted, cache, truth, baseline):
    frame_r4 = read(CEILING / "R4_composite.png")
    frame_p0 = read(BASE / "S2_composite.png")
    records = {"P0": json.loads((BASE / "metrics.json").read_text())["photo"]["S2"]}
    for name, mask in promoted.items():
        records[name] = previous.cached_photo(name, mask, cache, truth, baseline)
    return records, frame_p0, frame_r4


def export_prompt_audits(result):
    frozen = json.loads((BASE / "metrics.json").read_text(encoding="utf-8"))
    archives = {"PA_04": (BASE, frozen["cold"]["plans"]),
                "PA_13": (BASE / "real_blue_bg_bows", frozen["real_portrait_smoke"]["real_blue_bg_bows"]["plans"]),
                "PA_16": (BASE / "real_blue_bg_girl", frozen["real_portrait_smoke"]["real_blue_bg_girl"]["plans"])}
    for case, (directory, plans) in archives.items():
        out = OUT / case
        shutil.copy2(directory / "raw_candidate_masks.npz", out / "frozen_S0_to_S4_raw_candidates.npz")
        (out / "frozen_S0_to_S4_candidate_scores.json").write_text(
            json.dumps(plans, indent=2), encoding="utf-8")
        photo = read(out / "source.png")
        masks = np.load(out / "region_masks.npz")
        for record in result["cases"][case]["regions"]:
            index = record["id"]
            if record["decision"] != "accept":
                continue
            x0, y0, x1, y1 = record["crop_xyxy"]
            image = tint(photo[y0:y1, x0:x1], masks[f"region{index}_boundary_footprint"], (100, 190, 35))
            for x, y in record["validated_positives"]:
                cv2.circle(image, (x, y), 4, (0, 255, 110), -1)
            for x, y in record["justified_negatives"]:
                cv2.circle(image, (x, y), 4, (255, 40, 50), -1)
            save("validated_P2_and_P3_prompts", image, directory=out / f"region_{index}")
        masks.close()
    photo = read(OUT / "PA_04/source.png")
    with np.load(OUT / "PA_04/region_masks.npz") as masks:
        for category in NEGATIVES:
            candidates = [point for point in result["PA_04_single_negative_points"]
                          if point["category"] == category]
            worst = min(candidates, key=lambda point: point["bow_pixels_delta_from_P0"])
            rec = result["cases"]["PA_04"]["regions"][worst["region"]]
            index = rec["id"]
            px, py = worst["source_xy"]
            x0, y0, x1, y1 = rec["crop_xyxy"]
            local = [px-x0, py-y0]
            ordinal = rec["frozen_negatives"][category].index(local)
            lost = masks[f"region{index}_P0"] & ~masks[f"region{index}_point_{category}_{ordinal}"]
            image = tint(photo[y0:y1, x0:x1], lost, (255, 65, 55))
            cv2.circle(image, tuple(local), 5, (0, 235, 255), 2)
            save(f"PA_04_single_{category}_negative_lost_mask_overlay", image, directory=OUT)
    shutil.copy2(BASE / "S2_composite.png", OUT / "P0_frozen_S2_composite.png")
    shutil.copy2(CEILING / "R4_DIAGNOSTIC_ONLY.png", OUT / "R4_DIAGNOSTIC_ONLY.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.setRNGSeed(2026)
    cases, baseline = prior_inputs()
    legacy = legacy_experiment(cases)
    torch, predictor, model = previous.load_model("cuda")
    process = psutil.Process()
    torch.cuda.reset_peak_memory_stats()
    results, telemetry = {}, {}
    for name, (cache, prior, archived) in cases.items():
        dest = OUT / name
        dest.mkdir(exist_ok=True)
        with np.load(archived / "raw_candidate_masks.npz") as frozen:
            results[name], telemetry[name] = run_case(name, cache, prior, (torch, predictor), dest,
                                                      frozen=frozen, audit=True)
            assert np.array_equal(results[name]["P0"], read(archived / "S2_selected.png") > 0)
    for key, archive in (("PA_04","S3_selected.png"),):
        assert np.array_equal(results[key]["all_negatives"], read(cases[key][2]/archive)>0)
    fixtures = {}
    for fixture in previous.fixture_cases():
        cache, prior = previous.fixture_inputs(fixture)
        archived = BASE / "fixtures" / fixture.name / "raw_candidate_masks.npz"
        if archived.exists():
            with np.load(archived) as frozen:
                outputs, report = run_case(fixture.name, cache, prior, (torch,predictor), frozen=frozen)
        else:
            outputs, report = run_case(fixture.name, cache, prior, (torch,predictor))
        for arm in ARMS:
            report.setdefault("scores", {})[arm] = {
                "forbidden_px": int((outputs[arm] & fixture.forbidden).sum()),
                "mask_px": int(outputs[arm].sum()),
                **score(outputs[arm], fixture.accessory_truth, np.ones_like(prior))}
        report["kind"] = fixture.kind
        fixtures[fixture.name] = report
    warm = {}
    for case, (cache, prior, archive) in cases.items():
        with np.load(archive / "raw_candidate_masks.npz") as frozen:
            warm[case] = [run_case(case, cache, prior, (torch,predictor), frozen=frozen)[1]["timing"] for _ in range(3)]
    memory = {"peak_allocated_bytes": torch.cuda.max_memory_allocated(),
              "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
              "process_peak_working_set_bytes": process.memory_info().peak_wset}
    del predictor
    torch.cuda.empty_cache()

    # Evaluation annotations are loaded only after prompt generation, model
    # inference, acceptance decisions and all single-point counterfactuals.
    cache = cases["PA_04"][0]
    with np.load(FROZEN/"aligned_annotations.npz") as label_data:
        truth = dict(label_data)
    alignment = json.loads((FROZEN/"alignment.json").read_text())
    parts = {key: value & truth["bow_complete"]
             for key, value in previous.aligned_bow_components(cache, alignment).items()}
    key_names = ("bow_complete","scalp_hair","upper_braid","lower_braid","original_dress","exposed_skin")
    valid = np.logical_or.reduce([truth[k] for k in key_names]) & ~(truth["ambiguous"]|truth["overlap_contested"])
    pa04 = results["PA_04"]
    discovery = {name: previous.discovery_metrics(mask, pa04["P0"], truth, valid, parts)
                 for name,mask in pa04.items()}
    for name in ARMS:
        fp = pa04[name] & ~truth["bow_complete"] & valid
        fn = ~pa04[name] & truth["bow_complete"] & valid
        write(f"PA_04_{name}_fp_fn", tint(tint(cache["source"], fp), fn, (0, 165, 255)))
    # Replay nonempty candidates for the single PA_04 benchmark only.
    previous.OUT = OUT
    previous.write = write
    photographic, p0_frame, r4_frame = photographs(
        {n: pa04[n] for n in ARMS[1:] if pa04[n].any()}, cache, truth, baseline)
    additional = tuple(n for n in photographic if n != "P0")
    if additional:
        identity_report = dict(photographic)
        measure_identity(cache, identity_report, arms=additional, output_dir=OUT)
    panels = [("P0 frozen S2", p0_frame), *[(key, read(OUT/f"{key}_composite.png")) for key in additional],
              ("R4 DIAGNOSTIC ONLY", r4_frame)]
    for crop_name, (x0,y0,x1,y1) in {"full":(0,0,800,1024), "bow":(500,700,740,990),
                                    "wedge":(470,760,600,900)}.items():
        width, height = x1-x0, y1-y0
        sheet = Image.new("RGB",(width*len(panels),height+22),(20,24,27))
        draw = ImageDraw.Draw(sheet)
        for i,(label,rgb) in enumerate(panels):
            sheet.paste(Image.fromarray(rgb[y0:y1,x0:x1]),(i*width,22))
            draw.text((i*width+4,4),label,fill="white")
        sheet.save(OUT/f"PA_04_comparison_{crop_name}.png")
    for name, output in results.items():
        telemetry[name]["mask_pixels"] = {key:int(output[key].sum()) for key in ARMS}
    result = {"model":model, "memory":memory, "legacy_extractor":legacy, "PA_04_discovery":discovery,
              "PA_04_single_negative_points":eval_negative_points(OUT/"PA_04", valid, truth["bow_complete"],
                                                                  telemetry["PA_04"]["regions"]),
              "photographs":photographic, "cases":telemetry, "warm":warm,"fixtures":fixtures,
              "P4":"not run; contingent on satisfactory P2 presence and seed evidence",
              "input_hashes":{"shared_inputs":digest(FROZEN/"shared_inputs.npz"),
                              "aligned_annotations":digest(FROZEN/"aligned_annotations.npz")}}
    (OUT/"metrics.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    export_prompt_audits(result)
    print(OUT/"metrics.json")


if __name__ == "__main__":
    main()
