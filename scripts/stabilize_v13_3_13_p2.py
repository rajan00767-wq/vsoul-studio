"""Offline P2 stabilization using frozen SAM output and cached semantic layers."""
from functools import partial
import json
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from benchmark_v13_3_13_accessory_presence import OUT as PRESENCE, prior_inputs
from benchmark_v13_3_13_accessory_presence import evidence, region_features
import benchmark_v13_3_13_localized_accessory as accessory_benchmark
from diagnose_v13_3_13_quality_ceiling import FROZEN, OUT as CEILING, digest, read, save, tint
from evaluate_v13_3_13_hair_correction import blend, evaluate, measure_identity
from pipelines.uniform_swap.experimental_hair_ownership import (
    Ownership, _appearance, _garment_continuation, apply_ownership_alpha,
)
from pipelines.uniform_swap.ontology_registry import SCHP_CLOTHING_CLASSES

OUT = FROZEN.parent / "p2_stabilization"
write = partial(save, directory=OUT)


def replay_owner(cache, baseline, raw_mask):
    """The exact archived P-arm ownership equations."""
    accepted = (raw_mask & (cache["matte"] > 20) & ~cache["head_neck"] & ~baseline.reject_skin
                & ~((cache["schp"] == 2) & (cache["bisenet"] == 17)))
    return Ownership(baseline.hair & ~accepted, accepted, baseline.reject_skin,
                     baseline.garment & ~accepted, baseline.uncertain & ~accepted)


def render(cache, owner, *, block_garment_skin=False):
    pre_skin, pre_joint = apply_ownership_alpha(
        owner, cache["matte"], cache["head_neck"], cache["hair"] | cache["accessory"],
        cache["joint_alpha"], cache["skin_alpha"], mode="D", block_garment_skin=block_garment_skin)
    return blend(cache, pre_skin, pre_joint), (pre_skin, pre_joint)


def upper_anatomy(cache):
    ys = np.flatnonzero(cache["face"].any(axis=1))
    if not len(ys):
        return np.zeros_like(cache["face"])
    return np.broadcast_to(np.arange(len(cache["face"]))[:, None] <= ys[-1], cache["face"].shape)


def protect_anatomy(cache, baseline, owner):
    """Keep observed source scalp and face independent of accessory acceptance."""
    head = upper_anatomy(cache)
    schp_hair, bis_hair = cache["schp"] == 2, cache["bisenet"] == 17
    cloth = np.isin(cache["schp"], tuple(SCHP_CLOTHING_CLASSES)) & (cache["bisenet"] == 16)
    eligible = (head & (cache["matte"] > 20) & ~cache["head_neck"]
                & (schp_hair | bis_hair) & (cache["hair"] | baseline.hair) & ~cloth)
    _, labels = cv2.connectedComponents(eligible.astype(np.uint8), connectivity=8)
    anchored = np.unique(labels[eligible & schp_hair & bis_hair])
    scalp = eligible & np.isin(labels, anchored)
    # Preserve the existing independent visible-skin asset. A face mask
    # contributes through existing skin alpha and does not become accessory.
    face_or_neck = cache["face"] | cache["head_neck"]
    return Ownership(owner.hair | scalp, owner.accessory & ~(scalp | face_or_neck),
                     owner.reject_skin & ~(scalp | face_or_neck), owner.garment & ~(scalp | face_or_neck),
                     owner.uncertain & ~(scalp | face_or_neck)), scalp


def refine_leakage(cache, owner, baseline):
    """Only revisit unsupported hair claims along continuous garment."""
    rgb = cache["source"]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    head = upper_anatomy(cache)
    schp_hair, bis_hair = cache["schp"] == 2, cache["bisenet"] == 17
    cloth = np.isin(cache["schp"], tuple(SCHP_CLOTHING_CLASSES))
    joint = owner.hair | owner.accessory
    outside = cloth & ~joint & ~cache["head_neck"] & (cache["matte"] > 20)
    continued = _garment_continuation(cv2.GaussianBlur(lab, (5, 5), 0), outside)
    hair_distance = _appearance(lab, (schp_hair & bis_hair) & baseline.hair)
    # Do not reclassify admitted ribbon, hair consensus or the source head.
    remove = (owner.hair & ~owner.accessory & ~head & ~cache["head_neck"] & cloth
              & continued & ~(schp_hair & bis_hair) & (hair_distance > 3.2))
    skin_like = _appearance(lab, cache["head_neck"]) < 2.4
    skin_evidence = (cache["schp"] == 13) | (cache["bisenet"] == 14)
    rejected_skin = (joint & ~head & ~cache["head_neck"] & (cache["garment_alpha"] >= 128)
                     & ~owner.accessory & ~(schp_hair & bis_hair) & skin_like
                     & skin_evidence & (hair_distance > 3.2))
    return Ownership(owner.hair & ~(remove | rejected_skin), owner.accessory,
                     owner.reject_skin | rejected_skin, owner.garment | remove,
                     owner.uncertain & ~(remove | rejected_skin)), remove, rejected_skin


def weights(result):
    _, ga, sa, ja = result
    g, s, j = [x.astype(np.float32)/255 for x in (ga,sa,ja)]
    a = np.dstack((j, s*(1-j), g*(1-s)*(1-j), (1-g)*(1-s)*(1-j)))
    assert np.allclose(a.sum(axis=2), 1)
    return a


def photometrics(name, cache, truth, owner, result):
    report = evaluate(name, cache, truth, owner.hair, owner.accessory, result, output_dir=OUT)
    bow = truth["bow_complete"] & ~(truth["ambiguous"] | truth["overlap_contested"])
    dist = np.abs(result[0].astype(np.int16)-cache["source"]).max(axis=2)
    report["bow_source_RGB_match_px"] = int((bow & (result[3]>=128) & (dist<=8)).sum())
    return report


def comparison(cache, photographs):
    y, x = np.nonzero(cache["face"])
    top = (max(0, int(x.min())-80), max(0,int(y.min())-90),
           min(cache["face"].shape[1],int(x.max())+80), int(y.min()+.72*(y.max()-y.min())))
    for name, box in {"head":top, "full":(0,0,800,1024), "bow":(500,700,740,990),
                      "wedge":(470,760,600,900)}.items():
        x0,y0,x1,y1=box
        width,height=x1-x0,y1-y0
        frames=[("Source RGB",cache["source"]), *photographs.items()]
        columns = 3
        sheet = Image.new("RGB",(columns*width,(height+24)*((len(frames)+columns-1)//columns)),(20,24,28))
        draw = ImageDraw.Draw(sheet)
        for i,(label,photo) in enumerate(frames):
            col,row=i%columns*width,i//columns*(height+24)
            crop=photo[y0:y1,x0:x1]
            sheet.paste(Image.fromarray(crop),(col,row+24))
            draw.text((col+5,row+5),label,fill="white")
            write(f"{label}_comparison_crop_{name}",crop)
        sheet.save(OUT/f"comparison_{name}.png")
    return top


def presence_diagnostics():
    # Audit the existing fixture gate only after verifying photographic parity
    # and applying the anatomy correction. This does not rerun SAM.
    original = json.loads((PRESENCE / "metrics.json").read_text())["fixtures"]
    results = {}
    for fixture in accessory_benchmark.fixture_cases():
        data = original[fixture.name]
        if fixture.name != "neg_checked_garment" and (
                fixture.kind != "positive" or data["scores"]["P2"]["mask_px"]):
            continue
        cache, prior = accessory_benchmark.fixture_inputs(fixture)
        plans = accessory_benchmark.proposals(cache, prior)
        existing_regions = data["regions"]
        assert [list(plan["box"]) for plan in plans] == [r["crop_xyxy"] for r in existing_regions]
        entries = []
        for i, (plan, record) in enumerate(zip(plans, existing_regions)):
            x0, y0, x1, y1 = plan["box"]
            rgb = fixture.rgb[y0:y1, x0:x1]
            footprint, _ = region_features(cache, plan, evidence(cache, plan))
            target = fixture.accessory_truth[y0:y1, x0:x1]
            hair = fixture.hair_mask[y0:y1, x0:x1]
            _, _, stats, _ = cv2.connectedComponentsWithStats(target.astype(np.uint8), connectivity=8)
            distance = cv2.distanceTransform((~hair).astype(np.uint8), cv2.DIST_L2, 5)
            entry = {"decision":record["decision"], "reason":record["reason"], "features":record["features"],
                     "fixture_truth_components_in_crop":len(stats)-1,
                     "fixture_truth_min_distance_to_supplied_hair_px":float(distance[target].min())
                     if target.any() and hair.any() else None}
            entries.append(entry)
            overlay=tint(tint(rgb,footprint,(246,206,40)),target,(45,211,175))
            write(f"fixture_{fixture.name}_region{i}_footprint_and_truth",overlay)
        results[fixture.name] = {"kind":fixture.kind, "regions":entries, "P2":data["scores"]["P2"]}
    return results


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cases, baseline = prior_inputs()
    cache=cases["PA_04"][0]
    with np.load(FROZEN/"aligned_annotations.npz") as labels:
        truth=dict(labels)
    photo_report = {}
    owners,results,pres = {},{},{}
    reproduction = {}
    raw={}
    for name in ("P0","P1","P2"):
        raw[name]=read(PRESENCE/"PA_04"/f"{name}_mask.png")>0
        owners[name]=replay_owner(cache,baseline,raw[name])
        results[name],pres[name]=render(cache,owners[name])
        old=PRESENCE/("P0_frozen_S2_composite.png" if name=="P0" else f"{name}_composite.png")
        changed=(results[name][0]!=read(old)).any(axis=2)
        reproduction[name]={"rgb_changed_px":int(changed.sum()),"archived_image_sha256":digest(old)}
        assert not changed.any(), name
        photo_report[name]=photometrics(name,cache,truth,owners[name],results[name])
    # Freeze raw segmentation and audit each change only in accepted ownership.
    timings=[]
    for _ in range(5):
        t0=time.perf_counter()
        scalp_owner, scalp=protect_anatomy(cache,baseline,owners["P2"])
        final, dress_rejected, skin_rejected=refine_leakage(cache,scalp_owner,baseline)
        timings.append((time.perf_counter()-t0)*1000)
    for name,owner in (("P2_anatomy",scalp_owner),("P2_stabilized",final)):
        owners[name]=owner
        results[name],pres[name]=render(cache,owner,block_garment_skin=name=="P2_stabilized")
        photo_report[name]=photometrics(name,cache,truth,owner,results[name])
    head=upper_anatomy(cache)
    w={k:weights(v) for k,v in results.items()}
    leakage=head & (cache["matte"]>=128) & (w["P2"][...,3]>.5) & (w["P0"][...,3]<.5)
    atlas={"source":cache["source"],"source_bled":cache["source_rgb"],"raw_hair":cache["hair"],
           "head_neck":cache["head_neck"],"face":cache["face"],"matte":cache["matte"],
           "hairline_regression":leakage,"scalp_anatomy":scalp,
           "dress_rejected":dress_rejected,"skin_rejected":skin_rejected}
    report={"parity":reproduction,"photo":photo_report,"stabilization_prep_ms":timings,
            "verified_source_background_RGB":[211,211,211],"coverage_enabled":True,
            "raw_P2_segmentation_sha256":digest(PRESENCE/"PA_04/P2_mask.png"),
            "input_cache_sha256":digest(FROZEN/"shared_inputs.npz"),
            "candidate_sha256":str(cache["candidate_sha256"]),
            "candidate_to_processing_affine":cache["registration"].tolist(),
            "no_models_for_render":True,"hairline":{}}
    for name,result in results.items():
        rgb,g,s,j=result
        weight=w[name]
        atlas.update({f"{name}_{key}":value for key,value in (
            ("RGB",rgb),("effective_GSJ",np.dstack([g,s,j])),("precoverage_SJ",np.dstack(pres[name])),
            ("source_weights_JSGB",weight),("raw_hair_ownership",owners[name].hair),
            ("raw_accessory_ownership",owners[name].accessory))})
        write(f"{name}_background_weight",np.rint(weight[...,3]*255).astype(np.uint8))
        write(f"{name}_hairline_trace",tint(rgb,leakage&(weight[...,3]>.5)))
        report["hairline"][name]={"background_majority_in_regression_set_px":int((leakage&(weight[...,3]>.5)).sum()),
                                  "in_regression_set_canvas_exact_px":int((leakage & (rgb==211).all(axis=2)).sum()),
                                  "mean_source_skin_weight":float(weight[...,1][leakage].mean()),
                                  "mean_joint_weight":float(weight[...,0][leakage].mean()),
                                  "mean_background_weight":float(weight[...,3][leakage].mean())}
    report["hairline"]["regression_set_px"]=int(leakage.sum())
    report["hairline"]["source_BiSeNet_hair_px"]=int((leakage&(cache["bisenet"]==17)).sum())
    report["hairline"]["reassigned_scalp_px"]=int((leakage&scalp).sum())
    report["hairline"]["P1_vs_P2_new_foreground_holes_match"]=bool(np.array_equal(
        leakage,head&(cache["matte"]>=128)&(w["P1"][...,3]>.5)&(w["P0"][...,3]<.5)))
    valid=~(truth["ambiguous"]|truth["overlap_contested"])
    bow=truth["bow_complete"]&valid
    p2_bow = bow & (results["P2"][3] >= 128)
    final_bow = bow & (results["P2_stabilized"][3] >= 128)
    dress=truth["original_dress"]&valid
    source = {name: weight[...,0]+weight[...,1] for name,weight in w.items()}
    wedge=np.zeros_like(valid)
    wedge[760:900,470:600]=True
    wedge &= valid & truth["exposed_skin"] & ~cache["face"] & (cache["garment_alpha"]>=128)
    retained_wedge=wedge&(source["P2_stabilized"]>=.5)
    report["bow_transition"]={
        "majority_gained_px":int((final_bow&~p2_bow).sum()),
        "majority_lost_px":int((p2_bow&~final_bow).sum()),
        "changed_RGB_px":int((bow & (results["P2"][0]!=results["P2_stabilized"][0]).any(axis=2)).sum()),
    }
    report["leakage_trace"]={
        "dress_majority_pixels_removed":int((dress&(source["P2"]>=.5)&(source["P2_stabilized"]<.5)).sum()),
        "wedge_retained_px":int(retained_wedge.sum()),
        "wedge_retained_hair_ownership_px":int((retained_wedge & final.hair).sum()),
        "wedge_retained_accessory_ownership_px":int((retained_wedge & final.accessory).sum()),
        "wedge_retained_joint_dominant_px":int((retained_wedge & (w["P2_stabilized"][...,0]>=.5)).sum()),
        "wedge_retained_skin_dominant_px":int((retained_wedge & (w["P2_stabilized"][...,1]>=.5)).sum()),
        "wedge_retained_dual_parser_hair_px":int((retained_wedge&(cache["schp"]==2)&(cache["bisenet"]==17)).sum()),
    }
    write("wedge_remaining_evaluated_source",tint(results["P2_stabilized"][0],retained_wedge))
    report["raw_P2"]=json.loads((PRESENCE/"metrics.json").read_text())["PA_04_discovery"]["P2"]
    for key,image in atlas.items():
        if key in ("raw_hair","head_neck","face","matte","hairline_regression",
                   "scalp_anatomy","dress_rejected","skin_rejected"): write(key,image)
    np.savez_compressed(OUT/"rgb_alpha_attribution.npz",**atlas)
    comparison(cache,{name:result[0] for name,result in results.items()})
    if report["hairline"]["P2_stabilized"]["background_majority_in_regression_set_px"] < leakage.sum():
        report["presence_diagnostics"] = presence_diagnostics()
    identity=dict(photo_report)
    measure_identity(cache,identity,arms=tuple(results),output_dir=OUT)
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(OUT/"metrics.json")


if __name__=="__main__":
    main()
