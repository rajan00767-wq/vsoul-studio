"""Compile ten-case photographic assessment independently of SAM output."""
import hashlib
import json

import numpy as np

from benchmark_v13_3_13_final_transform_stabilization import Experiment
from diagnose_v13_3_13_quality_ceiling import aligned_bow_components, read, save
from stabilize_v13_3_13_p2 import FROZEN, prior_inputs
from validate_v13_3_13_final_transforms import CASES, transform
from verify_v13_3_13_independent_objects import verify_objects


def main():
    root = Experiment.target
    metrics = json.loads((root/"metrics.json").read_text())
    assert sum(len(cases) for cases in metrics["cases"].values()) == 10
    cache = prior_inputs()[0]["PA_04"][0]
    alignment = json.loads((FROZEN/"alignment.json").read_text())
    components = aligned_bow_components(cache, alignment)
    with np.load(FROZEN/"aligned_annotations.npz") as data:
        excluded = data["ambiguous"] | data["overlap_contested"]
        original_dress = data["original_dress"]
    frozen = read(root.parent/"Final_composite.png")
    frozen_sam = read(root.parent/"frozen_P2_raw_accessory.png")
    frozen_accessory = read(root.parent/"Final_accessory.png")>0
    counts={}
    for suite, results in metrics["cases"].items():
        counts[suite]=dict(original=0, sampled=0, independent=0)
        for name, kind, params in CASES:
            path=root/suite/name
            result=results[name]
            candidate=read(path/"composite.png")
            source=read(path/"source.png")
            valid=read(path/"valid.png")>0
            assert not read(path/"effective_alpha.png")[~valid].any()
            assert (candidate[~valid] == 211).all()
            if kind=="baseline":
                assert np.array_equal(candidate,frozen)
                assert np.array_equal(read(path/"raw_sam.png"),frozen_sam)
            joint=read(path/"joint_alpha.png").astype(float)/255
            skin=read(path/"skin_alpha.png").astype(float)/255
            expected={key:transform(mask,kind,params) for key,mask in components.items()}
            garment=transform(original_dress,kind,params) & (read(path/"garment_alpha.png")>=128)
            valid &= ~transform(excluded,kind,params)
            assessment=verify_objects(source,candidate,joint+skin*(1-joint),valid,expected,garment)
            result["independent_object_validator"]=assessment
            with np.load(path/"halo_attribution.npz") as halo:
                matte = halo["matte"]
                bright = halo["bright"]
                result["experiment"]["halo"]["below_035_and_near_source_background"] = int(
                    (bright & (matte < 255*.35) & halo["near_estimated_background"]).sum())
                result["experiment"]["halo"]["opaque_at_source"] = int((bright & (matte >= 230)).sum())
                result["experiment"]["halo"]["alpha_in_inversion_band"] = int(
                    (bright & (matte >= 255*.35) & (matte <= 255*.9)).sum())
            if result["presence_segmentation"]:
                reference = transform(frozen_accessory,kind,params)
                accepted = read(path/"accessory.png")>0
                raw = read(path/"raw_sam.png")>0
                source_weight = joint+skin*(1-joint)
                covered = np.zeros_like(reference)
                for region in result["presence_segmentation"]["regions"]:
                    if region["decision"] == "accept":
                        x,y,r,b = region["crop"]
                        covered[y:b,x:r] = True
                missing = reference & ~accepted
                stage_audit = {
                    "reference_outside_accepted_sam_crop": reference & ~covered,
                    "missing_at_raw_SAM_inside_crop": missing & covered & ~raw,
                    "missing_removed_by_ownership": missing & raw,
                    "accepted_but_source_below_half": reference & accepted & (source_weight < .5),
                }
                result["missing_reference_attribution"] = {key:int(mask.sum()) for key,mask in stage_audit.items()}
                np.savez_compressed(path/"missing_reference_attribution.npz", **stage_audit)
                overlay=candidate.copy()
                overlay[stage_audit["missing_at_raw_SAM_inside_crop"]] = (236,62,77)
                overlay[stage_audit["missing_removed_by_ownership"]] = (247,191,56)
                save("missing_reference_attribution",overlay,directory=path)
                for plan in result["experiment"].get("plans",()):
                    plan["stable_dress_prompts"] = sum(bool(garment[y,x] & valid[y,x])
                       for x,y in plan["stable_positives"])
                    plan["stable_bow_prompts"] = sum(bool(valid[y,x] and any(mask[y,x] for mask in expected.values()))
                       for x,y in plan["stable_positives"])
            result["rgb_sha256"]=hashlib.sha256((path/"composite.png").read_bytes()).hexdigest()
            counts[suite]["original"]+=result["pass"]
            counts[suite]["sampled"]+=result["corrected_pass"]
            counts[suite]["independent"]+=assessment["status"]=="PASS"
    metrics["counts"]=counts
    metrics["wider_context_control"]=json.loads((root/"wider_context_control.json").read_text())
    metrics["regression"]={"previous_focused_passed":97,"expanded_passed":126,
                           "inherited_failures":4,"passing_subtests":4}
    metrics["delivery_selection"]="Reviewed controls, experimental photos kept as separate arms"
    metrics["annotation_usage"]="Post-inference evaluation only. No reference mask entered proposals or SAM."
    metrics["experimental_rounds"]={
        "1":["context_only","prompts_only","expanded"],"2":["normalized_local"]}
    (root/"authoritative_metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
