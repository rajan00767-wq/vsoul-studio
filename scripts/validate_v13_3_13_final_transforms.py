"""Run the ten historical transform cases on the final offline H path."""
import argparse
import json
from pathlib import Path
import time
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from build_v13_3_13_evidence import accessory_for
import run_v13_3_13_transformation_suite as suite
import pipelines.uniform_swap.compositor as compositor
from pipelines.uniform_swap.garment_registrar import garment_registrar
from pipelines.uniform_swap.ontology_registry import SCHP_CLOTHING_CLASSES
from benchmark_v13_3_13_accessory_presence import corroborated_judgment, evidence, judgment, region_features, scope
from benchmark_v13_3_13_localized_accessory import load_model, proposals, points, dilate
from finalize_v13_3_13_pa04 import OUT, finalize
from stabilize_v13_3_13_p2 import PRESENCE, prior_inputs
from diagnose_v13_3_13_quality_ceiling import read, save
from pipelines.uniform_swap.experimental_hair_ownership import resolve_hair_ownership
from pipelines.uniform_swap.quality_validator import validate_sampled_bottom
from benchmark_v13_3_13_final_presence import grouping, textile_continuity

CASES = [
    ("test_01_baseline", "baseline", {}),
    ("test_02_horizontal_mirroring", "mirror", {}),
    ("test_03_resolution_600x768", "scale_600x768", {"res":(600,768)}),
    ("test_04_translation", "trans_25x_20y", {"dx":25,"dy":20}),
    ("test_05_crop_shift", "crop_shift", {"shift_up":30}),
]


def transform(value, kind, parameters, *, rgb=False):
    if kind=="scale_600x768" and not rgb:
        return cv2.resize(value.astype(np.uint8),(600,768),interpolation=cv2.INTER_NEAREST).astype(value.dtype)
    zero = suite.BG_COLOR if rgb else 0
    source=value.astype(np.uint8) if value.dtype==bool else value
    return suite.apply_transform(source,kind,parameters,zero)[0].astype(value.dtype)


def reference_frame(array, kind, parameters, shape):
    if kind == "baseline":
        return array
    if kind == "mirror":
        return array[:, ::-1]
    if kind == "scale_600x768":
        return cv2.resize(array, shape[::-1], interpolation=cv2.INTER_NEAREST)
    result = np.zeros(shape, dtype=array.dtype)
    if kind == "trans_25x_20y":
        dx, dy = parameters["dx"], parameters["dy"]
        result[:-dy, :-dx] = array[dy:, dx:]
    else:
        shift = parameters["shift_up"]
        result[shift:] = array[:-shift]
    return result


def p2_infer(cache, prior, torch, predictor, *, audit=None, valid=None, robust=None, capture_regions=False):
    robust = audit is not None if robust is None else robust
    if valid is None and (robust or audit is not None):
        valid = np.ones_like(prior, dtype=bool)
    if capture_regions and audit is None:
        raise ValueError("Region capture requires an audit dictionary")
    t=time.perf_counter()
    cv2.setRNGSeed(2026)
    plans=proposals(cache,prior)
    localization=(time.perf_counter()-t)*1000
    presence=0.
    t=time.perf_counter()
    decided=[]
    historical_regions = []
    for plan in plans:
        cues = evidence(cache, plan)
        footprint, diagnostics = region_features(cache, plan, cues)
        historical_regions.append((cues, footprint, diagnostics))
    for index, (plan, (cues, footprint, diagnostics)) in enumerate(zip(plans, historical_regions)):
        historical = judgment(diagnostics)
        shape = footprint
        status, reason = historical
        roi = scope(plan)
        if audit is not None:
            for key, mask in dict(seed=plan["core"], footprint=footprint, **cues).items():
                full = np.zeros_like(prior)
                full[roi] = mask & valid[roi]
                audit[f"region_{index}_{key}"] = full
        if robust:
            features = diagnostics.copy()
            if not valid[roi].all():
                cv2.setRNGSeed(2026)
                shape, features = region_features(cache, plan, cues, valid_domain=valid)
            continuity, pieces, components = grouping(cache, plan, features, valid=valid[roi])
            repeat = textile_continuity(cache, plan)
            features["garment_pattern_repeated"] |= repeat
            if historical[0] != "accept":
                features["seed_continuity"] = continuity
                if (pieces is not None and diagnostics["seed_continuity"] < .55
                        and continuity >= .55):
                    shape = pieces
            status, reason = corroborated_judgment(features)
            if audit is not None:
                audit[f"region_{index}_features"] = dict(historical=diagnostics, corrected=features,
                    historical_decision=historical, textile_repeat=repeat, grouped_support=components)
                if capture_regions:
                    final_footprint = np.zeros_like(prior)
                    final_footprint[roi] = shape & valid[roi]
                    audit[f"region_{index}_selected_footprint"] = final_footprint
            shape = shape & valid[roi]
        pos=points(plan["core"]&shape&~dilate(cues["skin"],2),5,max(2,min(shape.shape)//14))
        if status != "accept":
            pos = []
        elif not pos:
            status,reason="abstain","no anatomically safe positive"
        decided.append((plan,status,reason,pos))
    presence=(time.perf_counter()-t)*1000
    output=np.zeros_like(prior)
    t=time.perf_counter()
    regions=[]
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
        for plan,status,reason,pos in decided:
            region=scope(plan)
            entry = {"crop":plan["box"],"prompt_box":plan["prompt_box"],
                     "decision":status,"reason":reason,"positives":pos}
            if audit is not None and robust:
                entry.update(audit.pop(f"region_{len(regions)}_features"))
            regions.append(entry)
            if status!="accept": continue
            predictor.set_image(np.ascontiguousarray(cache["source"][region]))
            masks,_,_=predictor.predict(point_coords=np.asarray(pos,np.float32),
               point_labels=np.ones(len(pos),np.int32),box=np.asarray(plan["prompt_box"],np.float32),
               multimask_output=False)
            decoded = masks[0].astype(bool)
            output[region] |= decoded
            if capture_regions:
                full = np.zeros_like(prior)
                full[region] = decoded & valid[region]
                audit[f"region_{len(regions)-1}_raw"] = full
    torch.cuda.synchronize()
    return output,{"localization_ms":localization,"presence_ms":presence,
                   "SAM_encoder_decoder_ms":(time.perf_counter()-t)*1000,"regions":regions}


def registered_cache(src, raw, valid, job, target):
    parse=suite.semantic_parser.parse_source(src,job_id=job+"_source")
    layer=suite.identity_extractor.extract(src,job_id=job,parse_data={
        **parse,"experimental_accessory_discovery":False,"experimental_scalar_crown_vibrancy":True},
        save_debug=False)
    schp,bis=parse["schp_labels"],parse["bisenet_parsing"]
    garment=np.isin(schp,tuple(SCHP_CLOTHING_CLASSES))|(bis==16)
    accessory,_,_=accessory_for("H",src,parse,layer,garment)
    captures={}
    base_comp=compositor._apply_complementary_coverage
    base_blend=compositor._blend_straight_rgba
    base_register=garment_registrar.compute_registration_matrix
    def cap(g,s,j,**kw):
        captures.update(garment_alpha=g.copy(),skin_alpha=s.copy(),joint_alpha=j.copy())
        return base_comp(g,s,j,**kw)
    def plates(base, opacity, rgb, alpha):
        key="garment_rgb" if "garment_rgb" not in captures else "source_rgb"
        captures[key]=rgb.copy()
        return base_blend(base,opacity,rgb,alpha)
    def registration(*args,**kwargs):
        result=base_register(*args,**kwargs)
        captures["registration"]=result[0].copy()
        return result
    height,width=src.shape[:2]
    comp_layer={**layer,"original_hair_mask":layer["original_hair_mask"]|accessory,
       "original_accessory_mask":accessory,"enable_complementary_coverage":True,
       "cues":{"ref_type":"vest","has_vest":True},"valid_domain":valid}
    with (patch.object(compositor,"_apply_complementary_coverage",cap),
          patch.object(compositor,"_blend_straight_rgba",plates),
          patch.object(garment_registrar,"compute_registration_matrix",registration)):
        result=compositor.uniform_compositor.composite(
             raw_vae_img=Image.fromarray(raw),normalized_source_img=Image.fromarray(src),
             identity_layer=comp_layer,raw_quality={},
             config=suite.UniformSwapConfig(compositor_version="v13_3_10",
                 background_color=suite.BG_COLOR,output_resolution=(width,height)),
             job_id=job,debug_dir=target/"registered")
    if "source_rgb" not in captures:
        captures["source_rgb"]=src.copy()
    inputs={**captures,"source":src,"hair":layer["original_hair_mask"]&valid,
       "accessory":accessory&valid,"legacy_accessory":layer["original_accessory_mask"]&valid,
       "head_neck":layer["authentic_head_neck_mask"]&valid,"face":layer["original_face_mask"]&valid,
       "schp":np.where(valid,schp,0),"bisenet":np.where(valid,bis,0),
       "matte":np.where(valid,parse["birefnet_alpha"],0).astype(np.uint8)}
    for key in ("schp_hair_prob", "schp_clothing_prob"):
        if parse.get(key) is not None:
            inputs[key] = np.where(valid, parse[key], 0).astype(np.float32)
    return inputs,layer,{k:result.get(k) for k in ("registration_scale","registration_dx","registration_dy")}


def recovery(cache):
    keys=("hair","accessory","legacy_accessory","schp","bisenet","matte","head_neck","face","garment_alpha")
    return resolve_hair_ownership(cache["source"],**{k:cache[k] for k in keys},
                                  mode="D",recover_accessory=True)


def main(*, robust=False, rerun_padded=False, experiment=None):
    target=experiment.target if experiment else OUT/("transformation_robustness" if robust else "transformations")
    target.mkdir(parents=True,exist_ok=True)
    base=prior_inputs()[0]["PA_04"][0]
    source=base["source"]
    raw=read(suite.RAW_PATH)
    frozen=read(PRESENCE/"PA_04/P2_mask.png")>0
    baseline,base_owner,*_=finalize(base,recovery(base),frozen)
    assert np.array_equal(baseline[0],read(OUT/"Final_composite.png"))
    validator=suite.QualityValidator()
    torch,predictor, model=load_model("cuda")
    report={"model":model,"unchanged_quality_validator":True,
            "baseline_accepted_accessory":int(base_owner.accessory.sum()),"cases":{}}
    if rerun_padded:
        report = json.loads((target/"metrics.json").read_text(encoding="utf-8"))
        assert sum(len(rows) for rows in report["cases"].values()) == 10
    for suite_name,reextract in (("suite_a_geometry",False),("suite_b_end_to_end",True)):
        if rerun_padded and not reextract:
            continue
        report["cases"].setdefault(suite_name, {})
        for case,kind,params in CASES:
            if rerun_padded and kind not in ("trans_25x_20y", "crop_shift"):
                continue
            path=target/suite_name/case
            path.mkdir(parents=True,exist_ok=True)
            transformed,valid=suite.apply_transform(source,kind,params,suite.BG_COLOR)
            expected,_=suite.apply_transform(baseline[0],kind,params,suite.BG_COLOR)
            case_started = time.perf_counter()
            audit = {} if robust else None
            if reextract:
                cached,semantic,registration=registered_cache(transformed,transform(raw,kind,params,rgb=True),
                                                              valid,f"final_{case}",path)
                register_ms = (time.perf_counter()-case_started)*1000
                prior=recovery(cached)
                proposal,latency=p2_infer(cached,prior.accessory,torch,predictor,audit=audit,valid=valid)
                proposal &= valid
            else:
                image_keys={"source","source_rgb","garment_rgb"}
                cached={key:transform(base[key],kind,params,rgb=key in image_keys) for key in
                        ("source","source_rgb","garment_rgb","garment_alpha","skin_alpha","joint_alpha",
                         "hair","accessory","legacy_accessory","head_neck","face","schp","bisenet","matte")}
                cached["source"]=transformed
                prior=recovery(cached)
                proposal=transform(frozen,kind,params)
                semantic={}
                registration={"registration_note":"pre-registered RGB and alphas transported together with source"}
                latency=None
            cached["valid_domain"]=valid
            historical_proposal = proposal
            local = None
            if experiment and reextract and kind != "baseline":
                proposal, local = experiment.segment(cached, proposal, audit, latency, torch, predictor, path)
            final,owner,_,edge,_,_,stage=finalize(cached,prior,proposal)
            img=final[0]
            # Valid sampling never changes the validator or gate thresholds.
            # All transported/re-extracted source layers are empty on fill.
            assert np.all(img[~valid]==211)
            assert all(not alpha[~valid].any() for alpha in final[1:])
            if robust and reextract and kind == "baseline":
                assert np.array_equal(img, baseline[0]), "Suite B baseline photo diverged"
            a=(final[1]>0)|(final[2]>0)|(final[3]>0)
            expected_area=int(base_owner.accessory.sum())
            if reextract and kind=="scale_600x768": expected_area=int(expected_area*.75**2)
            elif reextract and kind=="crop_shift": expected_area=int(expected_area*.85)
            elif not reextract: expected_area=int(transform(base_owner.accessory,kind,params).sum())
            semantic.update(
                 original_hair_mask=owner.hair|owner.accessory,original_accessory_mask=owner.accessory,
                 original_face_mask=cached["face"],authentic_head_neck_mask=cached["head_neck"],
                 valid_domain=valid,full_person_alpha=np.maximum.reduce(final[1:]),
                 expected_accessory_pixels=expected_area,cues={"ref_type":"vest","has_vest":True})
            validation_started = time.perf_counter()
            result=validator.validate_candidate(candidate_image=img,source_image=transformed,
                         identity_layer=semantic,job_id=f"final_gate_{suite_name}_{case}",
                         background_rgb=suite.BG_COLOR,uniform_path=suite.UNIFORM_REF_PATH)
            validation_ms = (time.perf_counter()-validation_started)*1000
            if robust:
                corrected = validate_sampled_bottom(img, suite.BG_COLOR, semantic["full_person_alpha"], valid)
                corrected_defects = [key for key in result["defects"] if key not in corrected]
                corrected_defects.extend(key for key, gate in corrected.items() if gate["status"] == "FAIL")
                for key in ("schp", "bisenet", "hair", "schp_hair_prob", "schp_clothing_prob"):
                    if key in cached:
                        audit[key] = cached[key]
                audit.update(valid=valid, recovered_prior=prior.accessory, sam=proposal, accessory=owner.accessory,
                             forward_reference=transform(base_owner.accessory,kind,params))
                np.savez_compressed(path/"reference_presence.npz", **{
                    key:reference_frame(value.astype(np.uint8) if value.dtype == bool else value,
                                        kind,params,source.shape[:2]) for key,value in audit.items()})
                save("skin_alpha", final[2], directory=path)
                save("effective_alpha", semantic["full_person_alpha"], directory=path)
                save("raw_sam", proposal, directory=path)
                overlay = img.copy()
                reference = audit["forward_reference"]
                overlay[reference & ~owner.accessory] = (244, 65, 65)
                overlay[owner.accessory & ~reference] = (48, 205, 240)
                save("accessory_comparison", overlay, directory=path)
            diff,stats=suite.compute_difference_map(img,expected,valid)
            for key,arr in {"source":transformed,"expected":expected,"composite":img,"valid":valid,
                            "accessory":owner.accessory,"hair":owner.hair,"face":cached["face"],
                            "joint_alpha":final[3],"garment_alpha":final[1],"diff":diff}.items():
                save(key,arr,directory=path)
            for key,arr in suite.extract_crops(img,kind).items():
                save(key,arr,directory=path)
            report["cases"][suite_name][case]={
                "pass":bool(result["passed"]),"defects":result["defects"],"warnings":result.get("warnings",[]),
                "checks":result["checks"],"valid_px":int(valid.sum()),"invalid_foreground_px":int((~valid&a).sum()),
                "expected_accessory_px":expected_area,"accessory_px":int(owner.accessory.sum()),
                "accessory_iou_vs_forward_reference":float(
                    (owner.accessory & transform(base_owner.accessory,kind,params)).sum() /
                    max(1,(owner.accessory | transform(base_owner.accessory,kind,params)).sum())),
                "hair_px":int(owner.hair.sum()),
                "face_fully_background_px":int((cached["face"] & ~a).sum()),
                "pose":kind,"parameters":params,"rgb_diff_vs_expected":stats,
                "registration":registration,"candidate_to_processing_affine":cached["registration"].tolist() if reextract else None,
                "runtime_ms":stage,"presence_segmentation":latency,
                "biometric_similarity":result.get("similarity"),
                "unmixed_edge_px":int(edge.sum()),
            }
            entry = report["cases"][suite_name][case]
            if robust:
                valid_end = np.flatnonzero(valid.any(axis=1))[-1]
                n, labels, counts, _ = cv2.connectedComponentsWithStats(owner.hair.astype(np.uint8), connectivity=8)
                entry.update(corrected_bottom_checks=corrected, corrected_defects=corrected_defects,
                             corrected_pass=not corrected_defects, last_valid_row=int(valid_end),
                             last_valid_row_foreground_px=int(a[valid_end].sum()),
                             hair_components=n-1, largest_hair_component_px=int(max(counts[1:,4], default=0)),
                             legacy_accessory_px=int(cached["legacy_accessory"].sum()))
                save("legacy_accessory", cached["legacy_accessory"], directory=path)
                alpha = semantic["full_person_alpha"]
                halo_fg = (alpha > 30).astype(np.uint8)
                kernel = np.ones((5,5),np.uint8)
                ring = cv2.dilate(halo_fg,kernel).astype(bool) & ~cv2.erode(halo_fg,kernel).astype(bool)
                bright = ring & (img > 230).all(axis=2)
                save("white_transition_rgb_mask", bright, directory=path)
                entry.update(parsing_through_registration_ms=register_ms if reextract else None,
                             historical_validation_ms=validation_ms,
                             white_transition_pixels=int(bright.sum()),
                             white_transition_alpha_le30=int((bright & (alpha<=30)).sum()),
                             white_transition_invalid_px=int((bright & ~valid).sum()))
                if reextract:
                    objects = {}
                    masks = {}
                    rgb_match = np.abs(img.astype(np.int16)-transformed.astype(np.int16)).mean(axis=2) < 40
                    for obj in semantic.get("individual_bows", []):
                        obj_mask = obj["mask"].astype(bool)
                        sampled = obj_mask & valid
                        masks[obj["name"]] = obj_mask
                        objects[obj["name"]] = dict(area=int(obj["area"]), mask_px=int(obj_mask.sum()),
                            invalid_px=int((obj_mask & ~valid).sum()), accepted_overlap_px=int((obj_mask & owner.accessory).sum()),
                            reference_overlap_px=int((obj_mask & audit["forward_reference"]).sum()),
                            color_matched_px=int((obj_mask & rgb_match).sum()),
                            valid_color_matched_px=int((sampled & rgb_match).sum()),
                            median_alpha=float(np.median(semantic["full_person_alpha"][sampled])) if sampled.any() else None)
                    np.savez_compressed(path/"legacy_objects.npz", **masks)
                    entry["legacy_objects"] = objects
            if experiment:
                entry["experiment"] = experiment.evaluate(cached, prior, historical_proposal, final, owner,
                    proposal, audit, local, kind, params, path)
            print(suite_name,case,result["passed"],result["defects"],flush=True)
            # Persist each completed case even if a later test errors.
            (target/"metrics.json").write_text(json.dumps(report,indent=2,default=suite.json_default),encoding="utf-8")
    assert sum(len(x) for x in report["cases"].values())==10


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--robust", action="store_true")
    parser.add_argument("--rerun-padded", action="store_true",
                        help="refresh only the two padded end-to-end cases in a complete robust run")
    args = parser.parse_args()
    if args.rerun_padded and not args.robust:
        parser.error("--rerun-padded requires --robust")
    main(robust=args.robust, rerun_padded=args.rerun_padded)
