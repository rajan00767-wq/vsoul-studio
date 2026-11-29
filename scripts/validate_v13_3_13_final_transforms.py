"""Run the ten historical transform cases on the final offline H path."""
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
from benchmark_v13_3_13_accessory_presence import evidence, judgment, region_features, scope
from benchmark_v13_3_13_localized_accessory import load_model, proposals, points, dilate
from finalize_v13_3_13_pa04 import OUT, finalize
from stabilize_v13_3_13_p2 import PRESENCE, prior_inputs
from diagnose_v13_3_13_quality_ceiling import read, save
from pipelines.uniform_swap.experimental_hair_ownership import resolve_hair_ownership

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


def p2_infer(cache, prior, torch, predictor):
    t=time.perf_counter()
    cv2.setRNGSeed(2026)
    plans=proposals(cache,prior)
    localization=(time.perf_counter()-t)*1000
    presence=0.
    t=time.perf_counter()
    decided=[]
    for plan in plans:
        cues=evidence(cache,plan)
        footprint, diagnostics=region_features(cache,plan,cues)
        status, reason=judgment(diagnostics)
        pos=points(plan["core"]&footprint&~dilate(cues["skin"],2),5,max(2,min(footprint.shape)//14))
        if status=="accept" and not pos:
            status,reason="abstain","no anatomically safe positive"
        decided.append((plan,status,reason,pos))
    presence=(time.perf_counter()-t)*1000
    output=np.zeros_like(prior)
    t=time.perf_counter()
    regions=[]
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
        for plan,status,reason,pos in decided:
            region=scope(plan)
            regions.append({"crop":plan["box"],"decision":status,"reason":reason,"positives":pos})
            if status!="accept": continue
            predictor.set_image(np.ascontiguousarray(cache["source"][region]))
            masks,_,_=predictor.predict(point_coords=np.asarray(pos,np.float32),
               point_labels=np.ones(len(pos),np.int32),box=np.asarray(plan["prompt_box"],np.float32),
               multimask_output=False)
            output[region]|=masks[0].astype(bool)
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
    return inputs,layer,{k:result.get(k) for k in ("registration_scale","registration_dx","registration_dy")}


def recovery(cache):
    keys=("hair","accessory","legacy_accessory","schp","bisenet","matte","head_neck","face","garment_alpha")
    return resolve_hair_ownership(cache["source"],**{k:cache[k] for k in keys},
                                  mode="D",recover_accessory=True)


def main():
    target=OUT/"transformations"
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
    for suite_name,reextract in (("suite_a_geometry",False),("suite_b_end_to_end",True)):
        report["cases"][suite_name]={}
        for case,kind,params in CASES:
            path=target/suite_name/case
            path.mkdir(parents=True,exist_ok=True)
            transformed,valid=suite.apply_transform(source,kind,params,suite.BG_COLOR)
            expected,_=suite.apply_transform(baseline[0],kind,params,suite.BG_COLOR)
            if reextract:
                cached,semantic,registration=registered_cache(transformed,transform(raw,kind,params,rgb=True),
                                                              valid,f"final_{case}",path)
                prior=recovery(cached)
                proposal,latency=p2_infer(cached,prior.accessory,torch,predictor)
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
            final,owner,_,edge,_,_,stage=finalize(cached,prior,proposal)
            img=final[0]
            # Valid sampling never changes the validator or gate thresholds.
            # All transported/re-extracted source layers are empty on fill.
            assert np.all(img[~valid]==211)
            assert all(not alpha[~valid].any() for alpha in final[1:])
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
            result=validator.validate_candidate(candidate_image=img,source_image=transformed,
                         identity_layer=semantic,job_id=f"final_gate_{suite_name}_{case}",
                         background_rgb=suite.BG_COLOR,uniform_path=suite.UNIFORM_REF_PATH)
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
            print(suite_name,case,result["passed"],result["defects"],flush=True)
            # Persist each completed case even if a later test errors.
            (target/"metrics.json").write_text(json.dumps(report,indent=2,default=suite.json_default),encoding="utf-8")
    assert sum(len(x) for x in report["cases"].values())==10


if __name__=="__main__":
    main()
