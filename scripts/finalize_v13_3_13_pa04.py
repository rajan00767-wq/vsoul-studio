"""PA_04 final offline anatomy replay and physical edge attribution."""
from functools import partial
import json
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from stabilize_v13_3_13_p2 import (
    OUT as STABILIZED, PRESENCE, FROZEN, prior_inputs, replay_owner, protect_anatomy,
    refine_leakage, render, weights,
)
from diagnose_v13_3_13_quality_ceiling import NATIVE, digest, read, save, tint
from evaluate_v13_3_13_hair_correction import evaluate, measure_identity
from evaluate_v13_3_13_hair_correction import blend
from pipelines.uniform_swap.edge_decontamination import estimate_source_background_color
from pipelines.uniform_swap.experimental_hair_ownership import _appearance, apply_ownership_alpha

OUT = FROZEN.parent / "final_quality"
write = partial(save, directory=OUT)


def unmix_supported_hair(cache, ownership):
    """Invert the observed backdrop mixture only on supported translucent hair."""
    plate = cache["source_rgb"]
    alpha = cache["matte"].astype(np.float32)/255
    bg, confidence = estimate_source_background_color(cache["source"], cache["matte"])
    safe = np.zeros_like(ownership.hair)
    if bg is None or confidence < .9:
        return plate, safe, bg, confidence
    # The outer matte edge must be nearby, with observed semantic hair and no
    # scarf/bow, face, ear or garment alpha at the same pixel.
    matte_edge = cv2.dilate((alpha < .1).astype(np.uint8), np.ones((9,9),np.uint8)) > 0
    semantic_hair = (cache["schp"] == 2) | (cache["bisenet"] == 17)
    support = (matte_edge & ownership.hair & semantic_hair & ~ownership.accessory
               & ~cache["head_neck"] & ~cache["face"] & (cache["garment_alpha"] == 0)
               & (alpha >= .35) & (alpha <= .9))
    y, x = np.where(support)
    if not len(y):
        return plate, safe, bg, confidence
    backdrop = np.asarray(bg,np.float32)
    opacity = alpha[y,x,None]
    raw = cache["source"][y,x].astype(np.float32)
    original = (raw-(1-opacity)*backdrop)/opacity
    plausible = ((original >= 0) & (original <= 255)).all(axis=1)
    bounded = np.rint(original.clip(0,255)).astype(np.uint8)
    # Require plausibility under the source-adaptive interior hair distribution.
    lab = cv2.cvtColor(cache["source"], cv2.COLOR_RGB2LAB).astype(np.float32)
    core = ownership.hair & (alpha >= .98) & (cache["schp"]==2) & (cache["bisenet"]==17)
    if not core.any():
        return plate, safe, bg, confidence
    sample = lab[core][::4]
    low, center, high = np.percentile(sample,[10,50,90],axis=0)
    spread = np.maximum((high-low)/2,[12,4,4])
    new_lab = cv2.cvtColor(bounded.reshape(-1,1,3),cv2.COLOR_RGB2LAB)[:,0]
    like = np.linalg.norm((new_lab-center)/spread,axis=1) <= 3.2
    unchanged_plate = (plate[y,x]==cache["source"][y,x]).all(axis=1)
    chosen = plausible & like & unchanged_plate
    safe[y[chosen],x[chosen]]=True
    result = plate.copy()
    result[y[chosen],x[chosen]]=bounded[chosen]
    return result, safe, bg, confidence


def finalize(cache, baseline, raw_mask):
    stage = {}
    t=time.perf_counter()
    initial=replay_owner(cache,baseline,raw_mask)
    anatomy,_=protect_anatomy(cache,baseline,initial)
    stage["anatomy_ms"]=(time.perf_counter()-t)*1000
    t=time.perf_counter()
    owner,_,_=refine_leakage(cache,anatomy,baseline)
    stage["ownership_ms"]=(time.perf_counter()-t)*1000
    t=time.perf_counter()
    plate,edge,bg,confidence=unmix_supported_hair(cache,owner)
    stage["matte_RGB_ms"]=(time.perf_counter()-t)*1000
    fixed={**cache,"source_rgb":plate}
    t=time.perf_counter()
    skin,joint=apply_ownership_alpha(
        owner,fixed["matte"],fixed["head_neck"],fixed["hair"]|fixed["accessory"],
        fixed["joint_alpha"],fixed["skin_alpha"],mode="D",block_garment_skin=True)
    if "valid_domain" in fixed:
        valid=fixed["valid_domain"]
        skin[~valid]=0
        joint[~valid]=0
    pre=(skin,joint)
    stage["alpha_preparation_ms"]=(time.perf_counter()-t)*1000
    t=time.perf_counter()
    result=blend(fixed,*pre)
    stage["cached_blend_ms"]=(time.perf_counter()-t)*1000
    return result, owner, pre, edge, bg, confidence, stage


def inspect(cache, owner, before, after, edge, truth):
    valid=~(truth["ambiguous"]|truth["overlap_contested"])
    w=weights(before)
    wb=weights(after)
    texture=cv2.magnitude(
        cv2.Sobel(cv2.cvtColor(cache["source"],cv2.COLOR_RGB2GRAY),cv2.CV_32F,1,0),
        cv2.Sobel(cv2.cvtColor(cache["source"],cv2.COLOR_RGB2GRAY),cv2.CV_32F,0,1))
    lab=cv2.cvtColor(cache["source"],cv2.COLOR_RGB2LAB).astype(np.float32)
    skin_like=_appearance(lab,cache["head_neck"])
    hair_like=_appearance(lab,owner.hair&(cache["schp"]==2)&(cache["bisenet"]==17))
    wedge=np.zeros_like(valid)
    wedge[760:900,470:600]=True
    wedge &= valid & truth["exposed_skin"] & ~cache["face"] & (cache["garment_alpha"]>=128)
    wedge &= w[...,:2].sum(2)>=.5
    dual=wedge&(cache["schp"]==2)&(cache["bisenet"]==17)
    skin=wedge&(skin_like<2.4)&(skin_like+.7<hair_like)
    d=cv2.distanceTransform((~cache["head_neck"]).astype(np.uint8),cv2.DIST_L2,5)
    # The skin-like fragments have no anatomically supported path. Do not
    # convert their colour similarity into an ownership rejection.
    old=np.load(STABILIZED/"rgb_alpha_attribution.npz")
    unsupported=old["hairline_regression"]&(w[...,3]>.5)
    old.close()
    collar=cv2.morphologyEx((cache["garment_alpha"]>=128).astype(np.uint8),
                            cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))>0
    collar &= cache["head_neck"] & ~cache["face"]
    traces={"wedge_retained":wedge,"wedge_dual_hair":dual,"wedge_skin_appearance_only":skin,
            "unsupported_edge":unsupported,"collar_handoff":collar,"physical_hair_RGB_unmix":edge}
    result={}
    for name,mask in traces.items():
        write(name+"_mask",mask)
        write(name+"_overlay",tint(after[0],mask))
        _,_,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),connectivity=8)
        result[name]={"px":int(mask.sum()),"component_areas":stats[1:,4].tolist(),
                      "median_source_rgb":np.median(cache["source"][mask],axis=0).tolist() if mask.any() else None,
                      "mean_weights_JSGB_before":w[mask].mean(axis=0).tolist() if mask.any() else None,
                      "mean_weights_JSGB_after":wb[mask].mean(axis=0).tolist() if mask.any() else None,
                      "median_texture_gradient":float(np.median(texture[mask])) if mask.any() else None,
                      "skin_distance_from_semantic_head_neck_px":np.unique(d[mask]).tolist() if name=="wedge_skin_appearance_only" else None}
    result["unsupported_edge"].update(
        source_background_parser_agreement_px=int((unsupported&(cache["schp"]==0)&(cache["bisenet"]==0)).sum()),
        ear_semantic_px=int((unsupported&np.isin(cache["bisenet"],[7,8,9])).sum()),
        outside_evaluated_domain_px=int((unsupported&~(
            valid&(truth["scalp_hair"]|truth["exposed_skin"]|truth["upper_braid"]|
                   truth["lower_braid"]|truth["original_dress"]|truth["bow_complete"]))).sum()),
        canvas_exact_after=int((unsupported&(after[0]==211).all(2)).sum()))
    np.savez_compressed(OUT/"pixel_rgb_alpha.npz",source=cache["source"],source_edge_treated=cache["source_rgb"],
        registered_garment=cache["garment_rgb"],matte=cache["matte"],face=cache["face"],
        head_neck=cache["head_neck"],hair=owner.hair,accessory=owner.accessory,
        before_rgb=before[0],after_rgb=after[0],before_GSJ=np.dstack(before[1:]),
        after_GSJ=np.dstack(after[1:]),before_JSGB=w,after_JSGB=wb,**traces)
    return result


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    cases, baseline=prior_inputs()
    cache=cases["PA_04"][0]
    raw_path=PRESENCE/"PA_04/P2_mask.png"
    raw=read(raw_path)>0
    with np.load(FROZEN/"aligned_annotations.npz") as labels: truth=dict(labels)
    owner,_=protect_anatomy(cache,baseline,replay_owner(cache,baseline,raw))
    owner,_,_=refine_leakage(cache,owner,baseline)
    before,_=render(cache,owner,block_garment_skin=True)
    assert np.array_equal(before[0],read(STABILIZED/"P2_stabilized_composite.png"))
    timings=[]
    for _ in range(5):
        after,owner,pre,edge,bg,confidence,stage=finalize(cache,baseline,raw)
        timings.append(stage)
    assert all(np.array_equal(x,y) for x,y in zip(before[1:],after[1:]))
    assert np.array_equal(before[0][cache["face"]],after[0][cache["face"]])
    roi={"hairline":(150,0,657,565),"neck":(210,560,665,925),"collar":(210,610,669,925),
         "braid":(490,470,735,1024),"bow":(500,700,750,990),"wedge":(470,760,600,900),
         "full":(0,0,800,1024)}
    alignment=json.loads((FROZEN/"alignment.json").read_text(encoding="utf-8"))
    sx,sy=alignment["scale_xy"]
    ox,oy=alignment["crop_xyxy"][:2]
    native=read(NATIVE)
    for name,(x,y,ex,ey) in roi.items():
        width,height=ex-x,ey-y
        panel=Image.new("RGB",(width*3,height+22),(18,23,28))
        draw=ImageDraw.Draw(panel)
        for i,(label,rgb) in enumerate((("Source",cache["source"]),("P2 stabilized",before[0]),("Final offline",after[0]))):
            crop=rgb[y:ey,x:ex]
            write(f"{i}_{name}_crop",crop)
            panel.paste(Image.fromarray(crop),(i*width,22))
            draw.text((i*width+4,4),label,fill="white")
        panel.save(OUT/f"comparison_{name}.png")
        if name!="full":
            nx0,ny0=ox+int(x/sx),oy+int(y/sy)
            nx1,ny1=ox+int(np.ceil(ex/sx)),oy+int(np.ceil(ey/sy))
            write(f"native_source_{name}",native[ny0:ny1,nx0:nx1])
    corrected_plate,_,_,_=unmix_supported_hair(cache,owner)
    write("final_source_plate_RGB",corrected_plate)
    metrics={"frozen_reference_sha256":digest(STABILIZED/"P2_stabilized_composite.png"),
             "frozen_P2_mask_sha256":digest(raw_path),"source_backdrop":bg,"source_backdrop_confidence":confidence,
             "coordinate_camera_frame":"800x1024, frozen registered candidate",
             "warm_SAM_ms_historical_only":451.9,"timings_ms":timings,
             "traces":inspect(cache,owner,before,after,edge,truth),
             "photo":{"Final":evaluate("Final",cache,truth,owner.hair,owner.accessory,after,output_dir=OUT)}}
    original_plate=cache["source"]
    bow=truth["bow_complete"]&~(truth["ambiguous"]|truth["overlap_contested"])
    metrics["bow_RGB_changed_px"]=int((bow&(before[0]!=after[0]).any(2)).sum())
    metrics["photo"]["Final"]["evaluated_bow_source_RGB_match_px"]=int(
        (bow&(after[3]>=128)&(np.abs(after[0].astype(np.int16)-original_plate).max(2)<=8)).sum())
    measure_identity(cache,metrics["photo"],arms=("Final",),output_dir=OUT)
    (OUT/"metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    print(OUT/"metrics.json")


if __name__=="__main__":
    main()
