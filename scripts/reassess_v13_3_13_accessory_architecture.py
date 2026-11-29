"""Offline architecture diagnostics. Automatic masks are computed before oracle labels are opened."""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

import run_v13_3_13_multi_image_pilot as pilot
from benchmark_v13_3_13_accessory_presence import (
    evidence, region_features, judgment, corroborated_judgment, scope,
)
from benchmark_v13_3_13_final_presence import grouping, textile_continuity
from benchmark_v13_3_13_localized_accessory import proposals, points, dilate, load_model
from benchmark_v13_3_13_final_transform_stabilization import bbox
from validate_v13_3_13_final_transforms import recovery
from stabilize_v13_3_13_p2 import replay_owner
from pipelines.uniform_swap.ontology_registry import SCHP_CLOTHING_CLASSES

OUT = pilot.PILOT/"architecture_diagnostic"
ARMS = ("A1","A2","A3")


def source_to_crop(points_xy, crop):
    return np.asarray(points_xy,dtype=np.float32)-(crop[0],crop[1])


def crop_to_source(points_xy, crop):
    return np.asarray(points_xy,dtype=np.float32)+(crop[0],crop[1])


def scale_parameters(shape):
    scale=max(1,round(min(shape)/100))
    return {"scale":scale,"seed_area_min":max(12,scale**2),"group_dilation_px":2*scale,"hair_search_px":6*scale}


def bounded_crop(roi, valid):
    x,y,r,b=roi
    vx,vy,vr,vb=bbox(valid)
    return max(vx,x),max(vy,y),min(vr,r),min(vb,b)


def lift(mask, crop, shape):
    x,y,r,b=crop
    result=np.zeros(shape,bool)
    result[y:b,x:r]=mask
    return result


def trace(cache, prior):
    cv2.setRNGSeed(2026)
    plans=proposals(cache,prior)
    valid=cache["valid_domain"]
    first=[]
    for plan in plans:
        cues=evidence(cache,plan)
        footprint,features=region_features(cache,plan,cues)
        first.append((cues,footprint,features))
    records=[]
    for i,(plan,(cues,shape,original)) in enumerate(zip(plans,first)):
        roi=scope(plan)
        features=original.copy()
        if not valid[roi].all():
            cv2.setRNGSeed(2026)
            shape,features=region_features(cache,plan,cues,valid_domain=valid)
        continuity,pieces,_=grouping(cache,plan,features,valid=valid[roi])
        features["garment_pattern_repeated"] |= textile_continuity(cache,plan)
        if judgment(original)[0]!="accept":
            features["seed_continuity"]=continuity
            if pieces is not None and original["seed_continuity"]<.55<=continuity:
                shape=pieces
        status,reason=corroborated_judgment(features)
        safe=plan["core"]&shape&~dilate(cues["skin"],2)&valid[roi]
        spacing=max(2,min(shape.shape)//14)
        positive=points(safe,5,spacing)
        if not positive:
            # Diagnostic only: keep anatomy exclusion and try seed interiors
            # even when the pre-SAM footprint happens to miss them.
            positive=points(plan["core"]&~dilate(cues["skin"],2)&valid[roi],5,spacing)
        use_fallback=bool(positive and not safe.any())
        if status=="accept" and not safe.any():
            status,reason="abstain","no anatomically safe positive"
        x,y,r,b=plan["box"]
        bx,by,br,bb=plan["prompt_box"]
        footprint=lift(shape&valid[roi],plan["box"],valid.shape)
        seed=lift(plan["core"]&valid[roi],plan["box"],valid.shape)
        records.append((dict(region=i,discovered_crop=list(plan["box"]),
            crop=list(bounded_crop(plan["box"],valid)),box=[x+bx,y+by,x+br,y+bb],
            positives=crop_to_source(positive,plan["box"]).astype(int).tolist() if positive else [],
            prior_decision=status,prior_reason=reason,features=features,original_features=original,
            seed_px=int(seed.sum()),safe_footprint_seed_px=int(safe.sum()),fallback_used=use_fallback),footprint,seed))
    return records


def decode(cache, row, torch, predictor, *, multiple):
    crop=row["crop"]
    x,y,r,b=crop
    pos=source_to_crop(row["positives"],crop)
    x0,y0,x1,y1=row["box"]
    box=source_to_crop([(max(x,x0),max(y,y0)),(min(r-1,x1),min(b-1,y1))],crop).reshape(-1)
    assert ((pos[:,0]>=0)&(pos[:,0]<r-x)&(pos[:,1]>=0)&(pos[:,1]<b-y)).all()
    assert np.array_equal(crop_to_source(pos,crop),row["positives"])
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
        predictor.set_image(np.ascontiguousarray(cache["source"][y:b,x:r]))
        masks,scores,_=predictor.predict(point_coords=pos,point_labels=np.ones(len(pos),np.int32),
            box=box,multimask_output=multiple)
    torch.cuda.synchronize()
    return [lift(mask,crop,cache["valid_domain"].shape)&cache["valid_domain"] for mask in masks],scores


def post_validate(cache, candidate, seed, row):
    valid=cache["valid_domain"]
    mask=candidate&valid
    area=max(1,int(mask.sum()))
    hair=(cache["schp"]==2)&(cache["bisenet"]==17)
    face=cache["face"]|cache["head_neck"]
    cloth=np.isin(cache["schp"],tuple(SCHP_CLOTHING_CLASSES))&(cache["bisenet"]==16)
    radius=scale_parameters(valid.shape)["scale"]
    inner=~dilate(~mask,max(1,radius//3))&mask
    perimeter=mask&~inner
    ring=dilate(mask,max(1,radius//3))&~mask&valid
    x,y,r,b=row["crop"]
    sub=np.s_[y:b,x:r]
    lab=cv2.cvtColor(cache["source"][sub],cv2.COLOR_RGB2LAB).astype(np.float32)
    loc=mask[sub]
    gradients=[]
    interiors=[]
    for a,b,m,n in ((lab[1:],lab[:-1],loc[1:],loc[:-1]),(lab[:,1:],lab[:,:-1],loc[:,1:],loc[:,:-1])):
        delta=np.linalg.norm(a-b,axis=2)
        gradients.extend(delta[m^n])
        interiors.extend(delta[m&n])
    typical=float(np.percentile(interiors,75)) if interiors else 0
    features=dict(
        face_overlap=float((mask&face).sum()/area),
        garment_overlap=float((mask&cloth).sum()/area),
        garment_ring=float((ring&cloth).sum()/max(1,ring.sum())),
        attachment=float((perimeter&dilate(hair,max(1,radius//3))).sum()/max(1,perimeter.sum())),
        boundary_strength=float(np.mean(np.asarray(gradients)>max(4,1.5*typical))) if gradients else 0.,
        seed_coverage=float((mask&seed).sum()/max(1,seed.sum())))
    if not mask.any() or features["face_overlap"]>=.2:
        return "reject", "empty candidate or protected anatomy overlap",features
    if features["garment_overlap"]>=.65 and features["garment_ring"]>=.5 and features["boundary_strength"]<.45:
        return "reject", "garment continuation on segmented object",features
    if features["attachment"]<.03 or features["seed_coverage"]<.55:
        return "abstain", "weak object attachment or source seed support",features
    if features["boundary_strength"]<.32 or row["features"]["garment_pattern_repeated"]:
        return "abstain", "weak independent object edge or repeated textile",features
    return "accept","separate attached object",features


def oracle_rows(labels, valid):
    result=[]
    radius=scale_parameters(valid.shape)["scale"]
    for name,target in labels.items():
        if not name.startswith(("bow-","tie-")):
            continue
        reviewed=target&labels["scored"]&valid
        if not reviewed.any():
            continue
        x,y,r,b=bbox(reviewed)
        margin=max(radius,round(.28*max(r-x,b-y)))
        crop=bounded_crop((x-margin,y-margin,r+margin,b+margin),valid)
        spacing=max(radius,min(r-x,b-y)//4)
        if "part_tails" in labels and name=="bow-01":
            pos=points(reviewed&~labels["part_tails"],3,spacing)
            pos+=points(reviewed&labels["part_tails"],2,spacing)
        else:
            pos=points(reviewed,5,spacing)
        result.append((dict(region=len(result),object=name,crop=list(crop),box=[x,y,r-1,b-1],positives=pos),reviewed))
    return result


def execute(cache, records, prior, torch, predictor, arm, labels=None):
    valid=cache["valid_domain"]
    raw=np.zeros_like(valid)
    packed={}
    notes=[]
    calls=0
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    for original,footprint,seed in records:
        row=original.copy()
        idx=row["region"]
        packed[f"region_{idx}_footprint"]=footprint
        row.update(decision="abstain",reason="no anatomy-safe positive point")
        if row["positives"]:
            masks,quality=decode(cache,row,torch,predictor,multiple=arm!="A1")
            calls+=1
            diagnostics=[]
            if arm=="A3":
                passing=[]
                for j,mask in enumerate(masks):
                    status,reason,features=post_validate(cache,mask,seed,row)
                    diagnostics.append(dict(mask=j,model_confidence=float(quality[j]),decision=status,reason=reason,features=features))
                    if status=="accept":
                        passing.append(j)
            else:
                passing=list(range(len(masks)))
            row["candidates"]=diagnostics
            if arm=="A2":
                row["oracle_best_raw_iou"]=max(pilot.metrics(mask,footprint,labels["scored"]&valid)["iou"] or 0 for mask in masks)
            if passing:
                j=max(passing,key=lambda index:quality[index])
                selected=masks[j]
                raw|=selected
                packed[f"region_{idx}_raw"]=selected
                row.update(decision="accept",reason="SAM candidate selected",selected=j)
            elif diagnostics:
                summary=max(diagnostics,key=lambda note:note["model_confidence"])
                row.update(decision=summary["decision"],reason=summary["reason"])
        notes.append(row)
    owned=replay_owner(cache,prior,raw).accessory&valid
    gpu=pilot.cuda_report(torch)
    return dict(raw=raw,owned=owned,**packed),dict(runtime_ms=(time.perf_counter()-start)*1000,
                                                  gpu=gpu,sam_calls=calls,regions=notes)


def verify_cache(ident,row,pose,path):
    meta=pilot.load(path/"cache_metadata.json")
    if meta["cache_sha256"]!=pilot.sha(path/"source_cache.npz") or meta["source_sha256"]!=row["file_sha256"]:
        raise ValueError(f"Pinned cache mismatch: {ident}/{pose}")
    with np.load(path/"source_cache.npz") as zipped:
        cache=dict(zipped)
    with Image.open(row["source"]) as im:
        original=np.asarray(im.convert("RGB"))
    if not np.array_equal(cache["source"],pilot.geometry(original,pose,rgb=True)):
        raise ValueError(f"Source coordinate mismatch: {ident}/{pose}")
    if not np.array_equal(cache["valid_domain"],pilot.geometry(np.ones(original.shape[:2],bool),pose)):
        raise ValueError(f"Valid plane mismatch: {ident}/{pose}")
    return cache


def reference(ident,pose):
    review=pilot.load(pilot.REVIEW/"review_manifest.json")["sources"][ident]
    file=pilot.REVIEW/review["file"]
    if pilot.sha(file)!=review["sha256"]:
        raise ValueError("Reviewed label bytes changed")
    with np.load(file) as all_masks:
        return {key:pilot.geometry(all_masks[key],pose) for key in all_masks.files}


def run(stage):
    pilot.approve_record()
    rows=pilot.sources()
    start=time.perf_counter()
    torch,predictor,model=load_model("cuda")
    OUT.mkdir(exist_ok=True)
    pilot.write(OUT/f"{stage}_model.json",dict(model=model,load_ms=(time.perf_counter()-start)*1000))
    for ident,row,pose,path in pilot.cases(rows):
        cache=verify_cache(ident,row,pose,path)
        prior=recovery(cache)
        start_trace=time.perf_counter()
        labels=None
        if stage=="oracle":
            labels=reference(ident,pose)
            records=[(row,mask,mask) for row,mask in oracle_rows(labels,cache["valid_domain"])]
            arms=("A2",)
        else:
            records=trace(cache,prior.accessory)
            arms=("A1","A3")
            frozen=pilot.load(path/"corroborated-bc.json")["regions"]
            assert [(r["prior_decision"],r["prior_reason"]) for r,_,_ in records]==[(r["decision"],r["reason"]) for r in frozen], (ident,pose)
        trace_ms=(time.perf_counter()-start_trace)*1000
        target=OUT/ident/pose
        target.mkdir(parents=True,exist_ok=True)
        for arm in arms:
            masks,info=execute(cache,records,prior,torch,predictor,arm,labels)
            info.update(trace_ms=trace_ms,scale=scale_parameters(cache["valid_domain"].shape),
                        native_shape=list(cache["valid_domain"].shape))
            np.savez_compressed(target/f"{arm}.npz",**masks)
            pilot.write(target/f"{arm}.json",info)
        print(stage,ident,pose,flush=True)


def overlays(path,source,labels,masks,info,arm):
    view=source.copy()
    target=np.logical_or.reduce([v for k,v in labels.items() if k.startswith(("bow-","tie-"))]) if any(k.startswith(("bow-","tie-")) for k in labels) else np.zeros(source.shape[:2],bool)
    target &= labels["scored"]
    for select,color in ((masks["owned"]&target,(45,215,149)),(target&~masks["owned"],(247,116,72)),
                         (masks["owned"]&~target&labels["scored"],(76,155,252))):
        view[select]=np.rint(view[select]*.4+np.asarray(color)*.6).astype(np.uint8)
    image=Image.fromarray(view)
    image.save(path/f"{arm}_segmentation.png")
    proposals_view=Image.fromarray(source)
    draw=ImageDraw.Draw(proposals_view)
    for row in info["regions"]:
        if "crop" not in row:
            continue
        x,y,r,b=row["crop"]
        draw.rectangle((x,y,r-1,b-1),outline=(214,171,42),width=2)
        for x,y in row["positives"]:
            draw.ellipse((x-4,y-4,x+4,y+4),fill=(0,217,255),outline=(12,19,24))
    proposals_view.save(path/f"{arm}_proposals_prompts.png")


def evidence_change(baseline, cache, pose, labels):
    valid=cache["valid_domain"]
    result={}
    layers=("hair","face","head_neck","legacy_accessory","accessory")
    target=np.logical_or.reduce([v for k,v in labels.items() if k.startswith(("bow-","tie-"))]) if any(
        k.startswith(("bow-","tie-")) for k in labels) else np.zeros_like(valid)
    for layer in layers:
        expected=pilot.geometry(baseline[layer],pose)&valid
        observed=cache[layer]&valid
        result[layer]={"iou":pilot.metrics(observed,expected,valid)["iou"],
            "expected_px":int(expected.sum()),"observed_px":int(observed.sum()),
            "seed_recall":pilot.metrics(observed,target,labels["scored"]&valid)["recall"]}
        if layer=="face" and expected.any() and observed.any():
            cy,cx=np.nonzero(expected)
            oy,ox=np.nonzero(observed)
            result[layer]["centroid_delta_xy"]=[float(ox.mean()-cx.mean()),float(oy.mean()-cy.mean())]
    return result


def score():
    pilot.approve_record()
    rows=pilot.sources()
    frozen=pilot.load(pilot.OUT/"authoritative_metrics.json")
    report={"frozen_pilot_sha256":pilot.sha(pilot.OUT/"authoritative_metrics.json"),
            "matching_pattern":"UNVERIFIED","rendered":"UNSUPPORTED","cases":{}}
    for ident,row,pose,cache_path in pilot.cases(rows):
        cache=verify_cache(ident,row,pose,cache_path)
        labels=reference(ident,pose)
        path=OUT/ident/pose
        baseline_cache = cache if pose=="baseline" else verify_cache(ident,row,"baseline",cache_path.parent/"baseline")
        entry={"A0":frozen["cases"][ident][pose],"evidence_change":evidence_change(baseline_cache,cache,pose,labels)}
        for arm in ARMS:
            info=pilot.load(path/f"{arm}.json")
            with np.load(path/f"{arm}.npz") as zipped:
                masks=dict(zipped)
            scored=pilot.score_arm(masks,info,labels,cache["valid_domain"])
            entry[arm]=scored
            scored["trace_ms"]=info["trace_ms"]
            scored["scale"]=info["scale"]
            allowed=labels["scored"]&cache["valid_domain"]
            for name,obj in scored["objects"].items():
                obj["union_raw_recall"]=pilot.metrics(masks["raw"],labels[name],allowed)["recall"]
                obj["union_owned_recall"]=pilot.metrics(masks["owned"],labels[name],allowed)["recall"]
            for region in scored["regions"]:
                region_mask=masks[f"region_{region['region']}_footprint"]
                region["object_footprint_recall"]={key:pilot.metrics(region_mask,obj,allowed)["recall"]
                    for key,obj in labels.items() if key.startswith(("bow-","tie-"))}
            if arm=="A1":
                original=pilot.load(cache_path/"corroborated-bc.json")
                a0={"regions":[dict(crop=traced["discovered_crop"],
                    positives=saved["positives"])
                    for traced,saved in zip(info["regions"],original["regions"])]}
                with np.load(cache_path/"corroborated-bc.npz") as archive:
                    overlays(path,cache["source"],labels,dict(archive),a0,"A0")
            overlays(path,cache["source"],labels,masks,info,arm)
        report["cases"].setdefault(ident,{})[pose]=entry
    pilot.write(OUT/"metrics.json",report)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("automatic","oracle","score"))
    args=parser.parse_args()
    score() if args.stage=="score" else run(args.stage)
