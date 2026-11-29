"""Offline source-only instance discovery and bounded narrow-branch recovery."""
import argparse
import time

import cv2
import numpy as np

import run_v13_3_13_multi_image_pilot as pilot
import reassess_v13_3_13_accessory_architecture as diag
from benchmark_v13_3_13_localized_accessory import dilate, fixture_cases, fixture_inputs, load_model, points
from pipelines.uniform_swap.experimental_hair_ownership import _repeats_on_garment
from pipelines.uniform_swap.ontology_registry import SCHP_CLOTHING_CLASSES
from stabilize_v13_3_13_p2 import replay_owner
from validate_v13_3_13_final_transforms import recovery

OUT=pilot.PILOT/"instance_discovery"
ARMS=("B1","B2","B3","B4")
NEIGHBOR=np.ones((3,3),np.uint8)


def source_cues(cache):
    schp,bis=cache["schp"],cache["bisenet"]
    return dict(hair=(schp==2)&(bis==17),
        face=cache["face"]|cache["head_neck"]|((schp==13)&(bis==1)),
        cloth=np.isin(schp,tuple(SCHP_CLOTHING_CLASSES))&(bis==16),
        valid=cache["valid_domain"]&(cache["matte"]>20),
        lab=cv2.cvtColor(cache["source"],cv2.COLOR_RGB2LAB).astype(np.float32))


def core_components(support):
    """Reserve thin branches for their nearest interior component, within observed support."""
    count, labels, stats, _=cv2.connectedComponentsWithStats(support.astype(np.uint8),connectivity=8)
    size_floor=max(8,round((min(support.shape)/160)**2))
    for label in range(1,count):
        x,y,w,h,area=stats[label]
        if area<size_floor:
            continue
        roi=np.s_[y:y+h,x:x+w]
        local=labels[roi]==label
        distance=cv2.distanceTransform(np.pad(local.astype(np.uint8),1),cv2.DIST_L2,5)[1:-1,1:-1]
        radius=max(1.5,min(5.,.12*np.sqrt(area)))
        seed=(distance>=radius).astype(np.uint8)
        n,ids,components,_=cv2.connectedComponentsWithStats(seed,connectivity=8)
        centers=[i for i in range(1,n) if components[i,4]>=size_floor]
        if len(centers)<2:
            yield (x,y,x+w,y+h),local
            continue
        assigned=np.where(np.isin(ids,centers),ids,0).astype(np.float32)
        # Geodesic fronts are confined to the observed component. Thin material
        # stays eligible, and equal-arrival seams are left unassigned.
        for _ in range(max(h,w)):
            free=local&(assigned==0)
            high=cv2.dilate(assigned,NEIGHBOR)
            low=cv2.erode(np.where(assigned>0,assigned,n+1).astype(np.float32),NEIGHBOR)
            new=free&(high>0)&(high==low)
            if not new.any():
                break
            assigned[new]=high[new]
        for center in centers:
            yield (x,y,x+w,y+h),assigned==center


def discovery(cache,prior,cues):
    legacy,hypothesis=cache["legacy_accessory"],cache["accessory"]
    agree=(legacy&hypothesis)|(legacy&prior)|(hypothesis&prior)
    support=agree&cues["valid"]&~cues["hair"]&~cues["face"]
    # Parser garment agreement is a barrier unless independently corroborated
    # by all three source accessory claims at the same pixel.
    support &= ~cues["cloth"] | (legacy&hypothesis&prior)
    records=[]
    for roi,island in core_components(support):
        full=diag.lift(island,roi,support.shape)
        x,y,r,b=diag.bbox(full)
        width,height=r-x,b-y
        scale=max(1,round(.08*np.sqrt(full.sum())))
        margin=max(2*scale,round(.28*max(width,height)))
        crop=diag.bounded_crop((x-margin,y-margin,r+margin,b+margin),cache["valid_domain"])
        first=diag.crop_to_source(points(island,5,max(2,min(width,height)//4)),roi).astype(int).tolist()
        # Choose the widest supported interior of this instance, then follow its
        # own long axis for additional points. A slender branch is never used as
        # the sole positive when a reliable interior exists.
        ys,xs=np.nonzero(full)
        xy=np.stack((xs,ys),axis=1)
        centered=xy-xy.mean(axis=0)
        _,vectors=np.linalg.eigh(centered.T@centered)
        along=centered@vectors[:,-1]
        interior=cv2.distanceTransform(np.pad(island.astype(np.uint8),1),cv2.DIST_L2,5)[1:-1,1:-1]
        bands=[]
        for start,end in zip(np.quantile(along,[0,.33,.66]),np.quantile(along,[.33,.66,1])):
            owned=(along>=start)&(along<=end)
            if owned.any():
                choices=xy[owned]
                offset=choices-np.asarray(roi[:2])
                one=choices[np.argmax(interior[offset[:,1],offset[:,0]])].tolist()
                if one not in bands:
                    bands.append(one)
        records.append((dict(region=len(records),crop=list(crop),box=[x,y,r-1,b-1],
                            positives=first,local_positives=bands or first,scale=scale),full))
    return records


def mask_validation(cache, cues, raw, seed, row):
    if not cues["face"].any():
        return "abstain","no independent facial anatomy",{}
    area=max(1,int(raw.sum()))
    rim=raw&~(cv2.erode(raw.astype(np.uint8),NEIGHBOR)>0)
    contact=int((rim&dilate(cues["hair"],1)).sum())
    core_contact=int((rim&dilate(cues["hair"],1)&dilate(seed,row["scale"])).sum())
    garment=float((raw&cues["cloth"]).sum()/area)
    anatomy=float((raw&cues["face"]).sum()/area)
    shared=float((raw&seed).sum()/max(1,seed.sum()))
    x,y,r,b=row["crop"]
    local=np.s_[y:b,x:r]
    outside=cues["cloth"]&~raw
    repeated=garment>.5 and _repeats_on_garment(cache["source"],raw[local],(y,x),outside)
    stats=dict(contact_px=contact,seed_supported_contact_px=core_contact,garment=garment,
               anatomy=anatomy,seed_coverage=shared,repeated_textile=bool(repeated))
    if not raw.any() or anatomy>=.2 or repeated:
        return "reject","empty mask, facial overlap or repeated textile",stats
    if contact<max(2,row["scale"]) or core_contact<max(2,row["scale"]):
        return "abstain","no contiguous hair contact supported by the object seed",stats
    if shared<.55 or garment>=.65:
        return "abstain","weak instance support or garment-dominant object",stats
    return "accept","seed-supported hair contact",stats


def branch_recovery(raw,cues,scale):
    """Bounded geodesic reconstruction from SAM through paired-edge corridors."""
    if not raw.any():
        return raw.copy()
    yy,xx=np.nonzero(raw)
    pad=max(3,min(48,5*scale))
    y,x=max(0,yy.min()-pad),max(0,xx.min()-pad)
    b,r=min(raw.shape[0],yy.max()+1+pad),min(raw.shape[1],xx.max()+1+pad)
    roi=np.s_[y:b,x:r]
    current=raw[roi]
    lab=cues["lab"][roi]
    center=np.median(lab[current],axis=0)
    spread=np.median(np.linalg.norm(lab[current]-center,axis=1))
    compatible=np.linalg.norm(lab-center,axis=2)<=max(8.,min(30.,2.5*spread))
    paired=np.zeros_like(current)
    for distance in range(1,max(2,min(5,scale+1))):
        for dx,dy in ((1,0),(0,1),(1,1),(1,-1)):
            oy,ox=dy*distance,dx*distance
            one=np.roll(lab,(oy,ox),axis=(0,1))
            two=np.roll(lab,(-oy,-ox),axis=(0,1))
            edge=(np.linalg.norm(lab-one,axis=2)>10)&(np.linalg.norm(lab-two,axis=2)>10)
            edge[:distance]=False
            edge[-distance:]=False
            edge[:,:distance]=False
            edge[:,-distance:]=False
            paired|=edge
    traversable=paired&compatible&cues["valid"][roi]&~(cues["hair"][roi]|cues["cloth"][roi]|cues["face"][roi])
    grown=current.copy()
    for _ in range(pad):
        next_mask=grown|(dilate(grown,1)&traversable)
        if np.array_equal(next_mask,grown):
            break
        grown=next_mask
    result=raw.copy()
    result[roi]=grown
    return result


def run_case(cache,prior,torch,predictor):
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    cues=source_cues(cache)
    records=discovery(cache,prior.accessory,cues)
    proposal_ms=(time.perf_counter()-start)*1000
    masks={arm:{} for arm in ARMS}
    info={arm:dict(regions=[],sam_calls=0,runtime_ms=proposal_ms) for arm in ARMS}
    for row,seed in records:
        i=row["region"]
        def record(arm,row,mask,elapsed,calls,decision="accept",reason="",validation=None):
            masks[arm][f"region_{i}_footprint"]=seed
            if decision=="accept":
                masks[arm][f"region_{i}_raw"]=mask
            entry={**row,"decision":decision,"reason":reason,"validation":validation}
            info[arm]["regions"].append(entry)
            info[arm]["runtime_ms"]+=elapsed
            info[arm]["sam_calls"]+=calls
        prepared={}
        for arm in ("B1","B2"):
            selected={**row,"positives":row["positives" if arm=="B1" else "local_positives"]}
            t=time.perf_counter()
            decoded,_=diag.decode(cache,selected,torch,predictor,multiple=False)
            elapsed=(time.perf_counter()-t)*1000
            record(arm,selected,decoded[0],elapsed,1)
            prepared[arm]=(selected,decoded[0],elapsed)
        selected,mask,decode_ms=prepared["B2"]
        t=time.perf_counter()
        status,reason,features=mask_validation(cache,cues,mask,seed,selected)
        duration=decode_ms+(time.perf_counter()-t)*1000
        record("B3",selected,mask,duration,1,status,reason,features)
        t=time.perf_counter()
        expanded=branch_recovery(mask,cues,row["scale"]) if status=="accept" else mask
        record("B4",selected,expanded,duration+(time.perf_counter()-t)*1000,1,status,reason,
               {**features,"added_raw_px":int((expanded&~mask).sum())})
    gpu=pilot.cuda_report(torch)
    for arm in ARMS:
        t=time.perf_counter()
        regions=[v for k,v in masks[arm].items() if k.endswith("_raw")]
        raw=np.logical_or.reduce(regions) if regions else np.zeros_like(cache["valid_domain"])
        owned=replay_owner(cache,prior,raw).accessory&cache["valid_domain"]
        masks[arm].update(raw=raw,owned=owned)
        info[arm].update(gpu=gpu,proposal_ms=proposal_ms)
        info[arm]["runtime_ms"]+=(time.perf_counter()-t)*1000
    return masks,info


def inference(stage):
    pilot.approve_record()
    rows=pilot.sources()
    start=time.perf_counter()
    torch,predictor,model=load_model("cuda")
    frozen=pilot.load(pilot.OUT/"model.json")
    assert model["checkpoint_sha256"]==frozen["checkpoint_sha256"]
    pilot.write(OUT/f"{stage}_model.json",dict(load_ms=(time.perf_counter()-start)*1000,model=model))
    if stage=="holdback":
        for fixture in fixture_cases():
            if not fixture.name.startswith("neg_"):
                continue
            cache,_=fixture_inputs(fixture)
            cache["valid_domain"]=np.ones_like(cache["hair"])
            masks,info=run_case(cache,recovery(cache),torch,predictor)
            pilot.write(OUT/"holdback"/f"{fixture.name}.json",{
                arm:{"false_accessory_px":int(masks[arm]["owned"].sum()),**info[arm]} for arm in ARMS})
        return
    for ident,row,pose,source_path in pilot.cases(rows):
        cache=diag.verify_cache(ident,row,pose,source_path)
        masks,info=run_case(cache,recovery(cache),torch,predictor)
        path=OUT/ident/pose
        path.mkdir(parents=True,exist_ok=True)
        for arm in ARMS:
            np.savez_compressed(path/f"{arm}.npz",**masks[arm])
            pilot.write(path/f"{arm}.json",info[arm])
        print(ident,pose,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("automatic","holdback"))
    args=parser.parse_args()
    inference(args.stage)


if __name__=="__main__":
    main()
