"""Independent attachment, grouping and textile probes around frozen P2."""
import json
import time

import cv2
import numpy as np

from benchmark_v13_3_13_accessory_presence import (
    corroborated_judgment, evidence, footprint_on_samples, judgment, prior_inputs, region_features, scope, OUT as PRESENCE,
)
import benchmark_v13_3_13_localized_accessory as sam
from finalize_v13_3_13_pa04 import OUT
from diagnose_v13_3_13_quality_ceiling import read, save, tint
from evaluate_v13_3_13_hair_correction import score
from pipelines.uniform_swap.experimental_hair_ownership import _repeats_on_garment
from pipelines.uniform_swap.ontology_registry import SCHP_CLOTHING_CLASSES


def attachment_path(cache, plan, footprint, cue):
    """Require an observed connected hair corridor between object and anchor."""
    ys,xs=scope(plan)
    width=xs.stop-xs.start
    height=ys.stop-ys.start
    radius=max(3,round(min(height,width)*.15))
    x0,y0=max(0,xs.start-radius),max(0,ys.start-radius)
    x1,y1=min(cache["source"].shape[1],xs.stop+radius),min(cache["source"].shape[0],ys.stop+radius)
    region=np.s_[y0:y1,x0:x1]
    schp,bis=cache["schp"][region],cache["bisenet"][region]
    hair=(schp==2)|(bis==17)
    anchor=(schp==2)&(bis==17)
    skin=cache["head_neck"][region]
    cloth=np.isin(schp,tuple(SCHP_CLOTHING_CLASSES))&(bis==16)
    path=hair&~skin&~cloth&(cache["matte"][region]>20)
    _,labels=cv2.connectedComponents(path.astype(np.uint8),connectivity=8)
    valid_ids=np.unique(labels[anchor&path])
    connected=path&np.isin(labels,valid_ids)
    attached=connected[ys.start-y0:ys.stop-y0,xs.start-x0:xs.stop-x0]
    rim=footprint&~(cv2.erode(footprint.astype(np.uint8),sam.KERNEL)>0)
    recovered=rim&sam.dilate(attached,1)&~sam.dilate(cue["hair"],1)
    return float(recovered.sum()/max(1,rim.sum()))


def grouping(cache, plan, features, *, valid=None):
    rgb=cache["source"][scope(plan)]
    original=footprint_on_samples(rgb,plan,valid)
    count,labels,stats,_=cv2.connectedComponentsWithStats(original.astype(np.uint8),connectivity=8)
    pieces=np.zeros_like(original)
    supported=[]
    for i in range(1,count):
        piece=labels==i
        seed_overlap=int((piece&plan["core"]).sum())
        if seed_overlap and seed_overlap/int(stats[i,4]) >= .25:
            pieces |= piece
            supported.append(seed_overlap)
    if len(supported)<2:
        return features["seed_continuity"], None, supported
    return float(sum(supported)/plan["core"].sum()),pieces,supported


def textile_continuity(cache, plan):
    schp,bis=cache["schp"],cache["bisenet"]
    cloth=np.isin(schp,tuple(SCHP_CLOTHING_CLASSES))&(bis==16)
    region=scope(plan)
    seed=plan["core"]
    outside=cloth&~(cache["legacy_accessory"]|cache["accessory"])
    return bool(np.all(cloth[region][seed]) and _repeats_on_garment(
        cache["source"],seed,(region[0].start,region[1].start),outside))


def case_run(cache, prior, torch, predictor, path):
    raw_or={}
    selections={name:np.zeros_like(prior) for name in ("P2","A","B","C","BC","BC_independent","BC_corroborated")}
    overhead={key:0. for key in ("localization_ms","presence_ms","attachment_ms","grouping_ms","textile_ms",
                                 "accepted_inference_ms")}
    t=time.perf_counter()
    planes=sam.proposals(cache,prior)
    overhead["localization_ms"]=(time.perf_counter()-t)*1000
    notes=[]
    cv2.setRNGSeed(2026)
    for i,plan in enumerate(planes):
        t=time.perf_counter()
        cue=evidence(cache,plan)
        footprint,features=region_features(cache,plan,cue)
        initial=judgment(features)
        overhead["presence_ms"]+=(time.perf_counter()-t)*1000
        t=time.perf_counter()
        connection=attachment_path(cache,plan,footprint,cue)
        a=judgment({**features,"hair_attachment_rim":max(features["hair_attachment_rim"],connection)})
        overhead["attachment_ms"]+=(time.perf_counter()-t)*1000
        t=time.perf_counter()
        continuity,pieces,components=grouping(cache,plan,features)
        b=judgment({**features,"seed_continuity":continuity})
        overhead["grouping_ms"]+=(time.perf_counter()-t)*1000
        t=time.perf_counter()
        repeat=textile_continuity(cache,plan)
        c=judgment({**features,"garment_pattern_repeated":features["garment_pattern_repeated"] or repeat})
        overhead["textile_ms"]+=(time.perf_counter()-t)*1000
        combined = c if c[0] == "reject" and repeat else b
        joint_features = {**features,
            "seed_continuity": continuity if initial[0] != "accept" else features["seed_continuity"],
            "garment_pattern_repeated": features["garment_pattern_repeated"] or repeat}
        independent = judgment(joint_features, independent_garment=True)
        corroborated = corroborated_judgment(joint_features)
        choices=dict(P2=initial,A=a,B=b,C=c,BC=combined,
                     BC_independent=independent,BC_corroborated=corroborated)
        if initial[0]=="accept":
            # Positive-only mechanisms A/B may add a proposal. Keep an already
            # admitted P2 prompt and mask selection exactly as before.
            choices.update(A=initial,B=initial)
            if not repeat:
                choices["BC"] = initial
        positions={}
        for mode,(verdict,reason) in choices.items():
            if verdict!="accept": continue
            use_group = mode in ("B", "BC", "BC_independent", "BC_corroborated") and initial[0] != "accept" and pieces is not None
            if mode in ("BC_independent", "BC_corroborated"):
                use_group &= features["seed_continuity"] < .55 <= continuity
            shape = pieces if use_group else footprint
            positive=sam.points(plan["core"]&shape&~sam.dilate(cue["skin"],2),5,max(2,min(shape.shape)//14))
            if not positive:
                choices[mode]=("abstain","no anatomically safe positive")
            else:
                positions[mode]=tuple(map(tuple,positive))
        if positions:
            roi=scope(plan)
            t=time.perf_counter()
            with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
                predictor.set_image(np.ascontiguousarray(cache["source"][roi]))
                decoded={}
                for mode,pos in positions.items():
                    if pos not in decoded:
                        masks,_,_=predictor.predict(point_coords=np.asarray(pos,np.float32),
                          point_labels=np.ones(len(pos),np.int32),box=np.asarray(plan["prompt_box"],np.float32),
                          multimask_output=False)
                        decoded[pos]=masks[0].astype(bool)
                    selections[mode][roi]|=decoded[pos]
                    raw_or[f"region{i}_{mode}"]=decoded[pos]
                torch.cuda.synchronize()
            overhead["accepted_inference_ms"]+=(time.perf_counter()-t)*1000
        notes.append(dict(region=i,crop=plan["box"],decisions=choices,grouped_seed_counts=components,
                          connection_rim=connection,extended_textile_repeat=repeat,positive=positions))
    path.mkdir(parents=True,exist_ok=True)
    save("source",cache["source"],directory=path)
    for name,mask in selections.items():
        save(name,mask,directory=path)
        save(name+"_overlay",tint(cache["source"],mask,(49,225,148)),directory=path)
    if raw_or:
        np.savez_compressed(path/"positive_only_candidates.npz",**raw_or)
    return selections,dict(regions=notes,timing_ms=overhead,
        masks_px={name:int(mask.sum()) for name,mask in selections.items()})


def main(target=OUT/"generalization"):
    target.mkdir(parents=True,exist_ok=True)
    cases,_=prior_inputs()
    torch,predictor,model=sam.load_model("cuda")
    report={"model":model,"fixtures":{},"real_smoke":{}}
    for name in ("PA_13","PA_16"):
        cache,prior,_=cases[name]
        selections,details=case_run(cache,prior,torch,predictor,target/name)
        saved=read(PRESENCE/name/"P2_mask.png")>0
        details["frozen_P2_difference_px"]=int((saved!=selections["P2"]).sum())
        details["regions_accepted"]={key:[r["region"] for r in details["regions"] if r["decisions"][key][0]=="accept"]
                                      for key in selections}
        report["real_smoke"][name]=details
    for fixture in sam.fixture_cases():
        cache,prior=sam.fixture_inputs(fixture)
        selections,details=case_run(cache,prior,torch,predictor,target/fixture.name)
        details["kind"]=fixture.kind
        details["scores"]={key:{**score(mask,fixture.accessory_truth,np.ones_like(prior)),
              "forbidden_px":int((mask&fixture.forbidden).sum())} for key,mask in selections.items()}
        report["fixtures"][fixture.name]=details
    (target/"metrics.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(target/"metrics.json")


if __name__=="__main__":
    main()
