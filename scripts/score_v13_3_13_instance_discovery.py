"""Independent evaluation of the instance-discovery outputs."""
import argparse
from pathlib import Path
import statistics
import subprocess
import time

import numpy as np

import benchmark_v13_3_13_instance_discovery as experiment
import reassess_v13_3_13_accessory_architecture as diag
import run_v13_3_13_multi_image_pilot as pilot


def score_instances(result, info, labels, valid):
    allowed=labels["scored"]&valid
    objects={k:v for k,v in labels.items() if k.startswith(("bow-","tie-"))}
    scored=pilot.score_arm(result,info,labels,valid)
    references={}
    for region in info["regions"]:
        mask=result[f"region_{region['region']}_footprint"]
        fractions={k:pilot.metrics(mask,value,allowed)["recall"] for k,value in objects.items()}
        associated=[k for k,v in fractions.items() if v is not None and v>=.25]
        region["object_footprint_recall"]=fractions
        region["associated_objects_at_25pct"]=associated
        for key in associated:
            references.setdefault(key,[]).append(associated)
    for key,values in scored["objects"].items():
        values["union_raw_recall"]=pilot.metrics(result["raw"],objects[key],allowed)["recall"]
        values["union_owned_recall"]=pilot.metrics(result["owned"],objects[key],allowed)["recall"]
        values["has_separate_proposal"]=any(len(associated)==1 for associated in references.get(key,[]))
    distinct=sum(v["has_separate_proposal"] for v in scored["objects"].values())
    known=sum(region["decision"]=="accept" for region in info["regions"])
    scored["instance_separation"]={"objects_with_isolated_proposal":distinct,"reference_objects":len(objects),
        "mixed_proposals":sum(len(region["associated_objects_at_25pct"])>1 for region in info["regions"]),
        "automatically_selected_instances":known,
        "one_to_one_matched_objects":sum(o["matched_proposal"] is not None for o in scored["objects"].values())}
    return scored


def summarize(rows):
    cases=[r for _,_,r in rows]
    positives=[(i,p,r) for i,p,r in rows if r["objects"]]
    negative={p:r["no_bow_whole_native_visible_owned_px"] for _,p,r in rows if not r["objects"]}
    def micro(stage):
        tp,fp,fn=(sum(r[stage][key] for r in cases) for key in ("tp","fp","fn"))
        return dict(precision=pilot.ratio(tp,tp+fp),recall=pilot.ratio(tp,tp+fn),iou=pilot.ratio(tp,tp+fp+fn))
    worst=min(positives,key=lambda a:a[2]["owned"]["iou"] or 0)
    return dict(raw=micro("raw"),owned=micro("owned"),
        owned_positive_90=sum((r["owned"]["iou"] or 0)>=.9 for _,_,r in positives),
        worst_owned=dict(id=worst[0],pose=worst[1],iou=worst[2]["owned"]["iou"]),
        no_bow_false_px=negative,
        median_warm_ms=statistics.median(r["runtime_ms"] for r in cases[1:]),
        cases_under_one_second=sum(r["runtime_ms"]<1000 for r in cases[1:]),
        allocated_mib=max(r["gpu"]["peak_allocated_bytes"] for r in cases)/2**20,
        reserved_mib=max(r["gpu"]["peak_reserved_bytes"] for r in cases)/2**20,
        sam_calls=sum(r["sam_calls"] for r in cases))


def main():
    pilot.approve_record()
    root=experiment.OUT
    rows=pilot.sources()
    original=pilot.load(diag.OUT/"metrics.json")
    report={"cases":{},"matching_pattern":"UNVERIFIED","rendered":"UNSUPPORTED",
            "frozen_architecture_metrics_sha256":pilot.sha(diag.OUT/"metrics.json"),
            "frozen_pilot_metrics_sha256":pilot.sha(pilot.OUT/"authoritative_metrics.json"),
            "starting_checkpoint":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()}
    prediction_base={}
    for ident,row,pose,path in pilot.cases(rows):
        cache=diag.verify_cache(ident,row,pose,path)
        labels=diag.reference(ident,pose)
        valid=cache["valid_domain"]
        # Timed separately on the same warm source cache. Shared cost is added
        # once to each arm estimate. It does not rerun model inference.
        begin=time.perf_counter()
        experiment.recovery(cache)
        recovery_ms=(time.perf_counter()-begin)*1000
        target=root/ident/pose
        base=original["cases"][ident][pose]["A0"]["corroborated-bc"]
        arms={"B0":base}
        for arm in experiment.ARMS:
            info=pilot.load(target/f"{arm}.json")
            with np.load(target/f"{arm}.npz") as predicted:
                masks=dict(predicted)
            result=score_instances(masks,info,labels,valid)
            result["proposal_ms"]=info["proposal_ms"]
            result["shared_recovery_ms"]=recovery_ms
            result["runtime_ms"]+=recovery_ms
            if pose=="baseline":
                prediction_base[(ident,arm)]=masks["owned"]
            expected=pilot.geometry(prediction_base[(ident,arm)],pose)
            result["owned_iou_vs_transport_of_baseline_prediction"]=pilot.metrics(masks["owned"],expected,valid)["iou"]
            if arm=="B4":
                with np.load(target/"B3.npz") as previous:
                    added=masks["raw"]&~previous["raw"]
                result["growth"]={
                    "added_raw_px":int(added.sum()),
                    "added_scored_tail_px":int((added&labels.get("part_tails",np.zeros_like(added))&labels["scored"]&valid).sum()),
                    "added_scored_garment_px":int((added&labels["garment"]&labels["scored"]&valid).sum()),
                }
            arms[arm]=result
            diag.overlays(target,cache["source"],labels,masks,info,arm)
        report["cases"].setdefault(ident,{})[pose]=arms
    report["summary"]={}
    for arm in ("B0",*experiment.ARMS):
        samples=[(i,p,a[arm]) for i,cases in report["cases"].items() for p,a in cases.items()]
        report["summary"][arm]=summarize(samples)
    report["holdback"]={q.stem:pilot.load(q) for q in (root/"holdback").glob("*.json")}
    pilot.write(root/"authoritative_metrics.json",report)


if __name__=="__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
