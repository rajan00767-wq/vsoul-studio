"""Score the isolated capability and semantic-discovery runs."""
import statistics

import cv2
import numpy as np
from PIL import Image, ImageDraw

import benchmark_v13_3_13_alternative_models as model
import reassess_v13_3_13_accessory_architecture as diag
import run_v13_3_13_multi_image_pilot as pilot


def box_iou(a,b):
    def area(box):
        return max(0,box[2]-box[0])*max(0,box[3]-box[1])
    common=area((max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])))
    denominator=area(a)+area(b)-common
    return common/denominator if denominator else 0.


def match_boxes(detections,objects):
    pairs=sorted(((box_iou(d["box"],box),i,name) for i,d in enumerate(detections)
                  for name,box in objects.items()),reverse=True)
    matched={}
    used=set()
    for score,i,name in pairs:
        if score>=.5 and i not in matched and name not in used:
            matched[i]=(name,score)
            used.add(name)
    return matched


def transport_boxes(detections,pose,native_shape,valid):
    h,w=native_shape
    vx,vy,vr,vb=diag.bbox(valid)
    result={}
    for i,d in enumerate(detections):
        x,y,r,b=d["box"]
        if pose=="mirror":
            x,r=w-r,w-x
        elif pose=="resize":
            fx,fy=valid.shape[1]/w,valid.shape[0]/h
            x,y,r,b=x*fx,y*fy,r*fx,b*fy
        elif pose=="translation":
            x,r=x+vx,r+vx
            y,b=y+vy,b+vy
        elif pose=="crop-shift":
            shift=h-vb
            y,b=y-shift,b-shift
        clipped=max(vx,x),max(vy,y),min(vr,r),min(vb,b)
        if clipped[0]<clipped[2] and clipped[1]<clipped[3]:
            result[str(i)]=clipped
    return result


def micro(rows):
    tp,fp,fn=(sum(row[k] for row in rows) for k in ("tp","fp","fn"))
    return dict(precision=pilot.ratio(tp,tp+fp),recall=pilot.ratio(tp,tp+fn),iou=pilot.ratio(tp,tp+fp+fn))


def boundary_score(raw,truth,allowed):
    kernel=np.ones((3,3),np.uint8)
    interior=cv2.erode(allowed.astype(np.uint8),kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    def edge(mask):
        return mask&~(cv2.erode(mask.astype(np.uint8),kernel)>0)&interior
    predicted,reference=edge(raw),edge(truth)
    tolerance=np.ones((5,5),np.uint8)
    near_ref=cv2.dilate(reference.astype(np.uint8),tolerance)>0
    near_prediction=cv2.dilate(predicted.astype(np.uint8),tolerance)>0
    return {"predicted_edge_px":int(predicted.sum()),"reference_edge_px":int(reference.sum()),
        "precision_hits":int((predicted&near_ref).sum()),"recall_hits":int((reference&near_prediction).sum()),
        "tolerance_px":2}


def runtime(rows,ident,active=None):
    active=rows if active is None else active
    model_info=pilot.load(model.OUT/ident/"model.json")
    warm=[row["runtime_ms"] for row in active[1:]]
    def peak(key):
        return max((v for r in [*rows,{"gpu":model_info["after"]}] if (v:=r["gpu"].get(key)) is not None),default=None)
    return {"model":model_info,"warm_median_ms":statistics.median(warm),"warm_max_ms":max(warm),
        "cold_first_case_ms":active[0]["runtime_ms"],
        "peak_gpu_allocated_bytes":peak("peak_allocated_bytes"),
        "peak_gpu_reserved_bytes":peak("peak_reserved_bytes"),
        "max_sampled_process_rss_bytes":peak("process_rss_bytes"),
        "peak_process_working_set_bytes":peak("process_peak_rss_bytes")}


def detect_evaluation(det,labels,source,valid):
    objects={r["object"]:diag.bbox(ref) for r,ref in diag.oracle_rows(labels,valid)}
    matched=match_boxes(det,objects)
    rendered=Image.fromarray(source)
    draw=ImageDraw.Draw(rendered)
    for name,box in objects.items():
        draw.rectangle(box,outline=(47,201,241),width=2)
    logged=[]
    for i,d in enumerate(det):
        (x0,y0,x1,y1)=d["box"]
        roi=np.s_[int(y0):int(np.ceil(y1)),int(x0):int(np.ceil(x1))]
        garment=labels["garment"][roi]&labels["scored"][roi]&valid[roi]
        considered=labels["scored"][roi]&valid[roi]
        hits,quality=matched.get(i,(None,None))
        record={**d,"matched_object":hits,"matched_iou":quality,
            "reviewed_garment_fraction":pilot.ratio(int(garment.sum()),int(considered.sum())),
            "reviewed_pixels":int(considered.sum())}
        logged.append(record)
        draw.rectangle(d["box"],outline=(52,227,133) if hits else (248,103,53),width=3)
        draw.text((x0,max(0,y0-13)),f"{d['text']} {d['confidence']:.2f}",fill=(255,235,70))
    return dict(tp=len(matched),fp=len(det)-len(matched),fn=len(objects)-len(matched),
        missed=sorted(set(objects)-{name for name,_ in matched.values()}),detections=logged,
        negative_false_boxes=len(det) if not objects else None,
        unmatched_garment_lookalikes=sum(d["matched_object"] is None and (d["reviewed_garment_fraction"] or 0)>=.5
                                        for d in logged)),rendered


def main():
    pilot.approve_record()
    rows=pilot.sources()
    names=("tiny","small","hq")
    report=dict(capability={},discovery={},summary={},runtime={},rendered="UNSUPPORTED",
        owned="UNSCORED: isolated raw capability and detection only",matching_pattern="UNVERIFIED")
    prompt_contract={}
    frozen={}
    for name in (*names,"dino"):
        for ident,row,pose,path in pilot.cases(rows):
            target=model.OUT/name/ident/pose
            cache=diag.verify_cache(ident,row,pose,path)
            valid=cache["valid_domain"]
            labels=diag.reference(ident,pose)
            if name=="dino":
                data=pilot.load(target/"detections.json")
                det=data["detections"]
                if pose=="baseline":
                    frozen[ident]=det
                result,overlay=detect_evaluation(det,labels,cache["source"],valid)
                transported=transport_boxes(frozen[ident],pose,tuple(row["size"][::-1]),valid)
                matched=match_boxes(det,transported)
                result["detection_consistency_vs_transported_baseline"]={"matched":len(matched),
                    "expected":len(transported),"observed":len(det),
                    "matched_mean_iou":statistics.mean(value[1] for value in matched.values()) if matched else None}
                overlay.save(target/"detection_overlay.png")
                result.update(runtime_ms=data["runtime_ms"],gpu=data["gpu"])
                report["discovery"].setdefault(ident,{})[pose]=result
                continue
            data=pilot.load(target/"metrics.json")
            prompts=[{k:r[k] for k in ("object","crop","box","positives")} for r in data["objects"]]
            key=(ident,pose)
            if name=="tiny":
                prompt_contract[key]=prompts
            else:
                assert prompt_contract[key]==prompts
            with np.load(target/"masks.npz") as saved:
                raw=saved["raw"]
            if pose=="baseline":
                frozen[name,ident]=raw
            expected=pilot.geometry(frozen[name,ident],pose)
            objects=[target for _,target in diag.oracle_rows(labels,valid)]
            truth=np.logical_or.reduce(objects) if objects else np.zeros_like(valid)
            data["raw_boundary"]=boundary_score(raw,truth,labels["scored"]&valid)
            data["raw_iou_vs_transported_baseline"]=pilot.metrics(raw,expected,valid)["iou"]
            report["capability"].setdefault(name,{}).setdefault(ident,{})[pose]=data

    for name,cases in report["capability"].items():
        values=[v for poses in cases.values() for v in poses.values()]
        positive=[v for v in values if v["prompted_objects"]]
        tails=[r["tail_recall"] for r in positive if r["tail_recall"] is not None]
        edges=[v["raw_boundary"] for v in positive]
        edge_precision=pilot.ratio(sum(v["precision_hits"] for v in edges),sum(v["predicted_edge_px"] for v in edges))
        edge_recall=pilot.ratio(sum(v["recall_hits"] for v in edges),sum(v["reference_edge_px"] for v in edges))
        report["summary"][name]=dict(raw=micro([v["raw"] for v in values]),
            boundary={"precision":edge_precision,"recall":edge_recall,
                      "f1":(2*edge_precision*edge_recall/(edge_precision+edge_recall)
                            if edge_precision+edge_recall else 0.) if None not in (edge_precision,edge_recall) else None,
                      "reference_edge_px":sum(v["reference_edge_px"] for v in edges)},
            positive_iou_passes=sum((r["raw"]["iou"] or 0)>=.9 for r in positive),
            positive_cases=len(positive),average_tail_recall=statistics.mean(tails))
        report["runtime"][name]=runtime(values,name,positive)
    cases=[r for cases in report["discovery"].values() for r in cases.values()]
    tp,fp,fn=(sum(row[key] for row in cases) for key in ("tp","fp","fn"))
    lookalikes={p.stem:pilot.load(p) for p in (model.OUT/"dino"/"lookalikes").glob("*.json")}
    report["synthetic_lookalikes"]=lookalikes
    report["summary"]["dino"]={
        "precision":pilot.ratio(tp,tp+fp),"recall":pilot.ratio(tp,tp+fn),
        "tp":tp,"fp":fp,"fn":fn,"negative_false_boxes":sum(row["negative_false_boxes"] or 0 for row in cases),
        "garment_lookalikes":sum(row["unmatched_garment_lookalikes"] for row in cases),
        "synthetic_false_boxes":sum(len(d["detections"]) for d in lookalikes.values())}
    report["runtime"]["dino"]=runtime(cases,"dino")
    base=report["summary"]["tiny"]
    alt={k:report["summary"][k] for k in names[1:]}
    improvements=[k for k,value in alt.items() if value["average_tail_recall"]>=base["average_tail_recall"]+.05
                  and value["raw"]["iou"]>=base["raw"]["iou"]-.02]
    dino=report["summary"]["dino"]
    gate=(dino["precision"] or 0)>=.8 and (dino["recall"] or 0)>=.8 and dino["negative_false_boxes"]==0
    report["phase3"]={"status":"ELIGIBLE" if gate and improvements else "STOPPED_BEFORE_COMBINATION",
        "segmentation_candidates":improvements,"semantic_gate_passed":gate,
        "gate":"Alternative gains 5 percentage points on mean tail recall, loses at most 2 points raw IoU, and semantic precision and recall reach .80 with zero real negative boxes."}
    frozen_b3=pilot.PILOT/"instance_discovery"/"authoritative_metrics.json"
    report["phase3"]["frozen_c0_b3"]=pilot.load(frozen_b3)["summary"]["B3"]
    report["phase3"]["frozen_c0_metrics_sha256"]=pilot.sha(frozen_b3)
    pilot.write(model.OUT/"authoritative_metrics.json",report)


if __name__=="__main__":
    main()
