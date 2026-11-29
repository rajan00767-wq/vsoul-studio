"""Four-source offline pilot. Source, automatic predictions and labels stay separate."""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
import time
from zipfile import ZipFile, ZIP_DEFLATED

import cv2
import numpy as np
from PIL import Image

PILOT = Path("outputs/production_acceptance/pa04_v13_3_13/multi_image_pilot")
OUT = PILOT / "execution"
REVIEW = PILOT / "correction_review"
POSES = ("baseline","mirror","resize","translation","crop-shift")
ARMS = ("p2","corroborated-bc","normalized-local")
IDS = {"pilot-e9c53862cae6c1bb","pilot-2956c4c3ca236ec2",
       "pilot-c4b24da06340d85c","pilot-f3e347666b311d00"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2),encoding="utf-8")


def approve_record():
    path = PILOT/"pilot_approval.json"
    if not path.is_file():
        raise ValueError("Awaiting independent approval of the staged correction previews")
    record = load(path)
    if (record.get("status")!="APPROVED" or not record.get("reviewer")
            or set(record.get("approved_source_ids",[]))!=IDS
            or sha(REVIEW/"review_manifest.json")!=record.get("review_manifest_sha256")):
        raise ValueError("Review approval does not cover these pinned sources and corrections")
    return record


def sources():
    rows = {row["id"]:row for row in load(PILOT/"pilot_manifest.json")["slots"] if row.get("id")}
    if set(rows)!=IDS:
        raise ValueError("Pilot membership differs from the four approved pilot IDs")
    protected = ("test_images/T001-T005/curly_hair.png","test_images/T006-T010/braids.png",
        "test_images/T011-T015/maroon_bows.png","test_images/T016-T020/no_bows.png",
        "test_images/T021-T025/glasses_bindi.png","extra_images/blue_bg_boy.png",
        "extra_images/straight_hair.png","extra_images/blue_bg_bows.png","extra_images/blue_bg_girl.png")
    def pixel_hash(path):
        with Image.open(path) as image:
            rgb=image.convert("RGB")
            return hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()
    frozen = {pixel_hash(Path("test_dataset")/name) for name in protected}
    for ident,row in rows.items():
        approved = row["status"]=="APPROVED FOR ANNOTATION" and row.get("annotation_permission") and row.get("provenance")
        fixture = ident=="pilot-2956c4c3ca236ec2" and row["status"]=="READY FOR ANNOTATION"
        source=Path(row["source"])
        if not ((approved or fixture) and row["cohort"]=="development"
                and sha(source)==row["file_sha256"] and pixel_hash(source)==row["rgb_sha256"]
                and row["rgb_sha256"] not in frozen):
            raise ValueError(f"Unapproved, changed or protected source: {ident}")
    return rows


def geometry(value, pose, *, rgb=False):
    h,w=value.shape[:2]
    if pose=="baseline":
        return value.copy()
    if pose=="mirror":
        return value[:,::-1].copy()
    if pose=="resize":
        out=cv2.resize(value if rgb else value.astype(np.uint8),(round(.75*w),round(.75*h)),
                       interpolation=cv2.INTER_LANCZOS4 if rgb else cv2.INTER_NEAREST_EXACT)
        return out.astype(value.dtype)
    result=np.full_like(value,211 if rgb else 0)
    if pose=="translation":
        dx,dy=max(1,round(w*25/800)),max(1,round(h*20/1024))
        result[dy:,dx:]=value[:-dy,:-dx]
    elif pose=="crop-shift":
        shift=max(1,round(h*30/1024))
        result[:-shift]=value[shift:]
    else:
        raise ValueError(pose)
    return result


def cuda_report(torch):
    torch.cuda.synchronize()
    return {"peak_allocated_bytes":torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes":torch.cuda.max_memory_reserved()}


def cases(rows):
    for ident,row in rows.items():
        for pose in POSES:
            yield ident,row,pose,OUT/ident/pose


def cache_stage(rows, approval):
    from build_v13_3_13_evidence import accessory_for
    from validate_v13_3_13_final_transforms import suite, SCHP_CLOTHING_CLASSES
    import torch

    for ident,row,pose,path in cases(rows):
        with Image.open(row["source"]) as image:
            native=np.asarray(image.convert("RGB"))
        source=geometry(native,pose,rgb=True)
        valid=geometry(np.ones(native.shape[:2],bool),pose)
        torch.cuda.reset_peak_memory_stats()
        tick=time.perf_counter()
        parse=suite.semantic_parser.parse_source(source,job_id=f"pilot_{ident}_{pose}")
        layer=suite.identity_extractor.extract(source,job_id=f"pilot_{ident}_{pose}",parse_data={
            **parse,"experimental_accessory_discovery":False,"experimental_scalar_crown_vibrancy":True},save_debug=False)
        schp,bis=parse["schp_labels"],parse["bisenet_parsing"]
        cloth=np.isin(schp,tuple(SCHP_CLOTHING_CLASSES))|(bis==16)
        accessory,_,_=accessory_for("H",source,parse,layer,cloth)
        cache=dict(source=source,valid_domain=valid,hair=layer["original_hair_mask"]&valid,
            accessory=accessory&valid,legacy_accessory=layer["original_accessory_mask"]&valid,
            head_neck=layer["authentic_head_neck_mask"]&valid,face=layer["original_face_mask"]&valid,
            schp=np.where(valid,schp,0),bisenet=np.where(valid,bis,0),
            matte=np.where(valid,parse["birefnet_alpha"],0).astype(np.uint8),
            garment_alpha=np.zeros_like(valid,dtype=np.uint8))
        for key in ("schp_hair_prob","schp_clothing_prob"):
            if parse.get(key) is not None:
                cache[key]=np.where(valid,parse[key],0)
        path.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(path/"source_cache.npz",**cache)
        write(path/"cache_metadata.json",dict(source_sha256=row["file_sha256"],
              approval=approval["review_manifest_sha256"],cache_sha256=sha(path/"source_cache.npz"),
              runtime_ms=(time.perf_counter()-tick)*1000,gpu=cuda_report(torch),
              identity_extraction_valid=layer.get("validation",{}).get("is_valid"),
              registered_garment_plate="UNAVAILABLE: no verified registered pilot plate supplied"))
        print("cached",ident,pose,flush=True)


def infer_stage(rows, approval):
    from validate_v13_3_13_final_transforms import p2_infer,recovery,load_model
    from benchmark_v13_3_13_final_transform_stabilization import Experiment
    from stabilize_v13_3_13_p2 import replay_owner

    torch,predictor,model=load_model("cuda")
    write(OUT/"model.json",model)
    for ident,row,pose,path in cases(rows):
        meta=load(path/"cache_metadata.json")
        if (meta["cache_sha256"]!=sha(path/"source_cache.npz") or meta["source_sha256"]!=row["file_sha256"]
                or meta["approval"]!=approval["review_manifest_sha256"]):
            raise ValueError("Cache provenance mismatch")
        with np.load(path/"source_cache.npz") as stored:
            cache=dict(stored)
        valid=cache["valid_domain"]
        prior=recovery(cache)
        b_evidence=b_info=b_raw=None
        for arm in ARMS:
            torch.cuda.reset_peak_memory_stats()
            tick=time.perf_counter()
            if arm=="normalized-local":
                _,local=Experiment().segment(cache,b_raw,b_evidence,b_info,torch,predictor,path,normalized_only=True)
                raw=local["masks"]["normalized_local"]
                audit=local["local_regions"]
                region_rows={r["region"]:r for r in local["plans"]}
                regions=[dict(region=i,decision=r["decision"],reason=r["reason"],
                    positives=region_rows[i]["stable_positives"] if i in region_rows else [])
                    for i,r in enumerate(b_info["regions"])]
            else:
                audit={}
                raw,info=p2_infer(cache,prior.accessory,torch,predictor,audit=audit,valid=valid,
                                   robust=arm=="corroborated-bc",capture_regions=True)
                if arm=="corroborated-bc":
                    b_raw,b_evidence,b_info=raw,audit,info
                regions=[dict(region=i,decision=r["decision"],reason=r["reason"],
                          positives=[(r["crop"][0]+x,r["crop"][1]+y) for x,y in r["positives"]])
                         for i,r in enumerate(info["regions"])]
            raw=raw & valid
            owned=replay_owner(cache,prior,raw).accessory & valid
            result={k:v for k,v in audit.items() if k.endswith(("_footprint","_raw"))}
            if arm=="corroborated-bc":
                for i,r in enumerate(regions):
                    selected=f"region_{i}_selected_footprint"
                    if selected in result:
                        result[f"region_{i}_footprint"]=result.pop(selected)
            np.savez_compressed(path/f"{arm}.npz",raw=raw,owned=owned,**result)
            write(path/f"{arm}.json",dict(runtime_ms=(time.perf_counter()-tick)*1000,
                   regions=regions,sam_calls=sum(region["decision"]=="accept" for region in regions),
                   gpu=cuda_report(torch),cache_sha256=meta["cache_sha256"],
                   result_sha256=sha(path/f"{arm}.npz")))
        print("inferred",ident,pose,flush=True)


def ratio(n,d):
    return n/d if d else None


def metrics(pred,truth,valid):
    pred,truth=pred&valid,truth&valid
    tp=int((pred&truth).sum())
    return dict(tp=tp,fp=int((pred&~truth).sum()),fn=int((truth&~pred).sum()),
        precision=ratio(tp,int(pred.sum())),recall=ratio(tp,int(truth.sum())),iou=ratio(tp,int((pred|truth).sum())))


def score_arm(result, info, labels, valid):
    allowed=labels["scored"]&valid
    objects={key:value for key,value in labels.items() if key.startswith(("bow-","tie-"))}
    target=np.logical_or.reduce(list(objects.values())) if objects else np.zeros_like(valid)
    zero=np.zeros_like(valid)
    footprints={r["region"]:result.get(f"region_{r['region']}_footprint",zero) for r in info["regions"]}
    candidates={r["region"]:result.get(f"region_{r['region']}_raw",zero) for r in info["regions"] if r["decision"]=="accept"}
    points={r["region"]:r["positives"] for r in info["regions"]}
    def clicks(ids, truth):
        values=[(bool(truth[y,x]),bool(allowed[y,x])) for i in ids for x,y in points[i]]
        yes=sum(positive for positive,known in values if known)
        known=sum(known for _,known in values)
        return dict(correct=yes,scored=known,unknown=len(values)-known,accuracy=ratio(yes,known))
    pairs=sorted(((int((truth&pred&allowed).sum()),key,i) for key,truth in objects.items()
                  for i,pred in candidates.items()),reverse=True)
    matches={}
    used=set()
    for common,key,i in pairs:
        if common and key not in matches and i not in used:
            matches[key]=i
            used.add(i)
    proposal=np.logical_or.reduce(list(footprints.values())) if footprints else zero
    individual={}
    for key,truth in objects.items():
        i=matches.get(key)
        raw=candidates.get(i,zero)
        individual[key]=dict(raw=metrics(raw,truth,allowed),owned=metrics(raw&result["owned"],truth,allowed),
            proposal_recall=metrics(proposal,truth,allowed)["recall"],prompts=clicks([] if i is None else [i],truth),
            matched_proposal=i)
    parts={key:{"raw_recall":metrics(result["raw"],mask,allowed)["recall"],
                "owned_recall":metrics(result["owned"],mask,allowed)["recall"],
                "proposal_recall":metrics(proposal,mask,allowed)["recall"]}
           for key,mask in labels.items() if key.startswith("part_")}
    return dict(raw=metrics(result["raw"],target,allowed),owned=metrics(result["owned"],target,allowed),
        proposal_recall=metrics(proposal,target,allowed)["recall"],prompts=clicks(points,target),objects=individual,parts=parts,
        false_accessory_px_in_scored_domain=int((result["owned"]&allowed&~target).sum()),
        no_bow_whole_native_visible_owned_px=int((result["owned"]&valid).sum()) if not objects else None,
        unscored_owned_px=int((result["owned"]&valid&~allowed).sum()),
        unmatched_accepted_regions=[i for i in candidates if i not in used],scored_px=int(allowed.sum()),
        rendered={"status":"UNSUPPORTED","reason":"No verified registered garment plate; ownership is source-domain only"},
        runtime_ms=info["runtime_ms"],gpu=info["gpu"],sam_calls=info.get("sam_calls"),
        regions=info["regions"])


def write_report(path, report, rows):
    def percent(value):
        return f"{value:.2%}" if value is not None else "Unscored"

    text = [
        "# V13.3.13 reduced development pilot",
        "",
        "Matching-pattern generalization remains unverified. No verified registered garment plates were available, so rendered coverage, leakage and likeness are unsupported.",
        "",
        "| Arm | Raw precision | Raw recall | Raw IoU | Owned IoU | Positive pose cases at 90% owned IoU |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, summary in report["summary"].items():
        raw = summary["raw_micro"]
        text.append(f"| {arm} | {percent(raw['precision'])} | {percent(raw['recall'])} | {percent(raw['iou'])} | "
                    f"{percent(summary['owned_micro']['iou'])} | {summary['owned_iou_at_least_90']}/{summary['scored_positive_cases']} |")
    text.extend(["", "| Source | Pose | Arm | Raw IoU | Owned IoU | Proposal recall | Correct/scored prompts | No-bow false px |",
                 "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"])
    for ident,source_cases in report["cases"].items():
        for pose,arms in source_cases.items():
            for arm,result in arms.items():
                prompt=result["prompts"]
                negative=result["no_bow_whole_native_visible_owned_px"]
                text.append(f"| {rows[ident]['category']} | {pose} | {arm} | {percent(result['raw']['iou'])} | "
                            f"{percent(result['owned']['iou'])} | {percent(result['proposal_recall'])} | "
                            f"{prompt['correct']}/{prompt['scored']} | {negative if negative is not None else 'N/A'} |")
    if report["identity_extraction_flags"]:
        text.extend(["","Identity extraction validation flagged these source-plane cases:"])
        for case in report["identity_extraction_flags"]:
            text.append(f"- {rows[case['id']]['category']}, {case['pose']}. Scored for developmental segmentation only.")
    text.extend(["","Per-object precision, recall, IoU, unmatched detections, abstentions, prompt counts, timings and GPU peaks are in authoritative_metrics.json.",
                 "No-bow false pixels are counted over the valid image for the independently reviewed negative. All other pixel metrics exclude unknown, ambiguous and contested pixels."])
    path.write_text("\n".join(text)+"\n",encoding="utf-8")


def score_stage(rows, approval):
    review=load(REVIEW/"review_manifest.json")
    report=dict(annotation_approval=approval,matching_pattern="UNVERIFIED",cases={},cache={},
                identity_extraction_flags=[])
    cache_log=PILOT/"pilot_cache.log"
    logged={}
    if cache_log.exists():
        logged={(ident,pose):flag=="True" for flag,ident,pose in re.findall(
            r"Identity extracted: valid=(True|False).*?cached (pilot-\w+) ([-\w]+)",
            cache_log.read_text(encoding="utf-8",errors="replace"),re.S)}
    for ident,row,pose,path in cases(rows):
        record=review["sources"][ident]
        pinned=REVIEW/record["file"]
        if sha(pinned)!=record["sha256"] or record["source_sha256"]!=row["file_sha256"]:
            raise ValueError("Labels are not the correction package reviewed")
        with np.load(pinned) as native:
            labels={key:geometry(native[key],pose) for key in native.files}
        meta=load(path/"cache_metadata.json")
        if sha(path/"source_cache.npz")!=meta["cache_sha256"] or meta["approval"]!=approval["review_manifest_sha256"]:
            raise ValueError("Scoring cache provenance mismatch")
        with np.load(path/"source_cache.npz") as stored:
            valid=stored["valid_domain"]
        entry={}
        for arm in ARMS:
            info=load(path/f"{arm}.json")
            if sha(path/f"{arm}.npz")!=info["result_sha256"] or info["cache_sha256"]!=meta["cache_sha256"]:
                raise ValueError("Scoring predictions provenance mismatch")
            with np.load(path/f"{arm}.npz") as stored:
                entry[arm]=score_arm(dict(stored),info,labels,valid)
        report["cases"].setdefault(ident,{})[pose]=entry
        if meta.get("identity_extraction_valid",logged.get((ident,pose))) is False:
            report["identity_extraction_flags"].append({"id":ident,"pose":pose})
        report["cache"].setdefault(ident,{})[pose]=meta
    report["summary"]={}
    for arm in ARMS:
        values=[(ident,pose,arms[arm]) for ident,image_cases in report["cases"].items()
                for pose,arms in image_cases.items()]
        positive=[(i,p,r) for i,p,r in values if r["objects"]]
        worst=min(positive,key=lambda item:item[2]["owned"]["iou"] or 0)
        def micro(stage):
            tp,fp,fn = (sum(r[stage][key] for _,_,r in values) for key in ("tp","fp","fn"))
            return dict(precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),iou=ratio(tp,tp+fp+fn))
        negatives = {pose:r["no_bow_whole_native_visible_owned_px"] for _,pose,r in values if not r["objects"]}
        report["summary"][arm]=dict(worst_owned_iou=dict(id=worst[0],pose=worst[1],value=worst[2]["owned"]["iou"]),
            below_90_iou=[dict(id=i,pose=p) for i,p,r in positive if (r["owned"]["iou"] or 0)<.9],
            owned_iou_at_least_90=sum((r["owned"]["iou"] or 0)>=.9 for _,_,r in positive),
            scored_positive_cases=len(positive),no_bow_false_px=negatives,
            raw_micro=micro("raw"),owned_micro=micro("owned"),
            total_runtime_ms=sum(r["runtime_ms"] for _,_,r in values),
            peak_allocated_bytes=max(r["gpu"]["peak_allocated_bytes"] for _,_,r in values),
            peak_reserved_bytes=max(r["gpu"]["peak_reserved_bytes"] for _,_,r in values),
            unsupported_rendered_cases=len(values))
    frozen = PILOT.parent/"final_quality"
    report["provenance"] = {
        "base_checkpoint":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        "frozen_photo_sha256":sha(frozen/"Final_composite.png"),
        "frozen_raw_sam_sha256":sha(frozen/"frozen_P2_raw_accessory.png"),
        "inference_uses_annotations":False,"diffusion_runs":0,
        "method_sha256":{path.name:sha(path) for path in (
            Path(__file__),Path(__file__).with_name("validate_v13_3_13_final_transforms.py"),
            Path(__file__).with_name("benchmark_v13_3_13_final_transform_stabilization.py"))}
    }
    write(OUT/"authoritative_metrics.json",report)
    write_report(OUT/"PILOT_RESULTS.md",report,rows)
    archive=PILOT/"V13_3_13_MULTI_IMAGE_PILOT_EVIDENCE.zip"
    files={f"results/{p.relative_to(OUT).as_posix()}":p for p in OUT.rglob("*")
           if p.is_file() and p.name!="source_cache.npz"}
    files.update({f"annotation_review/{p.name}":p for p in REVIEW.iterdir() if p.is_file()})
    files["pilot_approval.json"]=PILOT/"pilot_approval.json"
    files["pilot_manifest.json"]=PILOT/"pilot_manifest.json"
    files["PILOT_CORRECTION_REVIEW.md"]=PILOT/"PILOT_CORRECTION_REVIEW.md"
    files.update({f"logs/{p.name}":p for p in PILOT.glob("pilot_*.log") if p.name!="pilot_score.log"})
    files.update({f"reproduction/{name}":Path(__file__).with_name(name) for name in (
        "run_v13_3_13_multi_image_pilot.py","prepare_v13_3_13_pilot_corrections.py",
        "validate_v13_3_13_final_transforms.py","benchmark_v13_3_13_final_transform_stabilization.py")})
    hashes={name:sha(path) for name,path in files.items()}
    temporary=archive.with_suffix(".tmp")
    with ZipFile(temporary,"w",compression=ZIP_DEFLATED) as zipfile:
        for name,path in files.items():
            zipfile.write(path,name)
        zipfile.writestr("sha256_manifest.json",json.dumps(hashes,indent=2))
    with ZipFile(temporary) as zipfile:
        assert zipfile.testzip() is None
        assert all(hashlib.sha256(zipfile.read(name)).hexdigest()==value for name,value in hashes.items())
    temporary.replace(archive)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("cache","infer","score"))
    args=parser.parse_args()
    try:
        approval=approve_record()
        rows=sources()
        {"cache":cache_stage,"infer":infer_stage,"score":score_stage}[args.stage](rows,approval)
    except (ValueError,FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    main()
