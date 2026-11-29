"""Isolated model comparisons. One model is loaded per process."""
import argparse
import sys
import time

import cv2
import numpy as np
import psutil

import reassess_v13_3_13_accessory_architecture as diag
import run_v13_3_13_multi_image_pilot as pilot
from benchmark_v13_3_13_localized_accessory import SETUP, fixture_cases

OUT=pilot.PILOT/"alternative_models"
PROMPTS=("hair bow","hair ribbon","hair tie","hair scrunchie","hair accessory")


def load_engine(name, torch):
    if name in ("tiny","small"):
        sys.path[:0]=[str(SETUP/"sam2"),str(SETUP/"deps")]
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        small=name=="small"
        weights=OUT/"downloads"/"small"/"model.pt" if small else SETUP/"sam2.1_hiera_tiny.pt"
        config="s" if small else "t"
        engine=SAM2ImagePredictor(build_sam2(f"configs/sam2.1/sam2.1_hiera_{config}.yaml",
            str(weights),device="cuda",apply_postprocessing=False))
        return engine,None,weights

    folder=OUT/"downloads"/name
    if name=="dino":
        from transformers import BertTokenizer, GroundingDinoConfig, GroundingDinoForObjectDetection
        from transformers import GroundingDinoImageProcessor, GroundingDinoProcessor

        config=pilot.load(folder/"config.json")
        if config["text_config"]=={"model_type":"grounding-dino-text-prenet"}:
            # The pinned checkpoint uses the published BERT-base embedding
            # geometry. Only the obsolete configuration alias is translated.
            config["text_config"]={"model_type":"bert"}
        config["disable_custom_kernels"]=True
        detector_config=GroundingDinoConfig.from_dict(config)
        processor=GroundingDinoProcessor(
            image_processor=GroundingDinoImageProcessor.from_pretrained(str(folder),local_files_only=True),
            tokenizer=BertTokenizer.from_pretrained(str(folder),local_files_only=True))
        model,loading=GroundingDinoForObjectDetection.from_pretrained(
            str(folder),config=detector_config,local_files_only=True,output_loading_info=True)
        pilot.write(OUT/"dino"/"loading_info.json",{
            key:sorted(str(item) for item in value) for key,value in loading.items() if value})
        if loading.get("missing_keys") or loading.get("mismatched_keys"):
            raise ValueError("Grounding DINO weights did not fully load")
    else:
        from transformers import AutoProcessor,SamHQModel
        processor=AutoProcessor.from_pretrained(str(folder),local_files_only=True)
        model=SamHQModel.from_pretrained(str(folder),local_files_only=True)
    return model.to("cuda").eval(),processor,folder/"model.safetensors"


def segment(name,model,processor,source,row,torch):
    x,y,r,b=row["crop"]
    crop=np.ascontiguousarray(source[y:b,x:r])
    xy=diag.source_to_crop(row["positives"],row["crop"])
    x0,y0,x1,y1=row["box"]
    box=diag.source_to_crop([(x0,y0),(x1,y1)],row["crop"]).reshape(-1)
    with torch.inference_mode():
        if name in ("tiny","small"):
            with torch.autocast("cuda",dtype=torch.bfloat16):
                model.set_image(crop)
                masks,scores,_=model.predict(point_coords=xy,point_labels=np.ones(len(xy),np.int32),
                        box=box,multimask_output=True)
        else:
            batch=processor(images=crop,input_points=[[xy.tolist()]],input_labels=[[[1]*len(xy)]],
                            input_boxes=[[box.tolist()]],return_tensors="pt").to("cuda")
            original=batch.pop("original_sizes")
            resized=batch.pop("reshaped_input_sizes")
            with torch.autocast("cuda",dtype=torch.bfloat16):
                prediction=model(**batch,multimask_output=True)
            masks=np.asarray(processor.post_process_masks(prediction.pred_masks.float().cpu(),
                        original.cpu(),resized.cpu())[0][0])
            scores=prediction.iou_scores[0,0].float().cpu().numpy()
    return [diag.lift(mask,row["crop"],source.shape[:2]) for mask in masks],scores


def memory(torch,process):
    a=pilot.cuda_report(torch)
    mem=process.memory_info()
    a["process_rss_bytes"]=mem.rss
    a["process_peak_rss_bytes"]=getattr(mem,"peak_wset",None)
    return a


def capability(name,model,processor,torch,process,rows):
    for ident,row,pose,path in pilot.cases(rows):
        source=diag.verify_cache(ident,row,pose,path)["source"]
        labels=diag.reference(ident,pose)
        valid=pilot.geometry(np.ones(tuple(row["size"][::-1]),bool),pose)
        records=diag.oracle_rows(labels,valid)
        allowed=labels["scored"]&valid
        raw=np.zeros_like(valid)
        masks={}
        info=[]
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        for region,reference in records:
            decoded,scores=segment(name,model,processor,source,region,torch)
            chosen=int(np.argmax(scores))
            mask=decoded[chosen]&valid
            masks[region["object"]]=mask
            raw|=mask
            info.append({**region,"score":float(scores[chosen]),"selected":chosen,
                "raw":pilot.metrics(mask,reference,allowed),
                "best_of_options_iou":max(pilot.metrics(m,reference,allowed)["iou"] or 0 for m in decoded)})
        readings=memory(torch,process)
        elapsed=(time.perf_counter()-start)*1000
        truth=np.logical_or.reduce([target for _,target in records]) if records else np.zeros_like(valid)
        tail=pilot.metrics(raw,labels["part_tails"],allowed)["recall"] if "part_tails" in labels else None
        target=OUT/name/ident/pose
        target.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(target/"masks.npz",raw=raw,**masks)
        pilot.write(target/"metrics.json",dict(raw=pilot.metrics(raw,truth,allowed),tail_recall=tail,
            objects=info,runtime_ms=elapsed,gpu=readings,prompted_objects=len(info)))
        diag.overlays(target,source,labels,{"owned":raw},{"regions":info},"raw")
        print(name,ident,pose,flush=True)


def detect(model,processor,source,valid,torch):
    vx,vy,vr,vb=diag.bbox(valid)
    rgb=np.ascontiguousarray(source[vy:vb,vx:vr])
    batch=processor(images=rgb,text=". ".join(PROMPTS)+".",return_tensors="pt").to("cuda")
    with torch.inference_mode():
        output=model(**batch)
    found=processor.post_process_grounded_object_detection(output,input_ids=batch["input_ids"],
                threshold=.25,text_threshold=.25,target_sizes=[rgb.shape[:2]])[0]
    boxes=found["boxes"].float().cpu().numpy()
    scores=found["scores"].float().cpu().numpy()
    if not len(boxes):
        return []
    clipped=np.clip(boxes,[0,0,0,0],[rgb.shape[1],rgb.shape[0],rgb.shape[1],rgb.shape[0]])
    indices=cv2.dnn.NMSBoxes(np.column_stack((clipped[:,:2],clipped[:,2:]-clipped[:,:2])).tolist(),
                              scores.tolist(),.25,.5)
    return [{"box":(clipped[i]+[vx,vy,vx,vy]).tolist(),"confidence":float(scores[i]),
        "text":found["text_labels"][i]} for i in np.asarray(indices).ravel()]


def semantic(model,processor,torch,process,rows):
    for ident,row,pose,path in pilot.cases(rows):
        cache=diag.verify_cache(ident,row,pose,path)
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        detections=detect(model,processor,cache["source"],cache["valid_domain"],torch)
        gpu=memory(torch,process)
        pilot.write(OUT/"dino"/ident/pose/"detections.json",dict(detections=detections,gpu=gpu,
                    runtime_ms=(time.perf_counter()-start)*1000))
        print("dino",ident,pose,flush=True)
    for fixture in fixture_cases():
        if not fixture.name.startswith("neg_"):
            continue
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        detections=detect(model,processor,fixture.rgb,np.ones(fixture.rgb.shape[:2],bool),torch)
        gpu=memory(torch,process)
        pilot.write(OUT/"dino"/"lookalikes"/f"{fixture.name}.json",dict(detections=detections,gpu=gpu,
                    runtime_ms=(time.perf_counter()-start)*1000))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",choices=("tiny","small","hq","dino"))
    name=parser.parse_args().model
    pilot.approve_record()
    rows=pilot.sources()
    import torch
    process=psutil.Process()
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats()
    before=memory(torch,process)
    tick=time.perf_counter()
    model,processor,weights=load_engine(name,torch)
    after=memory(torch,process)
    elapsed=(time.perf_counter()-tick)*1000
    pilot.write(OUT/name/"model.json",dict(model=name,load_ms=elapsed,before=before,after=after,
        bytes=weights.stat().st_size,checkpoint_sha256=pilot.sha(weights),
        torch_version=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name()))
    if name=="tiny":
        assert pilot.sha(weights)==pilot.load(pilot.OUT/"model.json")["checkpoint_sha256"]
    if name=="dino":
        semantic(model,processor,torch,process,rows)
    else:
        capability(name,model,processor,torch,process,rows)


if __name__=="__main__":
    main()
