"""Replay one saved, non-frozen job through both compositors without diffusion."""
import argparse
import json
import hashlib
import subprocess
from pathlib import Path
import time

import build_v13_3_13_evidence  # installs the local offline Transformers guard
import numpy as np
from PIL import Image

from pipelines.uniform_swap.compositor import uniform_compositor
from pipelines.uniform_swap.config import UniformSwapConfig
from pipelines.uniform_swap.identity_extractor import identity_extractor
from pipelines.uniform_swap.quality_validator import QualityValidator
from pipelines.uniform_swap.semantic_parser import semantic_parser


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saved",type=Path,required=True)
    parser.add_argument("--job",required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--foreground", action="store_true", help="Also replay V13.3.15 with layer exports")
    parser.set_defaults(foreground=True)
    args=parser.parse_args()
    revision = subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip()

    def tracked_diff():
        return subprocess.check_output(["git","diff","HEAD","--","pipelines/uniform_swap",
                                        "scripts/replay_v13_3_15_foreground.py"])

    if tracked_diff():
        raise RuntimeError("Commit the replay code before recording evidence")

    def image(label):
        with Image.open(args.saved/f"{args.job}_{label}.png") as opened:
            return opened.convert("RGB")
    source=image("02_normalized_source")
    raw=image("raw_candidate_resized").resize(source.size, Image.Resampling.LANCZOS)
    uniform=image("09_qwen_image2")
    original=np.asarray(source)
    bg=tuple(np.asarray(image("final_composite"))[0,0].tolist())
    cache_key="offline_v13_3_14_candidate"
    parsed=semantic_parser.parse_source(original,job_id=cache_key+"_src")
    layer=identity_extractor.extract(original,parse_data={**parsed,
        "experimental_scalar_crown_vibrancy":True},job_id=cache_key,save_debug=False)
    validator=QualityValidator()
    output={}
    if args.foreground:
        args.output.mkdir(parents=True,exist_ok=True)
        source.save(args.output/"source.png")
        raw.save(args.output/"generated_candidate.png")
        np.savez_compressed(args.output/"source_parsing.npz",
                            schp=parsed["schp_labels"], bisenet=parsed["bisenet_parsing"],
                            matte=parsed["birefnet_alpha"])
        def save_mask(name, mask):
            Image.fromarray(mask.astype(np.uint8)*255).save(args.output/f"{name}.png")
        save_mask("earring_candidates", layer["earring_mask"])
        save_mask("source_accessory_candidates", layer["original_accessory_mask"])
    source_earring=layer["earring_mask"].astype(bool)
    output["source_earring_evidence"]=dict(legacy_candidate_px=int(source_earring.sum()),
        bisenet_earring_overlap_px=int((source_earring&(parsed["bisenet_parsing"]==9)).sum()),
        bisenet_ear_overlap_px=int((source_earring&np.isin(parsed["bisenet_parsing"],(7,8))).sum()))
    composite={}
    alphas={}
    arms = (("before",False),("warm_before",False),("after",True))
    if args.foreground:
        arms += (("foreground",True),)
    for name,experimental in arms:
        path=args.output/name
        path.mkdir(parents=True,exist_ok=True)
        local=dict(layer)
        local["accessory_validation_debug"] = {}
        if experimental:
            local["v13_3_14_source_labels"]=(parsed["schp_labels"],parsed["bisenet_parsing"])
        config=UniformSwapConfig(output_resolution=source.size,background_color=bg,
                                 v13_3_14_ownership=experimental and name!="foreground",
                                 v13_3_15_foreground=name=="foreground")
        start=time.perf_counter()
        result=uniform_compositor.composite(raw,source,local,{},config,job_id=cache_key,debug_dir=path)
        milliseconds=(time.perf_counter()-start)*1000
        composed=np.asarray(result["composite_img"])
        composite[name]=composed
        alphas[name]=result["assembled_fg_alpha"]
        report=validator.validate_candidate(composed,original,identity_layer=local,
            uniform_reference=uniform,background_rgb=bg,job_id=f"{cache_key}_{name}")
        validator.save_validation_json(report,path/"quality.json")
        for label, mask in local["accessory_validation_debug"].items():
            Image.fromarray(mask.astype(np.uint8)*255).save(path/f"{label}.png")
        output[name]=dict(composite_ms_includes_model_startup=name=="before",composite_ms=milliseconds,
            flags=dict(v13_3_14_ownership=config.v13_3_14_ownership, v13_3_15_foreground=config.v13_3_15_foreground),
            actions=result["actions"],defects=report["defects"],passed=report["passed"],
            unresolved_source_garment_px=result["unresolved_source_garment_px"],
            similarity=report.get("similarity"),
            neckline_gap_px=report["checks"]["neck_collar_grey_gap"]["score"],
            alpha_hole=report["checks"]["foreground_alpha_hole"]["status"])
    difference=np.abs(composite["after"].astype(np.int16)-composite["before"].astype(np.int16))
    output["warm_baseline_same_pixels"]=bool(np.array_equal(composite["before"],composite["warm_before"]))
    output["alpha_changed_px"]=int((alphas["after"]!=alphas["before"]).sum())
    output["rgb_changed_px"]=int((difference.max(axis=2)>0).sum())
    output["authentic_face_changed_px"]=int(((difference.max(axis=2)>0)&layer["original_face_mask"]).sum())
    output["archived_before_difference_px"]=int((np.asarray(image("final_composite"))!=composite["before"]).any(axis=2).sum())
    output["raw_source"]="existing saved candidate; no new diffusion"
    if args.foreground:
        delta = np.abs(composite["foreground"].astype(np.int16)-composite["after"].astype(np.int16))
        changed = delta.max(axis=2)>0
        import cv2
        face_interior = cv2.erode(layer["original_face_mask"].astype(np.uint8),
                                  np.ones((5, 5), np.uint8)) > 0
        output["foreground"].update(rgb_changed_vs_v13_3_14_px=int(changed.sum()),
            face_changed_vs_v13_3_14_px=int((changed & layer["original_face_mask"]).sum()),
            face_interior_changed_vs_v13_3_14_px=int((changed & face_interior).sum()))
        Image.fromarray(np.clip(delta*4,0,255).astype(np.uint8)).save(args.output/"rgb_difference_x4.png")
        if revision != subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip() or tracked_diff():
            raise RuntimeError("Replay code changed during the run")
        output["revision"] = revision
        output["tracked_replay_files_clean"] = True
        def sha256(path):
            return hashlib.sha256(path.read_bytes()).hexdigest()
        output["sha256"] = {str(path.relative_to(args.output)).replace(chr(92),"/"):sha256(path)
                            for path in sorted(args.output.rglob("*")) if path.is_file()
                            and path.name not in ("metrics.json","replay.log")}
        output["archived_input_sha256"] = {label:sha256(args.saved/f"{args.job}_{label}.png")
                                           for label in ("02_normalized_source","raw_candidate_resized",
                                                         "final_composite","09_qwen_image2")}
    (args.output/"metrics.json").write_text(json.dumps(output,indent=2),encoding="utf-8")
    print(json.dumps(output,indent=2))


if __name__=="__main__":
    main()
