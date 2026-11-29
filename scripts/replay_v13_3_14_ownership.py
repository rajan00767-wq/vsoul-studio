"""Replay one saved, non-frozen job through both compositors without diffusion."""
import argparse
import json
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
    args=parser.parse_args()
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
    source_earring=layer["earring_mask"].astype(bool)
    output["source_earring_evidence"]=dict(legacy_candidate_px=int(source_earring.sum()),
        bisenet_earring_overlap_px=int((source_earring&(parsed["bisenet_parsing"]==9)).sum()),
        bisenet_ear_overlap_px=int((source_earring&np.isin(parsed["bisenet_parsing"],(7,8))).sum()))
    composite={}
    alphas={}
    for name,experimental in (("before",False),("warm_before",False),("after",True)):
        path=args.output/name
        path.mkdir(parents=True,exist_ok=True)
        local=dict(layer)
        if experimental:
            local["v13_3_14_source_labels"]=(parsed["schp_labels"],parsed["bisenet_parsing"])
        config=UniformSwapConfig(output_resolution=source.size,background_color=bg,
                                 v13_3_14_ownership=experimental)
        start=time.perf_counter()
        result=uniform_compositor.composite(raw,source,local,{},config,job_id=cache_key,debug_dir=path)
        milliseconds=(time.perf_counter()-start)*1000
        composed=np.asarray(result["composite_img"])
        composite[name]=composed
        alphas[name]=result["assembled_fg_alpha"]
        report=validator.validate_candidate(composed,original,identity_layer=local,
            uniform_reference=uniform,background_rgb=bg,job_id=f"{cache_key}_{name}")
        validator.save_validation_json(report,path/"quality.json")
        output[name]=dict(composite_ms_includes_model_startup=name=="before",composite_ms=milliseconds,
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
    (args.output/"metrics.json").write_text(json.dumps(output,indent=2),encoding="utf-8")
    print(json.dumps(output,indent=2))


if __name__=="__main__":
    main()
