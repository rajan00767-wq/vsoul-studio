"""Non-degenerate wider-context control when proposal expansion leaves the ROI unchanged."""
import json
import time

import numpy as np

from benchmark_v13_3_13_final_transform_stabilization import Experiment, bbox, decode, overlap
from benchmark_v13_3_13_localized_accessory import load_model
from diagnose_v13_3_13_quality_ceiling import read, save
from validate_v13_3_13_final_transforms import CASES, transform


def main():
    root = Experiment.target
    report = json.loads((root/"metrics.json").read_text())
    cases = report["cases"]["suite_b_end_to_end"]
    frozen = read(root.parent/"Final_accessory.png") > 0
    torch,predictor,_ = load_model("cuda")
    outcomes = {}
    for name,kind,params in CASES:
        if kind not in ("mirror","trans_25x_20y"):
            continue
        path = root/"suite_b_end_to_end"/name
        valid = read(path/"valid.png") > 0
        cache = {"source":read(path/"source.png"), "valid_domain":valid}
        vx,vy,vr,vb = bbox(valid)
        margin = round(valid.shape[1]/20)
        mask = np.zeros_like(valid)
        bounds = []
        start = time.perf_counter()
        for plan in cases[name]["experiment"]["plans"]:
            x,y,r,b = plan["crop"]
            wider = max(vx,x-margin),max(vy,y-margin),min(vr,r+margin),min(vb,b+margin)
            assert wider != tuple(plan["crop"])
            bounds.append(wider)
            mask |= decode(cache,wider,plan["baseline_box"],plan["historical_positives"],torch,predictor)
        runtime = (time.perf_counter()-start)*1000
        reference = transform(frozen,kind,params)
        baseline = read(path/"raw_sam.png") > 0
        outcomes[name] = dict(crops=bounds, margin_px=margin, runtime_ms=runtime,
            raw=overlap(mask,reference), control_raw=overlap(baseline,reference),
            changed_px=int((mask ^ baseline).sum()))
        save("wider_context_raw_control",mask,directory=path)
    (root/"wider_context_control.json").write_text(json.dumps(outcomes,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
