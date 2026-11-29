"""Export the archived generation control and summarize any bounded trials."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    saved = Path("outputs/debug_phases")
    archived = "qwen_uniform_65f1b367"
    v315 = Path("outputs/production_acceptance/v13_3_15/3ae415e")
    shape_control = Path("outputs/production_acceptance/v13_3_16/bf40d8e")
    a = args.output / "A"
    a.mkdir(parents=True, exist_ok=True)

    def load(label):
        return Image.open(saved / f"{archived}_{label}.png").convert("RGB")

    for name, label in {
        "01_original_source": "02_normalized_source", "02_target_uniform": "11_qwen_image_2_actual",
        "03_qwen_conditioning_input": "10_qwen_image_1_actual", "04_hard_protection_mask": "13_hard_protection_mask_actual",
        "06_editable_region": "12_edit_mask_actual", "07_latent_protection_mask": "14_latent_keep_mask",
        "08_raw_qwen_output": "raw_vae_decoder_native", "10_final_composite": "final_composite",
    }.items():
        load(label).save(a / f"{name}.png")
    source = load("02_normalized_source")
    raw = load("raw_vae_decoder_native")
    final = load("final_composite")
    trace = json.loads((saved / f"{archived}_21_pipeline_execution_trace.json").read_text())
    (a / "performance.json").write_text(json.dumps({
        "kind": "historical_trace", "peak_vram_mb_trace": trace.get("peak_vram_mb"),
        "stages": [s for s in trace["stages"] if "diffusion" in s["stage"]],
    }, indent=2))
    geometry = np.load(v315 / "foreground/registration_and_parsing.npz")
    x, y, fw, fh = geometry["source_geometry"]
    face = np.asarray(Image.open(v315 / "foreground/source_face.png")) > 0
    hair = np.asarray(Image.open(v315 / "foreground/source_hair.png")) > 0
    neck = np.asarray(Image.open(shape_control / "09_source_skin_visibility.png")) > 0

    def audit(folder, generated, compared):
        aligned = generated if generated.size == source.size else generated.resize(source.size, Image.Resampling.LANCZOS)
        difference = np.abs(np.asarray(aligned, np.int16) - np.asarray(source, np.int16))
        metrics_path = folder / "metrics.json"
        output = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
        output["comparison_raw_rgb_mae"] = {key: float(difference[region].mean())
                                            for key, region in (("face", face), ("hair", hair), ("visible_neck", neck))}
        output["comparison_resized_raw"] = generated.size != source.size
        output["raw_sha256"] = hashlib.sha256((folder / "08_raw_qwen_output.png").read_bytes()).hexdigest()
        for name, box in {"11_neck_collar_comparison": (x-fw*.76, y-fh*.18, x+fw*.76, y+fh*.88),
                          "12_face_hair_comparison": (x-fw, y-fh*1.18, x+fw, y+fh*.12)}.items():
            box = tuple(round(v) for v in box)
            w, h = box[2]-box[0], box[3]-box[1]
            sheet = Image.new("RGB", (w*len(compared), h+22), "white")
            draw = ImageDraw.Draw(sheet)
            for i, (label, frame) in enumerate(compared):
                if frame.size != source.size:
                    frame = frame.resize(source.size, Image.Resampling.LANCZOS)
                sheet.paste(frame.crop(box), (i*w, 22))
                draw.text((i*w+4, 4), label, fill="black")
            sheet.save(folder / f"{name}.png")
        metrics_path.write_text(json.dumps(output, indent=2))

    audit(a, raw, [("Source", source), ("Archived raw", raw), ("Archived composite", final)])
    for case in ("B", "B_retry", "C", "D"):
        folder = args.output / case
        if not (folder / "completion.json").exists():
            continue
        completion = json.loads((folder / "completion.json").read_text())
        profile = folder / "performance.jsonl"
        stages = [json.loads(line) for line in profile.read_text().splitlines()] if profile.exists() else []
        samples = folder / "gpu_samples.csv"
        samples_mib = [int(row.split(",")[1]) for row in samples.read_text().splitlines()
                       if len(row.split(",")) == 3 and row.split(",")[1].strip().isdigit()] if samples.exists() else []
        work = {}
        for phase in ("block_upload", "block_forward_submit", "block_forward_wait", "block_download", "protection_submit"):
            times = [event["seconds"] for event in stages if event["phase"].startswith(phase + "_")]
            work[phase] = {"samples": len(times), "seconds": sum(times)}
        (folder / "performance.json").write_text(json.dumps({
            "completion": completion, "stages": stages, "stage_totals": work,
            "device_sample_peak_mib": max(samples_mib, default=None),
            "process_peak_samples_mib": {
                key: max((event.get(key, 0) for event in stages), default=None)
                for key in ("peak_allocated_mib", "peak_reserved_mib", "process_rss_mib")
            },
        }, indent=2))
        raw_path = folder / "08_raw_qwen_output.png"
        if raw_path.exists():
            candidate = Image.open(raw_path).convert("RGB")
            compared = [("Source", source), ("Archived raw A", raw)]
            hard = args.output / "B_retry/08_raw_qwen_output.png"
            if case == "C" and hard.exists():
                compared.append(("Hard raw B", Image.open(hard).convert("RGB")))
            compared.append((f"Trial {case} raw", candidate))
            audit(folder, candidate, compared)


if __name__ == "__main__":
    main()
