"""Assemble side-by-side photographic comparisons and exact generation measurements."""
import json

from PIL import Image, ImageOps

from prepare_v13_3_36_reference import DEST, EVIDENCE, digest
from run_v13_3_36_cached_diagnostics import compare_face, panel, read
from v13_3_25_batch import face_provider

BASELINE = EVIDENCE / "v13_3_35"
REGIONS = {
    "earrings": {"hair_and_earrings": (.28, .07, .75, .64), "collar_shoulders": (.12, .45, .89, .73),
                 "pocket_placket": (.43, .60, .80, .98)},
    "braids": {"hair_and_ties": (.20, .06, .84, .96), "collar_shoulders": (.08, .46, .93, .76),
               "pocket_placket": (.45, .63, .85, .98)},
    "boy": {"hair": (.23, .02, .77, .43), "collar_shoulders": (.09, .61, .91, .99),
            "pocket_placket": (.43, .77, .88, .99)},
}


def prepare():
    face = face_provider()
    collection = {}
    for case, regions in REGIONS.items():
        name = f"qwen_badge_free_{case}_a"
        raw = DEST / f"{name}_corrected.png"
        if not (DEST / f"wfp_{case}_events.json").is_file() or not raw.is_file():
            continue
        original = BASELINE / f"{name}_original.png"
        fresh_original = DEST / f"{name}_original.png"
        assert digest(original) == digest(fresh_original)
        prior = BASELINE / f"{name}_corrected.png"
        labels = ("Source", "V13.3.35", "V13.3.36")
        paths = (original, prior, raw)
        images = [Image.open(path).convert("RGB") for path in paths]
        panel(DEST / f"{case}_fresh_raw_comparison.png", [
            (label, ImageOps.pad(image, (336, 370), color="#eeeeee")) for label, image in zip(labels, images)])
        faces, contrast = compare_face([read(path) for path in paths], face)
        panel(DEST / f"{case}_fresh_face_comparison.png",
              list(zip(labels, [Image.fromarray(pixels) for pixels in faces])))
        for region, bounds in regions.items():
            tiles = []
            for label, image in zip(labels, images):
                box = tuple(round(p * dim) for p, dim in zip(bounds, image.size * 2))
                tiles.append((label, ImageOps.pad(image.crop(box), (250, 240), color="#eeeeee")))
            panel(DEST / f"{case}_fresh_{region}_comparison.png", tiles)
        old = json.loads((BASELINE / f"{name}_result.json").read_bytes())
        new = json.loads((DEST / f"{name}_result.json").read_bytes())
        claim = json.loads((DEST / f"{name}_claim.json").read_bytes())
        previous_claim = json.loads((BASELINE / f"{name}_claim.json").read_bytes())
        matched_claim = {key: claim[key] == previous_claim[key]
                         for key in ("seed", "steps", "prompt", "adapter", "true_cfg_scale", "size", "source_size")}
        runtime_probe = json.loads((DEST / f"wfp_{case}_winsock.json").read_bytes())
        events = json.loads((DEST / f"wfp_{case}_events.json").read_bytes())
        assert all(matched_claim.values()) and old["resolution_audit"] == new["resolution_audit"]
        assert runtime_probe["pid"] == new["pid"] and runtime_probe["winsock_code"] == 10013
        assert any(event["event_id"] == 5157 and event["process_id"] == new["pid"] for event in events)
        collection[case] = {
            "prior_sface": old["sface_diagnostic"], "sface": new["sface_diagnostic"],
            "aligned_cheek_contrast": dict(zip(labels, contrast)), "matched_claim": matched_claim,
            "raw_sha256": digest(raw), "measurements": new,
        }
    (DEST / "fresh_metrics.json").write_text(json.dumps(collection, indent=2), encoding="utf-8")


if __name__ == "__main__":
    prepare()
