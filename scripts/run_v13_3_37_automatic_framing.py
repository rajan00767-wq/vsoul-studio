"""Cached automatic framing and optional exposure experiments for V13.3.37."""
import json
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from run_v13_3_36_cached_diagnostics import panel
from run_v13_3_37_framing import DEST, digest
from school_id_adaptive_framing import SchoolFrame, adaptive_plan, inspect_face, save_preview
from v13_3_25_batch import face_provider
from v13_3_26_delivery import composite, normalized_alpha, render_passport
from v13_3_27_edges import decontaminate


def automatic_candidate(alpha, face, source_size, profile):
    baseline = adaptive_plan(alpha, face, source_size, profile, context_reviewed=True)
    if baseline["status"] == "framing_pass":
        return baseline, {"route": "existing_automatic"}
    reasons = set(baseline.get("reasons", ()))
    if not reasons or not reasons <= {"head_envelope_reaches_input_edge", "incompatible_headroom_or_centering"}:
        return baseline, {"route": "review_required"}
    landmarks = np.asarray(face.landmarks)
    if landmarks.shape != (5, 2) or not np.isfinite(landmarks).all():
        return baseline, {"route": "review_required", "reason": "unreliable_landmarks"}
    eyes_y = float(landmarks[:2, 1].mean())
    mouth_y = float(landmarks[3:, 1].max())
    face_height = float(face.box[3])
    if not eyes_y < landmarks[2, 1] < mouth_y < face.box[1] + face_height:
        return baseline, {"route": "review_required", "reason": "landmark_order_uncertain"}
    old_stop = baseline["head_envelope"][3]
    stop = min(int(np.ceil(mouth_y + .08 * face_height)), int(face.box[1] + face_height), old_stop)
    if stop <= mouth_y:
        return baseline, {"route": "review_required", "reason": "no_supported_head_boundary"}
    candidate = adaptive_plan(alpha, face, source_size, profile, context_reviewed=True,
                              reviewed_head_bottom=stop)
    if candidate["status"] != "framing_pass":
        return baseline, {"route": "review_required", "estimated_head_stop": stop,
                          "trial_reasons": candidate.get("reasons", [])}
    left, _, right, bottom = candidate["crop_box"]
    matte = normalized_alpha(alpha)
    band = matte[:old_stop] >= .35
    # Recover only if the crop discards no meaningful side support in the original head band.
    if band[:, :left].any() or band[:, right:].any() or bottom < old_stop:
        return baseline, {"route": "review_required", "reason": "head_band_support_would_be_cut",
                          "estimated_head_stop": stop}
    return candidate, {"route": "experimental_landmark_fallback", "estimated_head_stop": stop}


def mild_exposure(rgb):
    """Apply a shared per-pixel RGB gain, tapered on highlights."""
    values = np.asarray(rgb, dtype=np.float32)
    luminance = cv2.cvtColor(values, cv2.COLOR_RGB2GRAY)
    gain = 1 + .16 * np.maximum(0, 1 - luminance / 220)
    maximum = values.max(axis=2)
    gain = np.minimum(gain, 255 / np.maximum(maximum, 1))
    return np.rint(values * gain[..., None]).astype(np.uint8)


def run():
    started = perf_counter()
    output = DEST / "automatic_framing"
    output.mkdir(exist_ok=True)
    detector = face_provider()
    profile = SchoolFrame()
    results = {}
    for name in ("78990", "68226", "75260"):
        case = f"student_{name}"
        root = DEST / "fresh_finishing" / case
        raw_path = DEST / f"qwen_badge_free_{case}_a_corrected.png"
        review = json.loads((DEST / f"{case}_policy_review.json").read_bytes())
        with Image.open(raw_path) as photo:
            rgb = np.asarray(photo.convert("RGB"))
        with Image.open(root / "alpha.png") as mask:
            alpha = np.asarray(mask, dtype=np.uint16)
        face = inspect_face(detector, rgb)
        master = Image.open(root / "white_master.png").convert("RGB")
        before = adaptive_plan(alpha, face, review["source_size"], profile, context_reviewed=True)
        plan, route = automatic_candidate(alpha, face, review["source_size"], profile)
        receipt_path = root / "adaptive_replay_receipt.json"
        if not receipt_path.is_file():
            receipt_path = root / "receipt.json"
        prior = json.loads(receipt_path.read_bytes())
        final = Image.open(DEST / prior["previews"]["white"]).convert("RGB")
        baseline = master.copy()
        if before.get("crop_box"):
            baseline = render_passport(master, before["crop_box"], size=profile.size)
        comparison = [("Existing plan / master if held", baseline), ("Existing review preview", final)]
        candidate = None
        if plan["status"] == "framing_pass":
            candidate = save_preview(master, plan, "white", profile, output / case, f"{name}.png")
            comparison.append(("Coordinate-free trial", Image.open(candidate).convert("RGB")))
        sheet = []
        for tag, image in comparison:
            image = image.copy()
            image.thumbnail((288, 360))
            tile = Image.new("RGB", (288, 360), "#eeeeee")
            tile.paste(image, ((288 - image.width) // 2, (360 - image.height) // 2))
            sheet.append((tag, tile))
        panel(DEST / f"{case}_automatic_framing_comparison.png", sheet)
        results[case] = {"baseline": before, "trial": plan, "route": route,
                         "existing_crop": prior["framing"]["crop_box"],
                         "raw_sha256": digest(raw_path), "alpha_sha256": digest(root / "alpha.png")}
        if name == "68226":
            foreground, _ = decontaminate(rgb, alpha)
            lifted = mild_exposure(foreground)
            box = prior["framing"]["crop_box"]
            corrected = render_passport(composite(lifted, alpha, "white"), box, size=profile.size)
            corrected.save(output / "68226_exposure_optional.png", dpi=(240, 240))
            panel(DEST / "student_68226_exposure_comparison.png",
                  [("Existing finishing", final), ("Optional mild exposure", corrected)])
            x, y, w, h = (int(v) for v in face.box)
            patch = np.s_[y:y + h, x:x + w]
            results[case]["exposure"] = {"face_box_median_luminance_before": float(np.median(cv2.cvtColor(foreground, cv2.COLOR_RGB2GRAY)[patch])),
                "face_box_median_luminance_after": float(np.median(cv2.cvtColor(lifted, cv2.COLOR_RGB2GRAY)[patch])),
                "alpha_and_geometry_unchanged": True, "automatic_use": False}
    (DEST / "automatic_framing_metrics.json").write_text(json.dumps(
        {"cases": results, "cpu_seconds": perf_counter() - started, "gpu_inference": False}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run()
