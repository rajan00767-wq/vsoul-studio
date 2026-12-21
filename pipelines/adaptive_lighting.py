"""Opt-in, private photographic lighting assessment and bounded correction."""

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image, ImageOps

from pipelines import v13_3_44_finishing as finishing
from pipelines.texture_clipping import assess_region_detail, region_genuinely_lost
from scripts.commercial_model_admission import Artifact, checked_file
from scripts.school_id_shadow import lift_face_shadow
from scripts.v13_3_23_face import FaceProvider

_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class LightingResult:
    decision: str
    rgb: np.ndarray
    reason: str
    measurements: dict = field(default_factory=dict)
    applied: bool = False
    review_required: bool = False


def enabled():
    return os.getenv("VSOUL_ADAPTIVE_LIGHTING_ENABLED", "0") == "1"


def _face_provider():
    manifest = json.loads((_ROOT / "config/v13_3_23_face_admission.json").read_bytes())
    return FaceProvider(
        _ROOT / "outputs/production_acceptance/v13_3_23/provisioned",
        {name: Artifact(**item) for name, item in manifest["artifacts"].items()},
    )


def mild_exposure(rgb):
    """Apply the previously qualified shared RGB gain, tapered on highlights."""
    values = np.asarray(rgb, dtype=np.float32)
    luminance = cv2.cvtColor(values, cv2.COLOR_RGB2GRAY)
    gain = 1 + .16 * np.maximum(0, 1 - luminance / 220)
    gain = np.minimum(gain, 255 / np.maximum(values.max(axis=2), 1))
    return np.rint(values * gain[..., None]).astype(np.uint8)


def bright_exposure(rgb):
    """Mirror of mild_exposure for recoverable global overexposure.

    Tapers a bounded, sub-unity gain in only above a mid-high luma floor, so
    midtones/shadows are never darkened -- the inverse of mild_exposure's
    highlight taper, same bounded-conservative shape. Gain is clamped to
    [.90, 1.0]: at most a 10% reduction at full saturation, nothing below
    luma 150. Measured directly (Session 25): on the qualification fixture,
    a 12%+ uniform reduction was enough by itself to drop SFace similarity
    below the 0.95 rollback bound even with zero prior degradation, so 10%
    was chosen as the ceiling with real margin, not 18%. This is a global
    luma attenuation, not a mask-based rewrite, so it cannot invent or
    remove any texture -- it only cannot do anything for a region that has
    no texture left to scale.
    """
    values = np.asarray(rgb, dtype=np.float32)
    luminance = cv2.cvtColor(values, cv2.COLOR_RGB2GRAY)
    gain = 1 - .10 * np.clip((luminance - 150) / 105, 0, 1)
    return np.rint(values * gain[..., None]).astype(np.uint8)


def _cheeks(rgb, landmarks):
    """Sample two inboard cheek patches below the eyes and above the mouth."""
    left, right = sorted(landmarks[:2], key=lambda point: point[0])
    eye = (left + right) / 2
    horizontal = right - left
    vertical = np.array([-horizontal[1], horizontal[0]])
    mouth = landmarks[3:5].mean(axis=0)
    if (mouth - eye) @ vertical < .64 * (horizontal @ horizontal):
        return None
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    noise = np.abs(gray.astype(np.float32) - cv2.medianBlur(gray, 3))
    radius = max(2, int(.13 * np.linalg.norm(horizontal)))
    samples = []
    for side in (-1, 1):
        x, y = np.rint(eye + side * .48 * horizontal + .41 * vertical).astype(int)
        if x-radius < 0 or y-radius < 0 or x+radius >= rgb.shape[1] or y+radius >= rgb.shape[0]:
            return None
        s = np.s_[y-radius:y+radius+1, x-radius:x+radius+1]
        luminance = gray[s]
        chroma = lab[s][..., 1:]
        med_chroma = np.median(chroma, axis=(0, 1))
        coherent = np.linalg.norm(chroma - med_chroma, axis=-1) <= 10
        if np.mean(coherent) < .80:
            return None
        # Coherent samples are evidence of a usable region, not a semantic skin mask.
        luma = luminance[coherent]
        # A flat luma threshold alone cannot tell a genuinely clipped patch
        # from a dark/bright one that still carries recoverable texture at
        # the same luma -- only count a pixel as clipped once denoised
        # structure confirms detail is actually gone (see texture_clipping).
        detail = assess_region_detail(rgb[s], hi_threshold=250, lo_threshold=5)
        lost_frac = 0.0
        if region_genuinely_lost(detail["shadow"]):
            lost_frac += detail["shadow"]["fraction_pct"] / 100.0
        if region_genuinely_lost(detail["highlight"]):
            lost_frac += detail["highlight"]["fraction_pct"] / 100.0
        samples.append({
            "luma": float(np.median(luma)),
            "spread": float(np.percentile(luma, 90) - np.percentile(luma, 10)),
            "chroma": med_chroma.tolist(),
            "clipped": lost_frac,
            "noise_proxy": float(np.sqrt(np.mean(noise[s][coherent] ** 2))),
            "row_delta": float(np.median(luminance[:radius]) - np.median(luminance[-radius:])),
        })
    return samples


def _gap(samples):
    return abs(samples[0]["luma"] - samples[1]["luma"])


def assess(rgb, face, samples, *, workflow, exposure_evidence=None):
    """Select one action. Exposure severity requires corroborating intake evidence."""
    metrics = {"cheeks": samples, "white_balance_applied": False}
    def result(decision, reason):
        return LightingResult(decision, rgb, reason, metrics, review_required=decision in {
            "QWEN_REQUIRED", "REVIEW_REQUIRED", "RECAPTURE_REQUIRED",
        })

    if min(rgb.shape[:2]) < 300 or face.status in {"no_face", "multiple_faces"}:
        return result("RECAPTURE_REQUIRED", "Insufficient resolution or unusable face count")
    if exposure_evidence == "lost_detail":
        return result("RECAPTURE_REQUIRED", "Intake review found missing facial information")
    if face.status != "observed" or samples is None:
        return result("REVIEW_REQUIRED", "Uncertain facial geometry or cheek samples")
    if any(cheek["clipped"] >= .35 for cheek in samples):
        return result("RECAPTURE_REQUIRED", "Extensive cheek clipping obscures source detail")
    gap = metrics["cheek_luma_gap"] = _gap(samples)
    chroma_gap = float(np.linalg.norm(np.subtract(samples[0]["chroma"], samples[1]["chroma"])))
    if chroma_gap > 18 or any(abs(cheek["row_delta"]) > 20 for cheek in samples):
        return result("REVIEW_REQUIRED", "Cheek measurements conflict or cross a hard edge")
    if (exposure_evidence in {"mild", "moderate", "mild_bright", "moderate_bright"}
            and max(cheek["spread"] for cheek in samples) < 4):
        return result("REVIEW_REQUIRED", "Insufficient visible detail for exposure correction")
    if exposure_evidence == "significant" or gap >= 65:
        return result("REVIEW_REQUIRED" if workflow == "quick" else "QWEN_REQUIRED",
                      "Strong lighting defect needs photographic review before any generative edit")
    if gap >= 23:
        if exposure_evidence in {"mild", "moderate", "mild_bright", "moderate_bright"}:
            return result("REVIEW_REQUIRED", "Intake exposure evidence conflicts with asymmetric illumination")
        return result("LOCALIZED_LIGHTING", "Consistent cheek imbalance")
    if exposure_evidence == "moderate":
        if workflow == "quick":
            return result("BOUNDED_EXPOSURE", "Quick preview uses the bounded CPU lift")
        return result("PROTECTED_DPRNET", "Intake confirmed recoverable underexposure")
    if exposure_evidence == "mild":
        return result("BOUNDED_EXPOSURE", "Intake confirmed mild exposure deficit")
    if exposure_evidence in {"mild_bright", "moderate_bright"}:
        # No DPRNet-equivalent protected path for overexposure exists or is
        # being added here -- one bounded CPU attenuation covers both
        # intake severities, same as BOUNDED_EXPOSURE's quick-preview path.
        return result("BOUNDED_BRIGHTNESS", "Intake confirmed recoverable overexposure")
    return result("PRESERVE", "No corroborated lighting defect")


def _protected_dprnet(rgb):
    expected = _ROOT / "outputs/production_acceptance/v13_3_42/model/DPRNet_512.tflite"
    configured = Path(os.getenv("VSOUL_DPRNET_MODEL_PATH", str(expected)))
    if configured.resolve() != expected.resolve():
        raise ValueError("DPRNet path does not match admitted artifact")
    python = _ROOT / ".venv_litert_v13_3_42/Scripts/python.exe"
    if Path(os.getenv("VSOUL_DPRNET_PYTHON", str(python))).resolve() != python.resolve():
        raise ValueError("DPRNet interpreter differs from the reviewed local runtime")
    checked_file(_ROOT, expected.relative_to(_ROOT).as_posix(),
                 "29af2c780093bc12aea9b43005c2780abc14dee6dfdb4e3ebd73479dffa459fd")
    return finishing.enhance_foreground_dprnet_512(
        rgb, np.full(rgb.shape[:2], 65535, dtype=np.uint16), chroma_blend=.15,
    )


def enhance(rgb, *, workflow, exposure_evidence=None, provider=None):
    """Run at most one existing CPU correction. Generative requests remain held."""
    if workflow not in {"quick", "advanced", "auto", "bulk", "uniform"}:
        raise ValueError("Unknown photographic workflow")
    if exposure_evidence not in {
        None, "mild", "moderate", "significant", "lost_detail", "mild_bright", "moderate_bright",
    }:
        raise ValueError("Unknown operator exposure evidence")
    provider = provider or _face_provider()
    face = provider.inspect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    samples = _cheeks(rgb, face.landmarks) if face.status == "observed" else None
    result = assess(rgb, face, samples, workflow=workflow, exposure_evidence=exposure_evidence)
    try:
        if result.decision == "BOUNDED_EXPOSURE":
            candidate = mild_exposure(rgb)
        elif result.decision == "BOUNDED_BRIGHTNESS":
            candidate = bright_exposure(rgb)
        elif result.decision == "LOCALIZED_LIGHTING":
            candidate, detail = lift_face_shadow(rgb, face.box, multiscale=True)
            result.measurements["localized"] = detail
        elif result.decision == "PROTECTED_DPRNET":
            candidate, detail = _protected_dprnet(rgb)
            result.measurements["dprnet"] = detail
            if not detail.get("dprnet_executed"):
                raise ValueError("Protected DPRNet is unavailable or bypassed")
        else:
            return result
        after = _cheeks(candidate, face.landmarks)
        if after is None or np.any(((candidate == 0) | (candidate == 255)) & (candidate != rgb)):
            raise ValueError("Correction added clipping or invalid cheek evidence")
        result.measurements["post_cheeks"] = after
        if result.decision == "LOCALIZED_LIGHTING" and _gap(after) >= _gap(samples):
            raise ValueError("Localized correction did not reduce measured imbalance")
        if any(np.linalg.norm(np.subtract(a["chroma"], b["chroma"])) > 7
               or a["noise_proxy"] > b["noise_proxy"] * 2 + .75 for a, b in zip(after, samples)):
            raise ValueError("Correction amplified grain or changed complexion beyond the review bound")
        checked_face = provider.inspect(cv2.cvtColor(candidate, cv2.COLOR_RGB2BGR))
        score = provider.similarity(face, checked_face)
        result.measurements["sface_cosine"] = score
        if checked_face.status != "observed" or score is None or not np.isfinite(score) or score < .95:
            raise ValueError("CPU correction did not preserve the face within the qualification bound")
    except (ValueError, RuntimeError) as error:
        return LightingResult("REVIEW_REQUIRED", rgb, str(error), result.measurements, review_required=True)
    result.rgb = candidate
    result.applied = not np.array_equal(candidate, rgb)
    result.review_required = result.decision == "PROTECTED_DPRNET"
    return result


# Decisions that must stop at operator review. Everything else is a cleared
# route: the worker records it and continues to its ordinary dispatch, so one
# eligible job still performs exactly one primary inference.
TERMINAL_DECISIONS = frozenset({
    "QWEN_REQUIRED", "REVIEW_REQUIRED", "RECAPTURE_REQUIRED", "PROTECTED_DPRNET",
})


def private_preview(source, job_id, workflow):
    """Save a per-job CPU evidence preview outside public static directories.

    Returns (decision, reason, corrected_path). ``corrected_path`` is the
    private preview only when the CPU correction actually changed pixels;
    a cleared-but-unchanged source keeps its original provenance.
    """
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", job_id):
        raise ValueError("Invalid private lighting job ID")
    root = _ROOT / "scratch" / "adaptive_lighting"
    directory = root / job_id
    if directory.resolve() != directory:
        raise ValueError("Private lighting job directory must be local")
    directory.mkdir(parents=True, exist_ok=True)
    evidence = None
    intake = directory / "intake.json"
    if intake.is_file():
        record = json.loads(intake.read_bytes())
        with Path(source).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if record.get("source_sha256") != digest or not record.get("reviewer"):
            raise ValueError("Lighting intake must bind the exact source and reviewer")
        evidence = record["exposure_evidence"]
    with Image.open(source) as image:
        rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    result = enhance(rgb, workflow=workflow, exposure_evidence=evidence)
    preview = directory / "preview.png"
    Image.fromarray(result.rgb).save(preview)
    (directory / "assessment.json").write_text(json.dumps({
        "job_id": job_id, "workflow": workflow, "decision": result.decision, "reason": result.reason,
        "applied": result.applied, "measurements": result.measurements, "customer_delivery": False,
    }, indent=2), encoding="utf-8")
    corrected = str(preview) if result.applied and result.decision not in TERMINAL_DECISIONS else None
    return result.decision, result.reason, corrected
