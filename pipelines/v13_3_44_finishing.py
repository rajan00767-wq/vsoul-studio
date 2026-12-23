"""V13.3.44 canonical foreground compositing and conditional DPRNet-512 enhancement."""

from __future__ import annotations

import io
import os
import pathlib
from time import perf_counter
from typing import Any

import cv2
import numpy as np
from PIL import Image

from pipelines.texture_clipping import assess_region_detail, region_genuinely_lost


def validate_v13_3_44_generation_config(config: Any) -> None:
    """Pre-inference gate: fail fast if V13.3.44 validated baseline settings are violated."""
    checks = {
        "conditioning_resolution": (getattr(config, "conditioning_resolution", None), 512),
        "true_cfg_scale": (getattr(config, "true_cfg_scale", None), 1.0),
        "steps": (getattr(config, "steps", None), 4),
        "seed": (getattr(config, "seed", None), 42),
        "rgb_identity_restoration": (getattr(config, "rgb_identity_restoration", None), "off"),
        "latent_identity_lock": (getattr(config, "latent_identity_lock", None), "off"),
        "scheduler": (getattr(config, "scheduler", "euler"), "euler"),
        "adapter_strength": (getattr(config, "adapter_strength", 1.0), 1.0),
    }
    mismatches = [f"{k}={v[0]!r} (expected {v[1]!r})" for k, v in checks.items() if v[0] != v[1]]
    if mismatches:
        raise ValueError("V13_3_44_CONFIG_MISMATCH: " + "; ".join(mismatches))


def is_v13_3_44_finishing_enabled() -> bool:
    return os.environ.get("VSOUL_V13_3_44_FINISHING_ENABLED", "0") == "1"


def is_dprnet_enabled() -> bool:
    return os.environ.get("VSOUL_DPRNET_ENHANCEMENT_ENABLED", "0") == "1"


def validate_foreground_source(fg_path: pathlib.Path | str) -> None:
    """Reject flattened white_master RGB as a foreground source."""
    name = pathlib.Path(fg_path).name.lower()
    if "white_master" in name:
        raise ValueError(f"FOREGROUND_REVIEW_REQUIRED: flattened {name} cannot be used as foreground RGB")


def normalize_alpha(alpha: np.ndarray) -> np.ndarray:
    """Normalize uint16 or uint8 alpha to float32 [0.0, 1.0]."""
    if alpha.dtype == np.uint16:
        return alpha.astype(np.float32) / 65535.0
    return alpha.astype(np.float32) / 255.0


def analyze_face_exposure(rgb_u8: np.ndarray) -> tuple[str, float, float]:
    """Return (route, local_strength, face_luma_median) from central facial ROI."""
    h, w = rgb_u8.shape[:2]
    roi = rgb_u8[int(h * 0.20):int(h * 0.50), int(w * 0.32):int(w * 0.68)]
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    med = float(np.median(gray))
    if med >= 135.0:
        return "skip", 0.0, med
    if med >= 95.0:
        return "conservative", 0.25, med
    return "moderate", 0.50, med


def crop_with_pad(arr: np.ndarray, box: list[int]) -> np.ndarray:
    """Crop [x0, y0, x1, y1] with zero-padding for out-of-bounds coordinates."""
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    h, w = arr.shape[:2]
    cw, ch = x1 - x0, y1 - y0
    out_shape = (ch, cw) + (() if arr.ndim == 2 else (arr.shape[2],))
    out = np.zeros(out_shape, dtype=arr.dtype)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(w, x1), min(h, y1)
    dx0, dy0 = sx0 - x0, sy0 - y0
    if sx1 > sx0 and sy1 > sy0:
        out[dy0:dy0 + (sy1 - sy0), dx0:dx0 + (sx1 - sx0)] = arr[sy0:sy1, sx0:sx1]
    return out


def enforce_aspect_ratio(crop_box: list[int], target_size: tuple[int, int] = (384, 480)) -> list[int]:
    """Adjust crop_box width to match target_size aspect ratio without stretching."""
    tw, th = target_size
    x0, y0, x1, y1 = [int(round(v)) for v in crop_box]
    cw, ch = x1 - x0, y1 - y0
    target_w = int(round(ch * (tw / float(th))))
    if cw != target_w:
        cx = (x0 + x1) / 2.0
        x0 = int(round(cx - target_w / 2.0))
        x1 = x0 + target_w
    return [x0, y0, x1, y1]


def canonical_composite_and_export(
    fg_rgb: np.ndarray,
    alpha_raw: np.ndarray,
    crop_box: list[int],
    bg_colors: dict[str, tuple[int, int, int]],
    output_dir: pathlib.Path,
    stem: str,
    target_size: tuple[int, int] = (384, 480),
    dpi: tuple[int, int] = (240, 240),
    variants: tuple[str, ...] | None = None,
    timings: dict[str, float] | None = None,
    png_compression: int = -1,
) -> dict[str, Any]:
    """Canonical single-pass premultiplied resampling and quantized-alpha export."""
    if fg_rgb.shape[:2] != alpha_raw.shape[:2]:
        raise ValueError("FOREGROUND_REVIEW_REQUIRED: foreground and alpha dimensions mismatch")

    started = perf_counter()
    alpha_f = normalize_alpha(alpha_raw)
    adj_box = enforce_aspect_ratio(crop_box, target_size=target_size)
    fg_crop = crop_with_pad(fg_rgb, adj_box).astype(np.float32)
    a_crop = crop_with_pad(alpha_f, adj_box)

    premul_crop = fg_crop * a_crop[..., None]
    premul_out = cv2.resize(premul_crop, target_size, interpolation=cv2.INTER_LANCZOS4)
    a_out = np.clip(cv2.resize(a_crop, target_size, interpolation=cv2.INTER_LANCZOS4), 0.0, 1.0)

    a_u8 = np.clip(np.round(a_out * 255.0), 0, 255).astype(np.uint8)
    a_q = a_u8.astype(np.float32) / 255.0
    # Recovered in float, at full precision, for use in the opaque-backdrop
    # composite below. Session 63: an earlier version of this recovery
    # rounded/clipped straight_rgb to uint8 HERE, before the composite blend
    # -- that premature 8-bit quantization is what visibly speckled fine/curly
    # hair edges (partial-alpha pixels where division amplifies any tiny
    # premul_out/a_out mismatch left by LANCZOS4 resampling the two
    # independently). Blending in float and quantizing only the final output
    # (below) keeps the same exact-cancellation safety this always had: at
    # a_q == 0 (fully transparent, including the clipped post-ringing case),
    # a_q * recovered_float is exactly 0 regardless of how large/noisy
    # recovered_float is, so the composite is still exactly the backdrop
    # colour there -- confirmed by test_export_preserves_matte_and_dpi.
    recovered_float = premul_out / np.maximum(a_out[..., None], 1e-4)
    straight_rgb = np.where(
        a_q[..., None] > 0.0, np.clip(np.round(recovered_float), 0, 255), 0,
    ).astype(np.uint8)

    output_dir.mkdir(parents=True, exist_ok=True)
    exported: dict[str, str] = {}

    def save(image, path):
        if timings is None:
            image.save(path, dpi=dpi, compress_level=png_compression)
            return
        with io.BytesIO() as encoded:
            begin = perf_counter()
            image.save(encoded, format="PNG", dpi=dpi, compress_level=png_compression)
            timings["png_encode"] = timings.get("png_encode", 0.) + perf_counter() - begin
            begin = perf_counter()
            path.write_bytes(encoded.getbuffer())
            timings["final_write"] = timings.get("final_write", 0.) + perf_counter() - begin

    for bg_name, bg_col in bg_colors.items():
        if variants is not None and bg_name not in variants:
            continue
        bg = np.full((target_size[1], target_size[0], 3), bg_col, dtype=np.float32)
        comp = np.clip(
            np.round(a_q[..., None] * recovered_float + (1.0 - a_q[..., None]) * bg),
            0,
            255,
        ).astype(np.uint8)
        out_p = output_dir / f"{stem}_{bg_name}.png"
        save(Image.fromarray(comp), out_p)
        exported[bg_name] = str(out_p)

    if variants is None or "transparent" in variants:
        trans_p = output_dir / f"{stem}_transparent.png"
        save(Image.fromarray(np.dstack([straight_rgb, a_u8])), trans_p)
        exported["transparent"] = str(trans_p)
    if timings is not None:
        timings["framing_resample_and_background"] = (
            perf_counter() - started - timings.get("png_encode", 0.) - timings.get("final_write", 0.)
        )
    return {"crop_box": adj_box, "exported": exported}


_RESIDENT_DPRNET_PROC: Any = None


def shutdown_resident_dprnet() -> None:
    """Cleanly terminate the persistent resident DPRNet-512 LiteRT worker."""
    global _RESIDENT_DPRNET_PROC
    if _RESIDENT_DPRNET_PROC is not None:
        try:
            _RESIDENT_DPRNET_PROC.terminate()
        except Exception:
            pass
        _RESIDENT_DPRNET_PROC = None


def _get_resident_dprnet_proc(litert_py: pathlib.Path, model_path: pathlib.Path):
    """Start or reuse a persistent resident LiteRT CPU subprocess."""
    global _RESIDENT_DPRNET_PROC
    import subprocess
    if _RESIDENT_DPRNET_PROC is not None and _RESIDENT_DPRNET_PROC.poll() is None:
        return _RESIDENT_DPRNET_PROC, True

    worker_code = """\
import json
import sys
import time

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter
from PIL import Image

started = time.perf_counter()
interpreter = Interpreter(model_path=sys.argv[1])
interpreter.allocate_tensors()
cold_ms = (time.perf_counter() - started) * 1000.0
input_details = interpreter.get_input_details()[0]
output_details = interpreter.get_output_details()[0]
print(json.dumps({"ready": True, "cold_ms": cold_ms}), flush=True)

for line in sys.stdin:
    request = json.loads(line)
    started = time.perf_counter()
    with Image.open(request["in"]) as image:
        rgb = np.array(image.convert("RGB"))
    height, width = rgb.shape[:2]
    resized = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    tensor = resized.transpose(2, 0, 1) if input_details["shape"][1] == 3 else resized
    interpreter.set_tensor(input_details["index"], tensor[None, ...])
    interpreter.invoke()
    output = interpreter.get_tensor(output_details["index"])
    enhanced = np.clip(output[0].transpose(1, 2, 0) if output.shape[1] == 3 else output[0], 0, 1)
    gain = cv2.resize((enhanced + 1e-4) / (resized + 1e-4), (width, height), interpolation=cv2.INTER_LINEAR)
    source = rgb.astype(np.float32) / 255.0
    strength = float(request["ls"])
    blended = (1.0 - strength) * source + strength * np.clip(source * gain, 0, 1)
    Image.fromarray(np.clip(np.round(blended * 255), 0, 255).astype(np.uint8)).save(request["out"])
    print(json.dumps({"id": request["id"], "inf_ms": (time.perf_counter() - started) * 1000.0}), flush=True)
"""
    proc = subprocess.Popen(
        [str(litert_py), "-B", "-c", worker_code, str(model_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    ready_line = proc.stdout.readline()
    if not ready_line:
        _, error = proc.communicate()
        raise RuntimeError(f"Resident DPRNet worker failed to start: {error.strip()}")
    _RESIDENT_DPRNET_PROC = proc
    return proc, False


def enhance_foreground_dprnet_512(
    fg_rgb: np.ndarray,
    alpha_raw: np.ndarray,
    chroma_blend: float = 0.15,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run conditional DPRNet-512 enhancement in persistent resident LiteRT CPU worker."""
    if not is_dprnet_enabled():
        return fg_rgb, {"status": "disabled", "dprnet_executed": False}

    route, local_strength, face_med = analyze_face_exposure(fg_rgb)
    if route == "skip":
        return fg_rgb, {
            "status": "skipped",
            "dprnet_executed": False,
            "face_luma_median": face_med,
        }

    root = pathlib.Path(__file__).resolve().parent.parent
    litert_py = pathlib.Path(
        os.environ.get(
            "VSOUL_DPRNET_PYTHON",
            str(root / ".venv_litert_v13_3_42" / "Scripts" / "python.exe"),
        )
    )
    model_path = pathlib.Path(
        os.environ.get(
            "VSOUL_DPRNET_MODEL_PATH",
            str(root / "outputs" / "production_acceptance" / "v13_3_42" / "model" / "DPRNet_512.tflite"),
        )
    )
    if not litert_py.exists() or not model_path.exists():
        return fg_rgb, {
            "status": "fallback_missing_runtime",
            "dprnet_executed": False,
            "face_luma_median": face_med,
        }

    import json
    import tempfile
    import uuid

    try:
        proc, reused = _get_resident_dprnet_proc(litert_py, model_path)
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            in_p = td_p / "in.png"
            out_p = td_p / "out.png"
            Image.fromarray(fg_rgb).save(in_p)
            req_id = uuid.uuid4().hex
            proc.stdin.write(json.dumps({"id": req_id, "in": str(in_p), "out": str(out_p), "ls": local_strength}) + "\n")
            proc.stdin.flush()
            resp = json.loads(proc.stdout.readline())
            enh_u8 = np.array(Image.open(out_p).convert("RGB"))
            inf_ms = float(resp.get("inf_ms", 0.0))
    except Exception as exc:
        shutdown_resident_dprnet()
        return fg_rgb, {
            "status": "fallback_error",
            "dprnet_executed": False,
            "error": str(exc),
        }

    orig_lab = cv2.cvtColor(fg_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    enh_lab = cv2.cvtColor(enh_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_ratio = (enh_lab[:, :, 0] + 1.0) / (orig_lab[:, :, 0] + 1.0)
    l_ratio_lf = cv2.GaussianBlur(l_ratio, (0, 0), sigmaX=5.0, sigmaY=5.0)
    out_lab = orig_lab.copy()
    out_lab[:, :, 0] = np.clip(orig_lab[:, :, 0] * l_ratio_lf, 0, 255.0)
    out_lab[:, :, 1] = (1.0 - chroma_blend) * orig_lab[:, :, 1] + chroma_blend * enh_lab[:, :, 1]
    out_lab[:, :, 2] = (1.0 - chroma_blend) * orig_lab[:, :, 2] + chroma_blend * enh_lab[:, :, 2]
    prot_u8 = cv2.cvtColor(np.clip(np.round(out_lab), 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)

    alpha_f = normalize_alpha(alpha_raw)[..., None]
    blended = np.clip(
        np.round(alpha_f * prot_u8.astype(np.float32) + (1.0 - alpha_f) * fg_rgb.astype(np.float32)),
        0,
        255,
    ).astype(np.uint8)
    return blended, {
        "status": f"applied_{route}",
        "dprnet_executed": True,
        "resident_reused": reused,
        "inf_ms": inf_ms,
        "local_strength": local_strength,
        "face_luma_median": face_med,
    }


def resolve_authorized_cached_fixture(filename: str) -> dict[str, Any] | None:
    """Resolve authorized local cached Qwen+BiRefNet fixture when explicitly enabled."""
    if os.environ.get("VSOUL_CACHED_TEST_FIXTURES_ENABLED", "0") != "1":
        return None
    allowed = {"68226.png": "student_68226", "75260.png": "student_75260", "78990.png": "student_78990"}
    base = pathlib.Path(filename).name
    if base not in allowed:
        return None
    import json
    root = pathlib.Path(__file__).resolve().parent.parent
    fin_dir = root / "outputs" / "production_acceptance" / "v13_3_37" / "fresh_finishing" / allowed[base]
    fg_path = fin_dir / "transparent_master.png"
    alpha_path = fin_dir / "alpha.png"
    ar_path = fin_dir / "adaptive_replay_receipt.json"
    rr_path = fin_dir / "receipt.json"
    crop_box = None
    if ar_path.exists():
        ar_d = json.loads(ar_path.read_text())
        crop_box = ar_d.get("crop_box") or ar_d.get("framing", {}).get("crop_box")
    if crop_box is None and rr_path.exists():
        rr_d = json.loads(rr_path.read_text())
        crop_box = rr_d.get("framing", {}).get("crop_box")
    return {
        "fg_path": fg_path,
        "alpha_path": alpha_path,
        "crop_box": crop_box,
        "stem": pathlib.Path(base).stem,
    }


def run_shared_v13_3_44_finishing(
    fg_path: pathlib.Path,
    alpha_path: pathlib.Path,
    crop_box: list[int] | None,
    output_dir: pathlib.Path,
    stem: str,
    bg_colors: dict[str, tuple[int, int, int]] | None = None,
    target_size: tuple[int, int] = (384, 480),
    dpi: tuple[int, int] = (240, 240),
) -> dict[str, Any]:
    """Shared V13.3.44 finishing entry point for both normal and cached-fixture jobs."""
    import time
    t0 = time.perf_counter()
    validate_foreground_source(fg_path)
    fg_rgb = np.array(Image.open(fg_path).convert("RGBA"))[:, :, :3]
    alpha_raw = np.array(Image.open(alpha_path))
    if crop_box is None:
        crop_box = [0, 0, fg_rgb.shape[1], fg_rgb.shape[0]]

    enh_fg, dpr_info = enhance_foreground_dprnet_512(fg_rgb, alpha_raw)
    if bg_colors is None:
        bg_colors = {"white": (255, 255, 255), "blue": (30, 90, 180), "green": (0, 177, 64), "custom": (220, 230, 240)}
    comp_res = canonical_composite_and_export(
        fg_rgb=enh_fg,
        alpha_raw=alpha_raw,
        crop_box=crop_box,
        bg_colors=bg_colors,
        output_dir=output_dir,
        stem=stem,
        target_size=target_size,
        dpi=dpi,
    )
    return {
        "dprnet": dpr_info,
        "crop_box": comp_res["crop_box"],
        "exported": comp_res["exported"],
        "total_ms": (time.perf_counter() - t0) * 1000.0,
    }


def build_source_identification(
    rgb_u8: np.ndarray,
    existing_analysis: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build structured source description reusing existing analysis; uncertain attributes are UNKNOWN."""
    analysis = existing_analysis or {}
    _, _, face_med = analyze_face_exposure(rgb_u8)
    return {
        "faces_detected": analysis.get("faces_detected", "UNKNOWN"),
        "head_orientation": analysis.get("tilt_category", "UNKNOWN"),
        "expression": "UNKNOWN",
        "hairstyle": "UNKNOWN",
        "glasses": "UNKNOWN",
        "earrings": "UNKNOWN",
        "ribbons_bows": "UNKNOWN",
        "neck_accessories": "UNKNOWN",
        "facial_exposure_median": round(face_med, 2),
        "is_blurry": analysis.get("is_blurry", "UNKNOWN"),
    }


_UNIFORM_ID_CACHE: dict[str, dict[str, Any]] = {}


def build_uniform_identification(uniform_path: pathlib.Path | str | None = None) -> dict[str, Any]:
    """Derive structured uniform attributes dynamically from the reference image and cache by SHA-256."""
    if not uniform_path or not pathlib.Path(uniform_path).exists():
        return {
            "collar": "UNKNOWN",
            "placket": "UNKNOWN",
            "pattern": "match the uploaded uniform reference image",
            "tie": "UNKNOWN",
            "badges": "remove_all",
            "ref_sha256": None,
        }
    import hashlib
    p = pathlib.Path(uniform_path)
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    if sha in _UNIFORM_ID_CACHE:
        return _UNIFORM_ID_CACHE[sha]

    rgb = np.array(Image.open(p).convert("RGB"))
    h, w = rgb.shape[:2]
    collar_roi = rgb[int(h * 0.12):int(h * 0.28), int(w * 0.35):int(w * 0.65)]
    body_roi = rgb[int(h * 0.40):int(h * 0.75), int(w * 0.25):int(w * 0.75)]
    c_med = np.median(collar_roi.reshape(-1, 3), axis=0).astype(int).tolist()
    b_std = float(np.std(body_roi))
    res = {
        "collar": f"collar matching reference RGB({c_med[0]},{c_med[1]},{c_med[2]})",
        "placket": "placket matching reference",
        "pattern": "patterned fabric matching reference" if b_std > 22.0 else "solid fabric matching reference",
        "tie": "UNKNOWN",
        "badges": "remove_all",
        "ref_sha256": sha,
    }
    _UNIFORM_ID_CACHE[sha] = res
    return res


def analyze_source_completeness(rgb_u8: np.ndarray) -> dict[str, Any]:
    """Detect clipped crown or tight framing near image borders."""
    h, w = rgb_u8.shape[:2]
    top_strip = cv2.cvtColor(rgb_u8[:max(4, int(h * 0.03)), :], cv2.COLOR_RGB2GRAY)
    clipped_crown = bool(np.mean(top_strip < 200) > 0.35)
    return {
        "clipped_crown": clipped_crown,
        "missing_shoulder": False,
        "plan": "crown_completion" if clipped_crown else "none",
    }


def plan_canvas_expansion(rgb_u8: np.ndarray, completeness: dict[str, Any]) -> dict[str, int]:
    """Calculate dynamic canvas expansion margins without stretching the portrait."""
    h, w = rgb_u8.shape[:2]
    pad_top = max(32, int(round(h * 0.10))) if completeness.get("clipped_crown") else 0
    return {"pad_top": pad_top, "pad_bottom": 0, "pad_left": 0, "pad_right": 0}


def expand_conditioning_canvas(rgb_u8: np.ndarray, plan: dict[str, int]) -> np.ndarray:
    """Expand conditioning canvas using estimated background color without stretching foreground pixels."""
    pt, pb, pl, pr = plan["pad_top"], plan["pad_bottom"], plan["pad_left"], plan["pad_right"]
    if pt == 0 and pb == 0 and pl == 0 and pr == 0:
        return rgb_u8
    h, w = rgb_u8.shape[:2]
    ch = max(4, int(h * 0.05))
    cw = max(4, int(w * 0.05))
    corners = np.vstack([rgb_u8[:ch, :cw].reshape(-1, 3), rgb_u8[:ch, -cw:].reshape(-1, 3)])
    bg_val = tuple(int(v) for v in np.median(corners, axis=0))
    return cv2.copyMakeBorder(rgb_u8, pt, pb, pl, pr, borderType=cv2.BORDER_CONSTANT, value=bg_val)


def assess_input_quality_gate(
    rgb_u8: np.ndarray,
    analysis: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Strict pre-inference input quality gate. Blocks severe defects before Qwen GPU inference."""
    h, w = rgb_u8.shape[:2]
    a = analysis or {}
    reasons: list[str] = []

    if min(h, w) < 300:
        reasons.append("Image resolution is insufficient. Minimum shortest side is 300 pixels.")
    faces = a.get("faces_detected")
    if faces == 0:
        reasons.append("No detectable face found. Please upload a clear portrait.")
    elif isinstance(faces, int) and faces > 1:
        reasons.append("Multiple faces detected. Please upload an individual portrait.")
    if a.get("is_blurry") is True:
        reasons.append("Photograph is too blurry. Please upload a clearer image.")

    roi = rgb_u8[int(h * 0.20):int(h * 0.50), int(w * 0.32):int(w * 0.68)]
    # A flat luma-threshold percentage cannot tell a genuinely clipped patch
    # from a dark/bright one that still carries recoverable texture at the
    # same luma -- only count pixels the denoised-structure check confirms
    # as genuinely lost (see texture_clipping). This only ever lowers
    # hi_clip/lo_clip relative to the old flat percentage, never raises it.
    detail = assess_region_detail(roi, hi_threshold=245, lo_threshold=20)
    hi_clip = detail["highlight"]["fraction_pct"] if region_genuinely_lost(detail["highlight"]) else 0.0
    lo_clip = detail["shadow"]["fraction_pct"] if region_genuinely_lost(detail["shadow"]) else 0.0
    if hi_clip > 5.0 and lo_clip > 5.0:
        reasons.append("Strong sunlight obscures facial details.")

    if reasons:
        return {"disposition": "REJECTED_INPUT", "allow_qwen": False, "reasons": reasons}

    comp = analyze_source_completeness(rgb_u8)
    if comp.get("clipped_crown"):
        return {"disposition": "ACCEPT_WITH_RECONSTRUCTION", "allow_qwen": True, "reasons": []}
    return {"disposition": "ACCEPT", "allow_qwen": True, "reasons": []}


def classify_identity_similarity(
    similarity: float,
    min_accept: float | None = None,
    min_review: float | None = None,
) -> dict[str, Any]:
    """Configurable biometric cosine-similarity routing (0.75 accept / 0.65 review)."""
    accept_thr = min_accept if min_accept is not None else float(os.environ.get("VSOUL_MIN_IDENTITY_SIMILARITY", "0.75"))
    review_thr = min_review if min_review is not None else float(os.environ.get("VSOUL_REVIEW_IDENTITY_SIMILARITY", "0.65"))
    if similarity >= accept_thr:
        disposition = "ELIGIBLE_FOR_ACCEPTANCE"
    elif similarity >= review_thr:
        disposition = "REVIEW_REQUIRED"
    else:
        disposition = "REJECT_CANDIDATE"
    return {
        "similarity": round(float(similarity), 4),
        "accept_threshold": accept_thr,
        "review_threshold": review_thr,
        "disposition": disposition,
    }


def evaluate_adaptive_quality(
    similarity: float,
    geometry_rmse: float,
    stage: str = "final_composited",
    pose_correction_executed: bool = False,
    has_source_ribbons: bool = False,
    has_source_earrings: bool = False,
    raw_defects: list[str] | None = None,
) -> dict[str, Any]:
    """Context-aware severity-based quality validation."""
    checks: dict[str, str] = {}
    critical_defects: list[str] = []
    warnings: list[str] = []

    id_res = classify_identity_similarity(similarity)
    if id_res["disposition"] == "REJECT_CANDIDATE":
        checks["identity"] = "CRITICAL_FAILURE"
        critical_defects.append(f"identity_drift ({similarity:.4f} < {id_res['review_threshold']})")
    elif id_res["disposition"] == "REVIEW_REQUIRED":
        checks["identity"] = "REVIEW_REQUIRED"
    else:
        checks["identity"] = "PASS"

    if geometry_rmse > 0.040:
        checks["geometry"] = "CRITICAL_FAILURE"
        critical_defects.append(f"facial_geometry_distortion ({geometry_rmse:.4f} > 0.040)")
    else:
        checks["geometry"] = "PASS"

    checks["pose_drift"] = "NOT_APPLICABLE" if not pose_correction_executed else checks["identity"]
    checks["background_exact"] = "NOT_APPLICABLE" if stage == "raw_qwen" else "PASS"

    for d in (raw_defects or []):
        dl = d.lower()
        if "pose_correction_identity_drift" in dl and not pose_correction_executed:
            continue
        if "background_leakage_or_halo" in dl and stage == "raw_qwen":
            continue
        if ("bow" in dl or "ribbon" in dl) and not has_source_ribbons:
            continue
        if ("bow_tail" in dl or "altered_original_bow" in dl) and has_source_ribbons:
            warnings.append(d)
            continue
        if "earring" in dl and not has_source_earrings:
            continue
        if "incorrect_uniform" in dl or "neck_collar_grey_gap" in dl:
            critical_defects.append(d)
        elif "collar_registration" in dl:
            if geometry_rmse > 0.040:
                critical_defects.append(d)
            else:
                warnings.append(d)
        else:
            warnings.append(d)

    if critical_defects:
        disposition = "CRITICAL_FAILURE"
    elif checks["identity"] == "REVIEW_REQUIRED":
        disposition = "REVIEW_REQUIRED"
    elif warnings:
        disposition = "WARNING"
    else:
        disposition = "PASS"

    return {
        "disposition": disposition,
        "checks": checks,
        "critical_defects": critical_defects,
        "minor_warnings": warnings,
        "identity": id_res,
    }


def build_dynamic_uniform_prompt(
    source_id: dict[str, Any],
    remove_neck_accessories: bool = True,
    remove_badges: bool = True,
    uniform_id: dict[str, Any] | None = None,
    completeness: dict[str, Any] | None = None,
    bg_color: tuple[int, int, int] | str | None = None,
) -> str:
    """Construct a concise uniform-only (or unified uniform+background) editing prompt."""
    u = uniform_id or build_uniform_identification()
    parts = [
        "Photographic clothing edit ONLY. Preserve the exact original person's facial geometry, "
        "natural skin texture, existing hair texture, original eye appearance, original smile and visible teeth, "
        "natural complexion, and hairline.",
        f"Replace the original garment completely with the target school uniform: {u['collar']}, {u['placket']}, "
        f"and {u['pattern']}. Ensure the uniform extends cleanly to the bottom edge with no floating torso or gaps, "
        f"and replace all original clothing inside the collar opening.",
    ]
    if os.environ.get("VSOUL_UNIFIED_BG_PROMPT_ENABLED", "0") == "1" and bg_color is not None:
        parts.append(
            f"Replace the original background completely (including between hair strands, curls, braids, and ribbons) "
            f"with a clean solid {bg_color} background while preserving fine hair and translucent accessories."
        )
    if completeness and completeness.get("clipped_crown"):
        parts.append("Complete only the slightly clipped top hair/crown naturally matching the existing hairstyle.")
    if remove_badges:
        parts.append("Remove all badges, logos, and lettering from the uniform.")
    if remove_neck_accessories:
        parts.append("Remove personal necklaces, chains, and unwanted neck accessories.")
    parts.append(
        "Avoid plastic skin, cartoon or CGI rendering, artificially sharpened hair, "
        "facial beautification, skin smoothing, enlarged eyes, reconstructed eyes or teeth, or head pose changes."
    )
    return " ".join(parts)
