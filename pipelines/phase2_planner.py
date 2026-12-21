"""Phase 2A: Intelligent source assessment and processing planner (disabled by default)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from pipelines import v13_3_44_finishing as f44


def is_phase2_planner_enabled() -> bool:
    return os.environ.get("VSOUL_PHASE2_PLANNER_ENABLED", "0") == "1"


_YUNET_PATH = Path("outputs/production_acceptance/v13_3_23/provisioned/face_detection_yunet_2023mar.onnx")
_SFACE_PATH = Path("outputs/production_acceptance/v13_3_23/provisioned/face_recognition_sface_2021dec.onnx")
_MP_TASK_PATH = Path("outputs/production_acceptance/v13_3_23/provisioned/face_landmarker.task")
_MP_LANDMARKER = None
_MP_INIT_COUNT = 0


def _get_mediapipe_landmarker():
    global _MP_LANDMARKER, _MP_INIT_COUNT
    if not _MP_TASK_PATH.exists():
        return None
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    if _MP_LANDMARKER is None:
        opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(_MP_TASK_PATH)),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_faces=1,
            output_facial_transformation_matrixes=True,
        )
        _MP_LANDMARKER = mp_vision.FaceLandmarker.create_from_options(opts)
        _MP_INIT_COUNT += 1
    return _MP_LANDMARKER


def assess_pose_mediapipe(rgb_u8: np.ndarray) -> dict[str, Any]:
    """Resident CPU MediaPipe FaceLandmarker 3D pose (roll, yaw, pitch) without biometric ID."""
    landmarker = _get_mediapipe_landmarker()
    if landmarker is None:
        return {"pose_source": "mediapipe_missing", "roll_deg": "UNKNOWN", "yaw_deg": "UNKNOWN", "pitch_deg": "UNKNOWN"}
    import mediapipe as mp

    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_u8))
    res = landmarker.detect(mp_img)
    if not res.face_landmarks or not res.facial_transformation_matrixes:
        return {"pose_source": "mediapipe", "landmark_count": 0, "roll_deg": "UNKNOWN", "yaw_deg": "UNKNOWN", "pitch_deg": "UNKNOWN", "init_count": _MP_INIT_COUNT}

    mat = np.array(res.facial_transformation_matrixes[0], dtype=np.float64)[:3, :3]
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(mat)
    pitch_deg, yaw_deg, roll_deg = round(float(angles[0]), 2), round(float(angles[1]), 2), round(float(angles[2]), 2)
    return {
        "pose_source": "mediapipe",
        "landmark_count": len(res.face_landmarks[0]),
        "roll_deg": roll_deg,
        "yaw_deg": yaw_deg,
        "pitch_deg": pitch_deg,
        "init_count": _MP_INIT_COUNT,
    }


def get_dense_face_landmarks(rgb_u8: np.ndarray) -> Optional[np.ndarray]:
    """478-point MediaPipe FaceLandmarker landmarks in pixel coordinates, or None.

    Used for geometry_rmse (V13.3 Round N+4): YuNet's 5-point keypoints made
    this measurement too noisy to calibrate (see CLASS_E_FIXTURE_TRIAGE.md
    Round N+1/N+4); this dense landmark set is far more precise on the same
    injected defects, at a real-data floor of ~0.0016-0.0049 RMSE (measured
    across all 17 production-acceptance fixtures, none of which carry a real
    geometry defect) rather than YuNet's noisier near-zero floor.
    """
    landmarker = _get_mediapipe_landmarker()
    if landmarker is None:
        return None
    import mediapipe as mp

    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_u8))
    res = landmarker.detect(mp_img)
    if not res.face_landmarks:
        return None
    h, w = rgb_u8.shape[:2]
    pts = res.face_landmarks[0]
    return np.array([[p.x * w, p.y * h] for p in pts], dtype=np.float32)


def _detect_yunet_pose(rgb_u8: np.ndarray) -> dict[str, Any]:
    """Detect face & 5-point landmarks using commercially admitted YuNet ONNX."""
    if not _YUNET_PATH.exists():
        return {"pose_source": "none", "face_det_confidence": 0.0, "roll_deg": "UNKNOWN"}
    h, w = rgb_u8.shape[:2]
    det = cv2.FaceDetectorYN.create(str(_YUNET_PATH), "", (w, h), 0.6, 0.3, 5000)
    bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
    _, faces = det.detect(bgr)
    if faces is None or len(faces) == 0:
        return {"pose_source": "yunet", "face_det_confidence": 0.0, "roll_deg": "UNKNOWN"}
    best = max(faces, key=lambda f: float(f[14]))
    p1 = (float(best[4]), float(best[5]))
    p2 = (float(best[6]), float(best[7]))
    left_eye, right_eye = (p1, p2) if p1[0] <= p2[0] else (p2, p1)
    dx = right_eye[0] - left_eye[0]
    dy = right_eye[1] - left_eye[1]
    if dx <= 1.0:
        return {"pose_source": "yunet", "face_det_confidence": round(float(best[14]), 3), "roll_deg": "UNKNOWN"}
    roll_deg = round(float(np.degrees(np.arctan2(dy, dx))), 2)
    interocular_px = round(float(np.hypot(dx, dy)), 2)
    return {
        "pose_source": "yunet",
        "face_det_confidence": round(float(best[14]), 3),
        "interocular_px": interocular_px,
        "roll_deg": roll_deg,
    }


def is_phase2c_pose_enabled() -> bool:
    return os.environ.get("VSOUL_PHASE2C_POSE_ENABLED", "0") == "1"


def classify_pose_phase2(
    roll_deg: Any,
    yaw_est: Any = "UNKNOWN",
    pitch_est: Any = "UNKNOWN",
    landmark_confidence: float = 0.0,
) -> str:
    """Classify head pose into structured Phase 2C categories without inventing unreliable 3D estimates."""
    if not isinstance(roll_deg, (int, float)):
        return "UNKNOWN"
    r = abs(float(roll_deg))
    if r >= 18.0:
        return "SEVERE_POSE_DEVIATION"
    if r >= 8.0:
        return "MODERATE_ROLL"
    if r >= 2.0:
        return "MILD_ROLL"
    return "ROLL_ALIGNED"


def plan_pose_phase2(mp_pose: dict[str, Any]) -> str:
    """Return Phase 2C.6 pose decision from MediaPipe 3D pose measurements."""
    roll, yaw, pitch = mp_pose.get("roll_deg"), mp_pose.get("yaw_deg"), mp_pose.get("pitch_deg")
    if not all(isinstance(v, (int, float)) for v in (roll, yaw, pitch)):
        return "MANUAL_REVIEW_REQUIRED"
    r, y, p = abs(float(roll)), abs(float(yaw)), abs(float(pitch))
    if y >= 28.0 or p >= 25.0 or r >= 25.0:
        return "SEVERE_POSE_REJECTED"
    need_yaw = y >= 10.0
    need_pitch = p >= 10.0
    need_roll = r >= 2.0
    if need_yaw and need_pitch:
        return "COMBINED_POSE_CORRECTION_CANDIDATE"
    if need_yaw:
        return "MODERATE_YAW_CORRECTION_CANDIDATE"
    if need_pitch:
        return "MODERATE_PITCH_CORRECTION_CANDIDATE"
    if need_roll:
        return "DETERMINISTIC_ROLL_CORRECTION"
    return "NO_POSE_CORRECTION"


def build_qwen_pose_instruction(pose_decision: str, mp_pose: dict[str, Any] | None = None) -> str:
    """Build directional dynamic Qwen pose instruction only when authorized by the pose planner."""
    if pose_decision not in (
        "MODERATE_YAW_CORRECTION_CANDIDATE",
        "MODERATE_PITCH_CORRECTION_CANDIDATE",
        "COMBINED_POSE_CORRECTION_CANDIDATE",
    ):
        return ""
    axes: list[str] = []
    if mp_pose:
        yaw, pitch = mp_pose.get("yaw_deg"), mp_pose.get("pitch_deg")
        if isinstance(pitch, (int, float)) and abs(float(pitch)) >= 10.0:
            axes.append("gently lower the chin slightly to a natural eye-level camera-facing pitch" if float(pitch) > 0 else "gently lift the chin slightly to a natural eye-level camera-facing pitch")
        if isinstance(yaw, (int, float)) and abs(float(yaw)) >= 10.0:
            axes.append("gently turn the head slightly toward the camera" )
    action = " and ".join(axes) if axes else "gently orient the head toward a natural camera-facing pose"
    return (
        f"{action.capitalize()} while preserving original facial proportions, expression, "
        "eye shape, natural iris appearance, nose, mouth, visible teeth, natural skin texture, "
        "glasses, hairstyle, ribbons, earrings, and natural neck-to-shoulder connection. "
        "Do not beautify, smooth skin, enlarge eyes, or invent facial details."
    )


def route_shared_phase2_operation(
    mode: str,
    assessment: dict[str, Any],
    mp_pose: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Shared Phase 2 routing for Enhance (auto/quick/advanced_ai), Bulk, and Uniform Swap."""
    plan = plan_phase2_processing(assessment)
    if "REJECTED_INPUT" in plan:
        return {"disposition": "REJECTED_INPUT", "use_qwen": False, "max_qwen_calls": 0, "preserve_clothing": True, "plan": plan, "pose_instruction": ""}

    pose_decision = plan_pose_phase2(mp_pose) if mp_pose else "NO_POSE_CORRECTION"
    if pose_decision == "SEVERE_POSE_REJECTED":
        return {"disposition": "REJECTED_INPUT", "use_qwen": False, "max_qwen_calls": 0, "preserve_clothing": True, "plan": plan, "pose_instruction": ""}

    pose_instruction = build_qwen_pose_instruction(pose_decision, mp_pose)
    needs_advanced = bool(pose_instruction) or ("LIMITED_RECONSTRUCTION_REQUIRED" in plan)
    norm_mode = (mode or "auto").lower()

    if norm_mode == "quick":
        use_qwen = False
    elif norm_mode in ("advanced_ai", "uniform_swap"):
        use_qwen = True
    else:  # auto / bulk
        use_qwen = needs_advanced

    return {
        "disposition": "READY",
        "mode": norm_mode,
        "use_qwen": use_qwen,
        "max_qwen_calls": 1 if use_qwen else 0,
        "preserve_clothing": norm_mode != "uniform_swap",
        "plan": plan,
        "pose_decision": pose_decision,
        "pose_instruction": pose_instruction,
    }


def build_phase2_uniform_fit_plan(
    source_rgb: np.ndarray,
    uniform_rgb: np.ndarray,
    background_color: str = "white",
    collar_type: str = "UNKNOWN",
) -> dict[str, Any]:
    """Construct a commercially admitted structured fit plan from MediaPipe, YuNet, and SHA-256 hashes."""
    import hashlib
    src_sha = hashlib.sha256(np.ascontiguousarray(source_rgb).tobytes()).hexdigest()
    uni_sha = hashlib.sha256(np.ascontiguousarray(uniform_rgb).tobytes()).hexdigest()
    assess = assess_source_phase2(source_rgb)
    mp_pose = assess_pose_mediapipe(source_rgb)
    pose_decision = plan_pose_phase2(mp_pose)
    return {
        "schema_version": "phase2_fit_plan_v1",
        "source": "phase2_admitted",
        "source_sha256": src_sha,
        "uniform_sha256": uni_sha,
        "source_assessment": assess,
        "mp_pose": mp_pose,
        "pose_decision": pose_decision,
        "pose_instruction": build_qwen_pose_instruction(pose_decision, mp_pose),
        "garment_components": "UNKNOWN",
        "collar_type": collar_type,
        "background_color": background_color,
        "badge_removal_policy": "remove_school_badges_and_logos",
        "neck_jewelry_policy": "remove_personal_neck_jewelry",
    }


class _AdmittedFace:
    """Lightweight face record backed by YuNet + SFace (no InsightFace)."""

    def __init__(self, bbox: np.ndarray, kps: np.ndarray, det_score: float, normed_embedding: np.ndarray) -> None:
        self.bbox = bbox
        self.kps = kps
        self.det_score = det_score
        self.normed_embedding = normed_embedding
        # InsightFace's Face object exposes the raw vector as .embedding;
        # callers written against that API (quality_validator.py) read this
        # name, not normed_embedding. The vector here is already normalised,
        # which is also what those callers want.
        self.embedding = normed_embedding


class _AdmittedFaceApp:
    """Commercially admitted YuNet + SFace drop-in for .get(bgr) face detection."""

    def get(self, bgr: np.ndarray) -> list[_AdmittedFace]:
        if not (_YUNET_PATH.exists() and _SFACE_PATH.exists()) or bgr is None or bgr.size == 0:
            return []
        h, w = bgr.shape[:2]
        det = cv2.FaceDetectorYN.create(str(_YUNET_PATH), "", (w, h), 0.6, 0.3, 5000)
        _, faces = det.detect(bgr)
        if faces is None or len(faces) == 0:
            return []
        rec = cv2.FaceRecognizerSF.create(str(_SFACE_PATH), "")
        out: list[_AdmittedFace] = []
        for f in faces:
            x, y, bw, bh = float(f[0]), float(f[1]), float(f[2]), float(f[3])
            bbox = np.array([x, y, x + bw, y + bh], dtype=np.float32)
            kps = np.array([[f[4], f[5]], [f[6], f[7]], [f[8], f[9]], [f[10], f[11]], [f[12], f[13]]], dtype=np.float32)
            feat = rec.feature(rec.alignCrop(bgr, f)).flatten().astype(np.float32)
            norm = float(np.linalg.norm(feat))
            if norm > 0:
                feat = feat / norm
            out.append(_AdmittedFace(bbox=bbox, kps=kps, det_score=float(f[14]), normed_embedding=feat))
        return out


_ADMITTED_FACE_APP = _AdmittedFaceApp()


def get_admitted_face_app() -> _AdmittedFaceApp:
    return _ADMITTED_FACE_APP


def is_phase2d_gaze_enabled() -> bool:
    return os.environ.get("VSOUL_PHASE2D_GAZE_ENABLED", "0") == "1"


def assess_eye_gaze_mediapipe(rgb_u8: np.ndarray) -> dict[str, Any]:
    """Assess eye openness and iris displacement using resident 478-landmark MediaPipe FaceLandmarker."""
    if not _MP_TASK_PATH.exists():
        return {"gaze_class": "UNKNOWN", "landmark_count": 0}
    pose = assess_pose_mediapipe(rgb_u8)
    if pose.get("landmark_count", 0) < 478 or _MP_LANDMARKER is None:
        return {"gaze_class": "UNKNOWN", "landmark_count": pose.get("landmark_count", 0)}

    import mediapipe as mp
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_u8))
    res = _MP_LANDMARKER.detect(mp_img)
    if not res.face_landmarks or len(res.face_landmarks[0]) < 478:
        return {"gaze_class": "UNKNOWN", "landmark_count": 0}
    lm = res.face_landmarks[0]

    def _eye_metrics(c1: int, c2: int, up: int, lo: int, iris: int) -> tuple[float, float, float]:
        w = max(1e-5, abs(lm[c2].x - lm[c1].x))
        h = abs(lm[lo].y - lm[up].y)
        hx = (lm[iris].x - min(lm[c1].x, lm[c2].x)) / w
        vy = (lm[iris].y - min(lm[up].y, lm[lo].y)) / max(1e-5, h)
        return hx, vy, h / w

    lhx, lvy, lopen = _eye_metrics(33, 133, 159, 145, 468)
    rhx, rvy, ropen = _eye_metrics(362, 263, 386, 374, 473)
    hx = round((lhx + rhx) * 0.5, 3)
    vy = round((lvy + rvy) * 0.5, 3)
    openness = round(min(lopen, ropen), 3)
    lr_delta = round(abs(lhx - rhx), 3)

    if openness < 0.12:
        gaze_class = "EYES_CLOSED"
    elif lr_delta > 0.18:
        gaze_class = "REVIEW_REQUIRED"
    elif hx < 0.38:
        gaze_class = "RIGHTWARD_GAZE_CANDIDATE"
    elif hx > 0.62:
        gaze_class = "LEFTWARD_GAZE_CANDIDATE"
    elif vy < 0.30:
        gaze_class = "UPWARD_GAZE_CANDIDATE"
    elif vy > 0.72:
        gaze_class = "DOWNWARD_GAZE_CANDIDATE"
    else:
        gaze_class = "CAMERA_GAZE_CANDIDATE"

    return {
        "gaze_class": gaze_class,
        "horiz_iris_ratio": hx,
        "vert_iris_ratio": vy,
        "eye_openness_ratio": openness,
        "lr_consistency_delta": lr_delta,
        "left_eye": {"horiz": round(lhx, 3), "vert": round(lvy, 3), "openness": round(lopen, 3)},
        "right_eye": {"horiz": round(rhx, 3), "vert": round(rvy, 3), "openness": round(ropen, 3)},
        "landmark_count": len(lm),
    }


def validate_studio_input_photo(rgb_u8: np.ndarray) -> dict[str, Any]:
    """Decide whether an uploaded photograph is usable for a school ID portrait.

    Returns one of three decisions:

    ``REJECTED``        positive evidence the photograph is unusable.
    ``REVIEW_REQUIRED`` a face was found but its evidence is self-inconsistent.
    ``ACCEPTED``        no disqualifying evidence found.

    Every threshold here is the one ``assess_eye_gaze_mediapipe`` already uses;
    this function adds no new calibration, it only decides what to do with
    classes that were previously logged and discarded.

    Deliberately absent: reclining photographs and raised hands. Session 50
    measured the one reclining, raised-arm photograph in the pilot set and no
    admitted detector marks it as unusual -- MediaPipe reports roll 9.1 deg,
    yaw 6.8 deg, pitch 12.3 deg (all unremarkable) and YuNet fails to detect
    the face at all. There is no admitted body or hand pose estimator, so this
    function reports no opinion on body pose rather than inventing one from
    head angles that demonstrably do not carry that signal.

    A photograph with no detectable face yields ``ACCEPTED`` with
    ``evidence="none"``: absence of evidence is not evidence of a defect, and
    the downstream identity gate still applies.
    """
    gaze = assess_eye_gaze_mediapipe(rgb_u8)
    gaze_class = gaze.get("gaze_class", "UNKNOWN")
    openness = gaze.get("eye_openness_ratio")
    if gaze_class == "EYES_CLOSED":
        return {
            "decision": "REJECTED",
            "reason": "UNIFORM_INPUT_EYES_CLOSED",
            "detail": f"eye openness {openness} is below the closed-eye threshold 0.12",
            "evidence": "mediapipe_iris",
            "eye_openness_ratio": openness,
            "gaze_class": gaze_class,
        }
    if gaze_class == "REVIEW_REQUIRED":
        return {
            "decision": "REVIEW_REQUIRED",
            "reason": "UNIFORM_INPUT_EYE_EVIDENCE_INCONSISTENT",
            "detail": f"left/right iris disagreement {gaze.get('lr_consistency_delta')} exceeds 0.18",
            "evidence": "mediapipe_iris",
            "eye_openness_ratio": openness,
            "gaze_class": gaze_class,
        }
    if gaze_class == "UNKNOWN":
        return {
            "decision": "ACCEPTED",
            "reason": "UNIFORM_INPUT_NOT_ASSESSABLE",
            "detail": "no MediaPipe face landmarks; eye state could not be assessed",
            "evidence": "none",
            "eye_openness_ratio": openness,
            "gaze_class": gaze_class,
        }
    return {
        "decision": "ACCEPTED",
        "reason": "UNIFORM_INPUT_OK",
        "detail": f"eyes open (openness {openness})",
        "evidence": "mediapipe_iris",
        "eye_openness_ratio": openness,
        "gaze_class": gaze_class,
    }


def is_intake_gate_enabled() -> bool:
    return os.environ.get("VSOUL_INTAKE_GATE_ENABLED", "0") == "1"


def validate_uniform_intake(rgb_u8: np.ndarray, *, id_aspect: float = 600 / 800) -> dict[str, Any]:
    """CPU-only pre-queue intake gate. Blocks severe defects before a job is
    created or pushed to the Redis queue, so a GPU slot is never spent on a
    photograph this gate can already tell will not qualify.

    Composed entirely from existing, previously-admitted components:
    ``assess_region_detail``/``region_genuinely_lost`` (the exact clipping
    check ``assess_input_quality_gate`` already uses), ``get_admitted_face_app``
    (YuNet+SFace), ``assess_pose_mediapipe``/``assess_eye_gaze_mediapipe``
    (resident MediaPipe), ``plan_pose_phase2`` (the existing 28/25/25 severe
    thresholds), and ``validate_studio_input_photo`` (eyes-closed/gaze). No new
    detector, no new threshold invented without evidence.

    Session 58 measured real baseline-generation outcomes (no pose-correction
    prompt) across 12 photographs this investigation already has SFace
    ground truth for, specifically to evaluate whether a 10-15 degree
    single-axis yaw/pitch cutoff is evidence-supported. It is not: the one
    real pose-driven rejection (19_smiling_woman_phone, yaw -19.99, SFace
    0.707) does not stand out in magnitude from two photographs that
    generate well (y04_kimkoo, yaw -22.3, SFace 0.893; t01_tilt_salvalez,
    pitch 24.65, SFace 0.939) -- a 10-15 degree hard cutoff would have
    false-rejected both of those good photographs while still being too low
    to call the actual failure "severe" by the existing 28/25/25 thresholds.
    So this gate does NOT hard-block on moderate (10-25 degree) pose alone;
    it reuses the existing, more conservative severe thresholds, and reports
    moderate pose as a non-blocking diagnostic only. The one known residual
    gap -- a photograph like 19_smiling_woman_phone still reaches the queue
    under this gate -- is disclosed in AI_HANDOVER.md rather than papered
    over with an unvalidated cutoff.

    Missing pose or eye evidence and conflicting eye evidence require
    review. Optional CPU body qualification runs after these checks pass.

    Blur is measured on the image resized to a 600px shorter side before the
    Laplacian-variance check, reusing the existing ``< 100`` cutoff from
    ``orchestrator.py``/``photo_restoration.py``. Measuring at native
    resolution (the orchestrator's own method) was tried first here and
    would have misclassified a genuinely sharp, accepted photograph
    (``13_glasses_man``, native-resolution variance 8.6) as blurry --
    confirmed, not invented, and fixed by the resize. No genuinely blurry
    fixture exists in this investigation's evidence, so the 100 cutoff
    itself remains unvalidated against a true positive.
    """
    try:
        provisioned = all(p.is_file() and p.stat().st_size > 0
                          for p in (_YUNET_PATH, _SFACE_PATH, _MP_TASK_PATH))
    except OSError:
        provisioned = False
    if not provisioned:
        return {"disposition": "SERVICE_UNAVAILABLE", "allow_queue": False,
                "reasons": ["Face checks are unavailable. Please contact the operator. No new photo is needed."],
                "diagnostics": {"recapture_recommended": False, "missing_face_models": True}}
    h, w = rgb_u8.shape[:2]
    reasons: list[str] = []
    diagnostics: dict[str, Any] = {}

    if min(h, w) < 300:
        reasons.append("Image resolution is insufficient. Minimum shortest side is 300 pixels.")

    scale = 600.0 / min(h, w)
    resized_gray = cv2.cvtColor(
        cv2.resize(rgb_u8, (max(1, int(w * scale)), max(1, int(h * scale)))), cv2.COLOR_RGB2GRAY,
    )
    blur_var = float(cv2.Laplacian(resized_gray, cv2.CV_64F).var())
    diagnostics["blur_variance_600px"] = round(blur_var, 1)
    if blur_var < 100.0:
        reasons.append("Photograph is too blurry. Please upload a clearer, in-focus image.")

    from pipelines.texture_clipping import assess_region_detail, region_genuinely_lost

    roi = rgb_u8[int(h * 0.20):int(h * 0.50), int(w * 0.32):int(w * 0.68)]
    detail = assess_region_detail(roi, hi_threshold=245, lo_threshold=20)
    hi_clip = detail["highlight"]["fraction_pct"] if region_genuinely_lost(detail["highlight"]) else 0.0
    lo_clip = detail["shadow"]["fraction_pct"] if region_genuinely_lost(detail["shadow"]) else 0.0
    diagnostics["hi_clip_pct"] = hi_clip
    diagnostics["lo_clip_pct"] = lo_clip
    if hi_clip > 5.0 and lo_clip > 5.0:
        reasons.append("Strong sunlight, shadow, or exposure obscures facial detail. Please recapture in even, diffuse lighting.")

    bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
    yunet_faces = get_admitted_face_app().get(bgr)
    yunet_count = len(yunet_faces)
    pose = assess_pose_mediapipe(rgb_u8)
    mp_landmark_count = pose.get("landmark_count", 0)
    diagnostics["yunet_faces_detected"] = yunet_count
    diagnostics["mediapipe_landmark_count"] = mp_landmark_count
    diagnostics["pose"] = {k: pose.get(k) for k in ("roll_deg", "yaw_deg", "pitch_deg")}

    if yunet_count == 0 and mp_landmark_count == 0:
        reasons.append("No detectable face found. Please upload a clear, unobstructed portrait.")
    elif yunet_count > 1:
        reasons.append("Multiple faces detected. Please upload a photograph of one student only.")

    eye_gate = validate_studio_input_photo(rgb_u8)
    diagnostics["eye_gate"] = eye_gate
    if eye_gate["decision"] == "REJECTED":
        reasons.append("Eyes appear closed. Please recapture with both eyes open.")
    elif eye_gate["decision"] == "REVIEW_REQUIRED":
        diagnostics["recapture_recommended"] = True

    pose_decision = "MANUAL_REVIEW_REQUIRED"
    if mp_landmark_count > 0 and all(
        type(value) in (float, int) and np.isfinite(value)
        for value in diagnostics["pose"].values()
    ):
        pose_decision = plan_pose_phase2(pose)
    diagnostics["pose_decision"] = pose_decision
    if pose_decision == "SEVERE_POSE_REJECTED":
        reasons.append("Head angle is too extreme for a school ID photograph. Please recapture facing the camera directly.")
    elif pose_decision in (
        "MODERATE_YAW_CORRECTION_CANDIDATE", "MODERATE_PITCH_CORRECTION_CANDIDATE",
        "COMBINED_POSE_CORRECTION_CANDIDATE",
    ):
        # Evidence-evaluated and NOT hard-blocked -- see the docstring above.
        diagnostics["recapture_recommended"] = True

    if reasons:
        return {"disposition": "REJECTED", "allow_queue": False, "reasons": reasons, "diagnostics": diagnostics}
    review_reasons = []
    if pose_decision == "MANUAL_REVIEW_REQUIRED":
        review_reasons.append("Head position could not be verified. Face the camera at eye level and keep your full face visible.")
    if eye_gate["decision"] == "REVIEW_REQUIRED" or eye_gate["gaze_class"] == "UNKNOWN":
        review_reasons.append("Eye position could not be verified. Look directly at the camera with both eyes visible in even light.")
    if review_reasons:
        diagnostics["recapture_recommended"] = True
        return {"disposition": "REVIEW_REQUIRED", "allow_queue": False,
                "reasons": review_reasons, "diagnostics": diagnostics}
    if os.environ.get("VSOUL_BODY_INTAKE_QUALIFICATION") == "1":
        from pipelines.body_intake import assess
        decision, message = assess(rgb_u8, yunet_faces[0].bbox if yunet_count == 1 else None, aspect=id_aspect)
        diagnostics["body_intake"] = decision
        if decision != "ACCEPT":
            return {"disposition": decision, "allow_queue": False,
                    "reasons": [message], "diagnostics": diagnostics}
    return {"disposition": "ACCEPT", "allow_queue": True, "reasons": [], "diagnostics": diagnostics}


def build_qwen_gaze_instruction(gaze_class: str) -> str:
    """Build dynamic Qwen gaze instruction only for recoverable off-camera gaze."""
    if gaze_class not in (
        "LEFTWARD_GAZE_CANDIDATE",
        "RIGHTWARD_GAZE_CANDIDATE",
        "UPWARD_GAZE_CANDIDATE",
        "DOWNWARD_GAZE_CANDIDATE",
    ):
        return ""
    return (
        "Gently align the iris gaze toward the camera lens while preserving original eye shape, "
        "iris color, eyelids, and natural expression. Do not enlarge eyes or invent iris details."
    )


def is_phase2e_reconstruction_enabled() -> bool:
    return os.environ.get("VSOUL_PHASE2E_RECONSTRUCTION_ENABLED", "0") == "1"


def assess_completeness_phase2(rgb_u8: np.ndarray) -> dict[str, Any]:
    """Assess hair crown, shoulder, and facial completeness using admitted geometry."""
    comp = f44.analyze_source_completeness(rgb_u8)
    mp_pose = assess_pose_mediapipe(rgb_u8)
    if mp_pose.get("landmark_count", 0) == 0:
        return {"completeness_class": "SEVERE_CLIPPING_REJECTED", "clipped_crown": bool(comp.get("clipped_crown")), "landmark_count": 0}
    clipped_crown = bool(comp.get("clipped_crown"))
    if clipped_crown:
        comp_class = "MILD_CROWN_CLIPPING"
    else:
        comp_class = "COMPLETE_SOURCE"
    return {
        "completeness_class": comp_class,
        "clipped_crown": clipped_crown,
        "landmark_count": mp_pose["landmark_count"],
    }


def build_qwen_reconstruction_instruction(comp_class: str) -> str:
    """Build conservative nonfacial reconstruction instruction for minor crown/shoulder clipping."""
    if comp_class not in ("MILD_CROWN_CLIPPING", "MILD_SHOULDER_CLIPPING", "LIMITED_RECONSTRUCTION_CANDIDATE"):
        return ""
    return (
        "Naturally complete only the slightly clipped outer hair crown or shoulder edges while preserving "
        "original hair direction, texture, facial appearance, expression, glasses, earrings, and accessories. "
        "Do not invent facial anatomy."
    )


def build_qwen_uniform_prompt(collar_type: str = "UNKNOWN") -> str:
    """Build reference-specific Uniform Swap prompt preserving exact collar geometry and facial details."""
    # Session 49 measured these exact drifts on a candidate the identity gate
    # accepted at SFace cosine 0.941: eyebrows thickened and darkened, eyes
    # enlarged with added liner, freckles and skin texture smoothed away, and
    # the hairstyle restructured from wide lateral volume to an upswept mass.
    # Session 50 added an explicit anti-beautification clause here to forbid
    # that drift. Session 51's controlled A/B (18_karen_elder) found it made
    # no measurable difference where it was safe (SFace 0.920 vs 0.898,
    # texture preserved either way). Session 52's controlled 2x2 on
    # 13_glasses_man found it catastrophic elsewhere: with conditioning
    # geometry held fixed, this clause alone collapsed SFace identity
    # similarity from 0.844-0.898 (clause absent) to 0.257-0.373 (clause
    # present), generating an unrelated person. Likely mechanism (not
    # further tested): heavy negation ("do not beautify", "do not redesign
    # the face") biasing the text-conditioned generator toward the negated
    # concept rather than away from it. Reverted to the pre-Session-50
    # wording, which both sessions' evidence shows is strictly safer with no
    # measured downside.
    preserve_portrait = (
        "Preserve image 1's exact facial features, expression, complexion, natural skin texture, hairline, "
        "and body proportions. Preserve the original hairstyle and any accessories already present "
        "in image 1. Do not introduce new features."
    )
    # Applies to every collar type. Q02 reproduced the reference vest's school
    # badge because this lived only on the generic branch below, which the
    # MANDARIN branch returns before reaching.
    #
    # The neck-jewellery clause was reaching only the private qualification
    # flow, whose prompt is assembled separately in qwen_studio_background
    # (_studio_accessory_instruction: "Remove unwanted neck jewellery"). A
    # normal browser upload builds its prompt here instead and so asked for
    # nothing of the sort, leaving an everyday necklace in a school ID
    # portrait. Kept on the shared constant, not a branch, for the same
    # reason the badge clause is.
    remove_badges = (" Remove badges from the replacement garment."
                     " Remove any necklace or other neck jewellery worn in image 1.")
    if (collar_type or "").upper() == "MANDARIN":
        return (
            "In the photograph of the student in image 1, replace only the student's clothing "
            "with the exact garment shown in image 2. "
            "Reproduce the short upright Mandarin band collar, closed front neckline, original collar height, "
            "central button placket, fine light-blue checked shirt fabric, and exact navy waistcoat geometry. "
            "Preserve the reference collar construction and button placement. "
            "Do not create a conventional folded shirt collar, pointed collar tips, open V-shaped shirt neckline, "
            "spread collar, tie, or additional garment accessories. "
            "Replace the original photograph's collar completely with the reference collar. "
            + preserve_portrait
            + remove_badges
        )
    return (
        "In the photograph of the student in image 1, replace only the student's clothing "
        "with the exact garment shown in image 2, preserving its exact "
        "collar type, neckline, waistcoat, fabric pattern, placket, and buttons. "
        + preserve_portrait
        + " Keep the student on a clean solid background."
        + remove_badges
    )


def parse_body_parts_admitted(rgb_u8: np.ndarray) -> dict[str, Any]:
    """Conservative geometric region estimate (face=13, hair=2, upper_clothes=5) using YuNet without SCHP."""
    h, w = rgb_u8.shape[:2]
    labels = np.zeros((h, w), dtype=np.uint8)
    bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
    faces = _ADMITTED_FACE_APP.get(bgr)
    if faces:
        x1, y1, x2, y2 = [int(v) for v in faces[0].bbox]
        fw, fh = max(1, x2 - x1), max(1, y2 - y1)
        fx1, fx2 = max(0, x1), min(w, x2)
        fy1, fy2 = max(0, y1), min(h, y2)
        labels[fy1:fy2, fx1:fx2] = 13  # Face
        labels[max(0, y1 - int(fh * 0.45)):fy1, max(0, x1 - int(fw * 0.25)):min(w, x2 + int(fw * 0.25))] = 2  # Hair
        labels[min(h, y2 + int(fh * 0.15)):h, max(0, x1 - int(fw * 0.8)):min(w, x2 + int(fw * 0.8))] = 5  # Upper clothes
    return {"labels": labels, "approximate": True, "source": "yunet_geometric"}


def classify_uniform_reference(uniform_rgb: np.ndarray) -> dict[str, Any]:
    """Classify uniform reference as GARMENT_ONLY, PERSON_WEARING_UNIFORM, or MULTIPLE_PERSONS using YuNet."""
    if uniform_rgb is None or uniform_rgb.size == 0:
        return {"ref_class": "INVALID_REFERENCE", "face_count": 0}
    bgr = cv2.cvtColor(uniform_rgb, cv2.COLOR_RGB2BGR)
    faces = _ADMITTED_FACE_APP.get(bgr)
    n = len(faces)
    if n == 0:
        return {"ref_class": "GARMENT_ONLY", "face_count": 0}
    if n == 1:
        return {"ref_class": "PERSON_WEARING_UNIFORM", "face_count": 1, "bbox": faces[0].bbox.tolist()}
    return {"ref_class": "MULTIPLE_PERSONS", "face_count": n}


def extract_uniform_garment_only(uniform_rgb: np.ndarray, *, reviewed_false_positive_count: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Exclude face/head/hair from PERSON_WEARING_UNIFORM references; pass GARMENT_ONLY through."""
    if not (_YUNET_PATH.is_file() and _SFACE_PATH.is_file()):
        raise RuntimeError("UNIFORM_REFERENCE_REVIEW_REQUIRED: face detector unavailable")
    info = classify_uniform_reference(uniform_rgb)
    rc = info["ref_class"]
    if rc == "GARMENT_ONLY":
        return uniform_rgb, {"ref_class": rc, "extracted": False}
    if rc == "MULTIPLE_PERSONS" and info["face_count"] == reviewed_false_positive_count:
        return uniform_rgb, {"ref_class": "GARMENT_ONLY", "extracted": False,
                             "reference_decision": "private_operator_confirmed_false_positive",
                             "face_count": info["face_count"]}
    if rc == "PERSON_WEARING_UNIFORM":
        h = uniform_rgb.shape[0]
        _, y1, _, y2 = info["bbox"]
        fh = max(1.0, y2 - y1)
        y_start = int(np.ceil(y2 + fh * 0.08))
        if y_start < 0 or h - y_start < 32:
            raise RuntimeError("UNIFORM_REFERENCE_REVIEW_REQUIRED: insufficient garment below face")
        garment = uniform_rgb[y_start:].copy()
        if classify_uniform_reference(garment)["ref_class"] != "GARMENT_ONLY":
            raise RuntimeError("UNIFORM_REFERENCE_REVIEW_REQUIRED: face remains in garment crop")
        return garment, {"ref_class": rc, "extracted": True, "crop_y_start": y_start}
    raise RuntimeError(f"UNIFORM_REFERENCE_REVIEW_REQUIRED: {rc}")


def assess_source_phase2(
    rgb_u8: np.ndarray,
    analysis: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assess source portrait lighting, noise, completeness, and pose without inventing unsupported metrics."""
    h, w = rgb_u8.shape[:2]
    a = analysis or {}
    gate = f44.assess_input_quality_gate(rgb_u8, a)
    comp = f44.analyze_source_completeness(rgb_u8)

    roi = rgb_u8[int(h * 0.20):int(h * 0.50), int(w * 0.32):int(w * 0.68)]
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    med = float(np.median(gray))
    p10, p95 = float(np.percentile(gray, 10)), float(np.percentile(gray, 95))
    hi_clip = float(np.mean(gray >= 245) * 100.0)
    lo_clip = float(np.mean(gray <= 20) * 100.0)
    noise_est = float(np.median(np.abs(cv2.Laplacian(gray, cv2.CV_32F))))

    tilt = a.get("tilt_angle_deg", "UNKNOWN")
    pose_info = (
        {"pose_source": "upstream", "face_det_confidence": 1.0, "roll_deg": tilt}
        if isinstance(tilt, (int, float))
        else _detect_yunet_pose(rgb_u8)
    )
    tilt = pose_info.get("roll_deg", "UNKNOWN")
    mid_x = roi.shape[1] // 2
    left_med = float(np.median(gray[:, :mid_x]))
    right_med = float(np.median(gray[:, mid_x:]))
    lr_imbalance = abs(left_med - right_med)
    norm_lr_imbalance = lr_imbalance / max(med, 20.0)
    rh, rw = gray.shape[:2]
    forehead_med = float(np.median(gray[: max(1, rh // 3), :]))
    left_cheek_med = float(np.median(gray[max(1, rh // 3) :, :mid_x]))
    right_cheek_med = float(np.median(gray[max(1, rh // 3) :, mid_x:]))
    local_contrast = float(np.std(gray))

    if hi_clip > 8.0 and norm_lr_imbalance < 0.12:
        lighting_class = "GLOBAL_OVEREXPOSED"
    elif med < 105.0 and norm_lr_imbalance < 0.12:
        lighting_class = "GLOBAL_UNDEREXPOSED"
    elif norm_lr_imbalance >= 0.18 or lr_imbalance >= 24.0:
        lighting_class = "DIRECTIONAL_SUNLIGHT"
    elif norm_lr_imbalance >= 0.08 or (p95 - p10) > 110.0:
        lighting_class = "UNEVEN_ILLUMINATION"
    else:
        lighting_class = "NORMAL"

    return {
        "gate": gate,
        "min_side_px": min(h, w),
        "face_luma_median": round(med, 2),
        "uneven_illumination_span": round(p95 - p10, 2),
        "lr_imbalance": round(lr_imbalance, 2),
        "norm_lr_imbalance": round(norm_lr_imbalance, 4),
        "forehead_luma": round(forehead_med, 2),
        "left_cheek_luma": round(left_cheek_med, 2),
        "right_cheek_luma": round(right_cheek_med, 2),
        "local_contrast": round(local_contrast, 2),
        "lighting_class": lighting_class,
        "hi_clip_pct": round(hi_clip, 2),
        "lo_clip_pct": round(lo_clip, 2),
        "noise_mad": round(noise_est, 2),
        "roll_deg": tilt,
        "pose_class": classify_pose_phase2(tilt),
        "pose_confidence": pose_info.get("face_det_confidence", 0.0),
        "pose_source": pose_info.get("pose_source", "none"),
        "interocular_px": pose_info.get("interocular_px"),
        "yaw_pitch": "UNKNOWN",
        "gaze": "UNKNOWN",
        "clipped_crown": bool(comp.get("clipped_crown")),
    }


def plan_phase2_processing(assessment: dict[str, Any]) -> list[str]:
    """Determine required Phase 2 processing decisions from source assessment."""
    if not assessment["gate"]["allow_qwen"]:
        return ["REJECTED_INPUT"]

    decisions: list[str] = []
    tilt = assessment.get("roll_deg")
    if isinstance(tilt, (int, float)) and abs(float(tilt)) >= 3.0:
        decisions.append("ROLL_CORRECTION_REQUIRED")
    if assessment["lighting_class"] in ("GLOBAL_UNDEREXPOSED", "GLOBAL_OVEREXPOSED"):
        decisions.append("GLOBAL_EXPOSURE_CORRECTION_REQUIRED")
    if assessment["lighting_class"] in ("DIRECTIONAL_SUNLIGHT", "UNEVEN_ILLUMINATION"):
        decisions.append("LOCALIZED_LIGHTING_CORRECTION_REQUIRED")
    if assessment.get("clipped_crown"):
        decisions.append("LIMITED_RECONSTRUCTION_REQUIRED")
    if assessment["noise_mad"] > 12.0:
        decisions.append("MILD_NOISE_CORRECTION_REQUIRED")

    return decisions or ["STANDARD_PROCESSING"]


# Provisional deterministic-roll identity qualification bound (Session 27).
# Deliberately a local constant, not a reuse of CLASS_E_FIXTURE_TRIAGE.md's
# pre-existing pose_correction_identity_drift threshold (0.9) or a write to
# adaptive_lighting's 0.95 -- same numeric value as the latter by coincidence
# of both being conservative defaults, not a shared or globally-changed one.
# Session 28 found this bound was never the problem: once the comparison
# stops re-detecting independently (see _project_detection_row below), all
# 11 originally-tested synthetic angles clear it with real margin (0.97-1.00).
ROLL_IDENTITY_THRESHOLD = 0.95


def _project_detection_row(box, landmarks, confidence, matrix):
    """Project a YuNet-format detection (bbox + 5 landmarks) through an
    affine matrix (e.g. the exact rotation+canvas-translation matrix
    correct_roll_deterministic already computed), returning the 15-float
    row FaceProvider.inspect_at expects. Returns None if inputs are
    non-finite -- geometric validity of the *result* is checked separately
    by _valid_projected_row, since that depends on the target canvas size.
    """
    if box is None or landmarks is None:
        return None
    box = np.asarray(box, dtype=np.float64)
    landmarks = np.asarray(landmarks, dtype=np.float64)
    if box.shape != (4,) or landmarks.size != 10:
        return None
    landmarks = landmarks.reshape(5, 2)
    if not np.isfinite(box).all() or not np.isfinite(landmarks).all():
        return None
    x, y, bw, bh = box
    corners = np.array([[x, y], [x + bw, y], [x, y + bh], [x + bw, y + bh]], dtype=np.float64)
    corners_t = cv2.transform(corners.reshape(1, -1, 2), matrix).reshape(-1, 2)
    landmarks_t = cv2.transform(landmarks.reshape(1, -1, 2), matrix).reshape(-1, 2)
    if not np.isfinite(corners_t).all() or not np.isfinite(landmarks_t).all():
        return None
    nx, ny = float(corners_t[:, 0].min()), float(corners_t[:, 1].min())
    nbw = float(corners_t[:, 0].max() - nx)
    nbh = float(corners_t[:, 1].max() - ny)
    row = np.zeros(15, dtype=np.float32)
    row[0], row[1], row[2], row[3] = nx, ny, nbw, nbh
    row[4:14] = landmarks_t.reshape(-1)
    row[14] = float(confidence) if confidence is not None else 0.0
    return row


def _valid_projected_row(row, canvas_w, canvas_h):
    """Geometric sanity check on a projected detection row before trusting
    it to alignCrop: finite, a plausible face size, landmarks inside the
    target canvas, and a non-degenerate eye separation. Mirrors the same
    bounds FaceProvider.inspect/inspect_at already enforce on a fresh
    detection, applied here to a transformed one instead."""
    if row is None or row.shape != (15,) or not np.isfinite(row).all():
        return False
    bw, bh = row[2], row[3]
    if bw < 48 or bh < 48:
        return False
    points = row[4:14].reshape(5, 2)
    if np.any(points < 0) or np.any(points[:, 0] >= canvas_w) or np.any(points[:, 1] >= canvas_h):
        return False
    if np.linalg.norm(points[1] - points[0]) < 16:
        return False
    return True


def correct_roll_deterministic(
    rgb_u8: np.ndarray,
    roll_deg: float,
    *,
    provider=None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Deterministic canvas-expanded roll correction preserving hair, shoulders, and accessories.

    Geometric correction and its own re-detection rollback are unchanged from
    the original implementation. Session 27 adds one more gate after the
    geometric check passes: SFace identity similarity between the original
    and rotated frame must clear ROLL_IDENTITY_THRESHOLD, using the same
    admitted YuNet+SFace FaceProvider adaptive_lighting already uses (no new
    model, no new correction algorithm). Unavailable identity evidence (a
    face failing to (re)detect, or the provider raising) is treated as a
    failure, not a pass -- this gate fails closed, same as the geometric one.
    """
    if abs(float(roll_deg)) < 2.0:
        return rgb_u8, {"applied": False, "bypassed": True, "qwen_calls": 0}
    h, w = rgb_u8.shape[:2]
    rad = np.deg2rad(abs(float(roll_deg)))
    cos_a, sin_a = float(np.cos(rad)), float(np.sin(rad))
    new_w = int(np.ceil(w * cos_a + h * sin_a))
    new_h = int(np.ceil(h * cos_a + w * sin_a))
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(roll_deg), 1.0)
    m[0, 2] += (new_w - w) / 2.0
    m[1, 2] += (new_h - h) / 2.0
    border_px = np.concatenate([rgb_u8[0, :, :], rgb_u8[:, 0, :], rgb_u8[:, -1, :]], axis=0)
    bg_val = tuple(int(x) for x in np.median(border_px, axis=0))
    rotated = cv2.warpAffine(rgb_u8, m, (new_w, new_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=bg_val)
    post_pose = _detect_yunet_pose(rotated)
    res_roll = post_pose.get("roll_deg", "UNKNOWN")
    if isinstance(res_roll, (int, float)) and abs(float(res_roll)) > abs(float(roll_deg)) + 0.5:
        return rgb_u8, {
            "applied": False,
            "bypassed": False,
            "rolled_back": True,
            "rollback_reason": "geometric_residual",
            "residual_roll_deg": res_roll,
            "qwen_calls": 0,
        }
    # Session 41: the gate now fails closed on EVERY path that leaves it
    # without identity evidence, including a frame whose original face never
    # detected at all. Sessions 27-29 deliberately let that last case through
    # on the reasoning that a frame with no face has no identity to protect
    # -- true for a blank test fixture, but Session 40 measured it firing on
    # a real backlit portrait (`22_golden_sunset_girl.jpg`): YuNet found the
    # face well enough to measure -15.52 deg of roll and rotate on it, while
    # the SFace provider did not, so a real person's photograph was rotated
    # with the identity check silently inactive. A degraded photograph is
    # exactly where the check matters most, and "no evidence" is not
    # "evidence of no harm", so the correction is now withheld instead.
    #
    # Session 28 isolated that re-running YuNet independently on the
    # rotated frame (the Session 27 approach) reintroduces landmark-
    # regression noise that scales with angle, on top of whatever the
    # correction actually did to the pixels. Session 29 instead reuses the
    # ORIGINAL frame's own detected landmarks, projects them through the
    # exact matrix `m` already used for the pixel warp (including its
    # canvas-expansion translation), and aligns with those -- same
    # alignCrop/feature/match calls FaceProvider already makes, fed a
    # geometrically-derived detection instead of a second independent one.
    # Post-correction geometric verification above still uses an
    # independent detection, unchanged -- only the identity comparison
    # changes.
    score = None
    # Each failure keeps its own reason so an operator can tell a provider
    # outage from an undetectable source face from a genuine identity drop --
    # they fail closed identically but mean very different things.
    unavailable_reason = "identity_unavailable"
    try:
        from pipelines.adaptive_lighting import _face_provider
        provider = provider or _face_provider()
        face_before = provider.inspect(cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR))
        if face_before.status != "observed":
            unavailable_reason = "identity_source_undetectable"
        else:
            projected = _project_detection_row(face_before.box, face_before.landmarks, face_before.confidence, m)
            if projected is not None and _valid_projected_row(projected, new_w, new_h):
                face_after = provider.inspect_at(cv2.cvtColor(rotated, cv2.COLOR_RGB2BGR), projected)
                if face_after.status == "observed":
                    score = provider.similarity(face_before, face_after)
    except (ValueError, RuntimeError, OSError):
        unavailable_reason = "identity_provider_unavailable"
    if score is None or not np.isfinite(score) or score < ROLL_IDENTITY_THRESHOLD:
        return rgb_u8, {
            "applied": False,
            "bypassed": False,
            "rolled_back": True,
            "rollback_reason": unavailable_reason if score is None else "identity_below_threshold",
            "sface_cosine": score,
            "residual_roll_deg": res_roll,
            "qwen_calls": 0,
        }
    return rotated, {
        "applied": True,
        "sface_cosine": score,
        "bypassed": False,
        "rolled_back": False,
        "residual_roll_deg": res_roll,
        "qwen_calls": 0,
        "canvas": [new_w, new_h],
    }


def execute_phase2_plan(
    rgb_u8: np.ndarray,
    plan: list[str],
    roll_deg: float = 0.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Execute planner-selected non-generative enhancement operations (zero Qwen calls)."""
    if "REJECTED_INPUT" in plan:
        return rgb_u8, {"executed": [], "qwen_calls": 0, "status": "REJECTED_INPUT"}
    if plan == ["STANDARD_PROCESSING"]:
        return rgb_u8, {"executed": [], "qwen_calls": 0, "status": "STANDARD_PROCESSING"}

    out = rgb_u8.copy()
    executed: list[str] = []
    if "ROLL_CORRECTION_REQUIRED" in plan and abs(roll_deg) >= 2.0:
        out, _ = correct_roll_deterministic(out, roll_deg)
        executed.append("roll_correction")
    if "MILD_NOISE_CORRECTION_REQUIRED" in plan:
        out = cv2.fastNlMeansDenoisingColored(out, None, 3, 3, 7, 21)
        executed.append("mild_denoise")
    run_dpr = "GLOBAL_EXPOSURE_CORRECTION_REQUIRED" in plan or "LIGHTING_CORRECTION_REQUIRED" in plan
    if run_dpr:
        h, w = out.shape[:2]
        alpha = np.full((h, w), 65535, dtype=np.uint16)
        out, dpr_info = f44.enhance_foreground_dprnet_512(out, alpha)
        executed.append(f"dprnet:{dpr_info['status']}")

    run_loc = is_phase2b_lighting_enabled() and (
        "LOCALIZED_LIGHTING_CORRECTION_REQUIRED" in plan
        or "LIGHTING_CORRECTION_REQUIRED" in plan
        or (run_dpr and assess_source_phase2(out)["norm_lr_imbalance"] >= 0.08)
    )
    if run_loc:
        out, loc_info = correct_localized_lighting(out)
        executed.append(
            "localized_lighting:bypass"
            if loc_info.get("bypassed")
            else ("localized_lighting:rollback" if loc_info.get("rolled_back") else "localized_lighting:applied")
        )

    return out, {"executed": executed, "qwen_calls": 0, "status": "ENHANCED"}


def is_phase2b_lighting_enabled() -> bool:
    return os.environ.get("VSOUL_PHASE2B_LIGHTING_ENABLED", "0") == "1"


def correct_localized_lighting(
    rgb_u8: np.ndarray,
    max_gain: float = 1.35,
    sigma: float | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Adaptive face-relative Lab illumination balancing with texture preservation and rollback."""
    pre = assess_source_phase2(rgb_u8)
    if pre["norm_lr_imbalance"] < 0.08 and pre["hi_clip_pct"] < 5.0:
        return rgb_u8, {
            "qwen_calls": 0,
            "bypassed": True,
            "bypass_reason": "balanced_illumination",
            "rolled_back": False,
            "max_gain_applied": 1.0,
            "lighting_class": pre["lighting_class"],
        }

    h, w = rgb_u8.shape[:2]
    face_roi_w = max(32, int(w * 0.36))
    eff_sigma = float(sigma) if sigma is not None else max(10.0, min(48.0, round(face_roi_w * 0.14, 1)))
    lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_ch = lab[:, :, 0]
    l_blur = cv2.GaussianBlur(l_ch, (0, 0), sigmaX=eff_sigma, sigmaY=eff_sigma)
    l_detail = l_ch - l_blur

    face_roi_l = l_blur[int(h * 0.20):int(h * 0.50), int(w * 0.32):int(w * 0.68)]
    face_target = float(np.clip(np.median(face_roi_l) if face_roi_l.size else np.median(l_ch), 60.0, 200.0))
    target_l = np.clip(0.45 * l_blur + 0.55 * face_target, 45.0, 210.0)
    base_gain = np.clip(target_l / np.maximum(l_blur, 20.0), 0.85, max_gain)

    for attempt, strength in enumerate((1.0, 0.5)):
        gain = 1.0 + strength * (base_gain - 1.0)
        lab_try = lab.copy()
        lab_try[:, :, 0] = np.clip(l_blur * gain + l_detail, 0.0, 255.0)
        out_u8 = cv2.cvtColor(np.clip(np.round(lab_try), 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
        post = assess_source_phase2(out_u8)
        worse_imb = post["norm_lr_imbalance"] > pre["norm_lr_imbalance"] + 0.005
        worse_clip = post["hi_clip_pct"] > pre["hi_clip_pct"] + 2.0
        worse_noise = post["noise_mad"] > pre["noise_mad"] * 1.25 + 2.0
        if not (worse_imb or worse_clip or worse_noise):
            return out_u8, {
                "qwen_calls": 0,
                "bypassed": False,
                "rolled_back": False,
                "attempt": attempt + 1,
                "sigma": eff_sigma,
                "max_gain_applied": round(float(np.max(gain)), 3),
                "lighting_class": pre["lighting_class"],
            }

    return rgb_u8, {
        "qwen_calls": 0,
        "bypassed": False,
        "rolled_back": True,
        "rollback_reason": "post_check_degraded",
        "sigma": eff_sigma,
        "max_gain_applied": 1.0,
        "lighting_class": pre["lighting_class"],
    }


def normalize_uniform_analyzer_schema(raw_plan: dict[str, Any] | None = None) -> dict[str, Any]:
    """Normalize analyzer output into explicit states without inventing absent/unknown defaults."""
    plan = dict(raw_plan or {})
    source = str(plan.get("source") or "UNKNOWN")
    consequential_fields = (
        "collar_type",
        "garment_components",
        "shirt_color_and_pattern",
        "tie_policy",
        "earrings",
        "hair_style",
        "glasses",
    )
    fields: dict[str, dict[str, Any]] = {}
    missing_consequential: list[str] = []
    for name in consequential_fields:
        val = plan.get(name, "UNKNOWN")
        if val is None or str(val).strip().upper() in ("", "UNKNOWN", "UNSUPPORTED"):
            state = "UNSUPPORTED" if source == "phase2_admitted" and name in ("earrings", "hair_style") else "UNKNOWN"
            fields[name] = {"value": state, "state": state, "source": source}
            missing_consequential.append(name)
        elif val is True:
            fields[name] = {"value": True, "state": "VERIFIED_PRESENT", "source": source}
        elif val is False:
            fields[name] = {"value": False, "state": "VERIFIED_ABSENT", "source": source}
        else:
            fields[name] = {"value": val, "state": "VERIFIED_PRESENT", "source": source}

    return {
        "schema_version": "uniform_analyzer_normalized_v1",
        "source": source,
        "fields": fields,
        "missing_consequential": missing_consequential,
        "disposition": "REVIEW_REQUIRED" if missing_consequential else "READY",
    }
