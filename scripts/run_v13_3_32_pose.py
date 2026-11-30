"""Corroborate real-image roll with the admitted CPU DWPose provider."""

import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

from commercial_model_admission import checked_file
from v13_3_24_gpu import FORK, WEIGHT_ROOT, load_reviewed
from v13_3_25_batch import face_provider
from v13_3_28_scope import DEST, enter


def run():
    enter()
    import cv2
    import numpy as np
    from PIL import Image
    from school_id_delivery import prepare_school_pose

    load_reviewed()
    for file, digest in json.loads((FORK / "build_manifest.json").read_bytes())["sha256"].items():
        checked_file(FORK, file, digest)
    sys.path.insert(0, str(FORK / "src"))
    from fashn_vton.dwpose.wholebody import Wholebody

    pose = Wholebody(str(WEIGHT_ROOT / "dwpose"), device="cpu")
    if any(session.get_providers() != ["CPUExecutionProvider"] for session in (pose.session_det, pose.session_pose)):
        raise RuntimeError("Unexpected pose execution provider")
    provider = face_provider()
    intake = json.loads((DEST / "validation_intake.json").read_bytes())["selected"]
    # Visually near-frontal sources with measurable mild eye-line roll.
    candidates = {"16584.png", "80228.png", "84467.png",
                  "codex-clipboard-bde48ef3-39b6-4f61-afe4-8128d364f908.png"}
    rows = {}
    for entry in intake:
        name = entry["filename"]
        if name not in candidates:
            continue
        path = Path(entry["path"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Source changed: {name}")
        image = np.array(Image.open(path).convert("RGB"))
        bgr = image[..., ::-1].copy()
        face = provider.inspect(bgr, embed=False)
        if face.status != "observed":
            rows[name] = {"route": "review_required", "reason": face.status}
            continue
        scale = min(1., 768 / max(bgr.shape[:2]))
        small = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        started = perf_counter()
        landmarks, scores = pose(small)
        dx, dy = face.landmarks[1] - face.landmarks[0]
        roll = float(np.degrees(np.arctan2(dy, dx)))
        shoulder = None
        confidence = None
        if len(landmarks) == 1:
            points = landmarks[0, [2, 5]]
            confidence = scores[0, [2, 5]].tolist()
            if (min(confidence) >= .6 and np.all(points > 0)
                    and np.all(points < np.array(small.shape[:2][::-1]))
                    and np.ptp(points[:, 0]) > .2 * small.shape[1]):
                left, right = sorted(points, key=lambda point: point[0])
                sx, sy = right - left
                shoulder = float(np.degrees(np.arctan2(sy, sx)))
        corrected, route = prepare_school_pose(image, independently_frontal=True,
                                                eye_roll=roll, shoulder_tilt=shoulder)
        rows[name] = {"route": route, "eye_roll": roll, "shoulder_tilt": shoulder,
                      "shoulder_confidence": confidence, "cpu_seconds": perf_counter() - started}
        if route == "rotate_expanded":
            output = DEST / f"{path.stem}_expanded_roll.png"
            Image.fromarray(corrected).save(output)
            after = provider.inspect(corrected[..., ::-1].copy(), embed=False)
            if after.status == "observed":
                dx, dy = after.landmarks[1] - after.landmarks[0]
                rows[name]["eye_roll_after"] = float(np.degrees(np.arctan2(dy, dx)))
            rows[name]["output"] = output.name
    (DEST / "real_roll_diagnostics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run()
