"""Run isolated face diagnostics and the postprocessing contract for a cleared route."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

from commercial_model_admission import Artifact, offline_environment
from v13_3_23_face import FaceProvider, measure
from v13_3_23_geometry import assess, correct_roll, export_portrait
from v13_3_23_identity import score_pairs


def restricted_access(event, args):
    if event == "import":
        name = args[0].split(".")[0]
        if name in {"insightface", "fashn_human_parser", "pipelines", "facexlib", "gfpgan"}:
            raise RuntimeError(f"Excluded model module: {name}")
    if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        path = os.fsdecode(args[0]).lower().replace("\\", "/").replace("-", "_")
        if any(fragment in path for fragment in (
            "/human_parser/", "fashn_human_parser", "/insightface/", "codeformer",
            "/schp", "parsing_bisenet", "qwen2.5_vl_3b",
        )):
            raise RuntimeError("Excluded weight or module path")
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
        raise RuntimeError(f"Python network call denied: {event}")


def portrait_route(person_rgb, garment_rgb, provider, *, tryon, matte, shoulders, output,
                   size_mm=(35, 45), background=(255, 255, 255)):
    """Compose independently admitted try-on and matte adapters without a quality fallback."""
    source = provider.inspect(person_rgb[..., ::-1].copy())
    if source.status != "observed":
        raise ValueError(f"Source face abstention: {source.status}")
    geometry = assess(person_rgb.shape[1::-1], source.landmarks, shoulders=shoulders)
    corrected = correct_roll(person_rgb, geometry["roll_degrees"],
                             shoulder_degrees=geometry["shoulder_tilt_degrees"])
    result = tryon(corrected, garment_rgb)
    result_face = provider.inspect(result[..., ::-1].copy())
    if result_face.status != "observed":
        raise ValueError(f"Result face abstention: {result_face.status}")
    alpha = matte(result)
    import numpy as np

    if alpha.shape != result.shape[:2] or not np.isfinite(alpha).all():
        raise ValueError("Invalid or unregistered matte")
    x, y = np.rint(result_face.landmarks).astype(int).T
    x = np.clip(x, 0, result.shape[1] - 1)
    y = np.clip(y, 0, result.shape[0] - 1)
    if np.any(alpha[y, x] < .9):
        raise ValueError("Matte fails facial landmark coverage")
    count, labels = provider.cv.connectedComponents((alpha >= .9).astype(np.uint8), connectivity=8)
    face_component = labels[y[2], x[2]]
    if count < 2 or not face_component:
        raise ValueError("Foreground connection to the face is uncertain")
    crown_y = int(np.where(labels == face_component)[0].min())
    crop = export_portrait(result, alpha, result_face.landmarks, result_face.box, output,
                           size_mm=size_mm, background=background)
    return {"source_geometry": geometry,
            "result_geometry": assess(result.shape[1::-1], result_face.landmarks, crown_y=crown_y),
            "sface_cosine_diagnostic": provider.similarity(source, result_face),
            "crop": crop, "lighting": "source tone retained", "status": "review_required"}


def read_bgr(path, expected=None):
    import cv2
    import numpy as np

    data = path.read_bytes()
    if expected is not None and hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Input SHA-256 mismatch: {path.name}")
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"Invalid photograph: {path.name}")
    return image


def describe(face, image):
    return {"status": face.status, "count": face.count, "confidence": face.confidence,
            "geometry": assess(image.shape[1::-1], face.landmarks) if face.landmarks is not None else None}


def save_face_crop(provider, image, face, path):
    if face.status != "observed":
        return
    cv2 = provider.cv
    x, y, w, h = map(float, face.box)
    left, top = max(0, int(x - .15*w)), max(0, int(y - .20*h))
    right, bottom = min(image.shape[1], int(x + 1.15*w)), min(image.shape[0], int(y + 1.15*h))
    view = image[top:bottom, left:right].copy()
    for px, py in face.landmarks:
        cv2.circle(view, (round(float(px)) - left, round(float(py)) - top), 3, (80, 200, 255), -1)
    if not cv2.imwrite(str(path), view):
        raise OSError(f"Could not save face diagnostic crop: {path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    modes = parser.add_subparsers(dest="mode", required=True)
    face = modes.add_parser("face")
    face.add_argument("--source", type=Path, required=True)
    face.add_argument("--candidate", type=Path)
    face.add_argument("--source-sha256")
    face.add_argument("--candidate-sha256")
    face.add_argument("--controls", action="store_true")
    face.add_argument("--local-face-crops", type=Path)
    identity = modes.add_parser("calibration")
    identity.add_argument("--pairs", type=Path, required=True)
    identity.add_argument("--frozen-threshold", type=float)
    args = parser.parse_args()
    os.environ.update(offline_environment())
    sys.addaudithook(restricted_access)
    records = json.loads(args.manifest.read_text(encoding="utf-8"))["artifacts"]
    start = perf_counter()
    provider = FaceProvider(args.model_root, {name: Artifact(**entry) for name, entry in records.items()})
    load_seconds = perf_counter() - start
    if args.mode == "face":
        image = read_bgr(args.source, args.source_sha256)
        source, runtime = measure(provider, image)
        report = {"source": describe(source, image), **runtime, "identity_acceptance": "unqualified"}
        if args.local_face_crops:
            args.local_face_crops.mkdir(parents=True, exist_ok=True)
            save_face_crop(provider, image, source, args.local_face_crops / "authorized_source_yunet.png")
        if args.controls:
            import numpy as np

            duplicate = np.concatenate((image, image), axis=1)
            blank = np.zeros_like(image)
            report["controls"] = {
                "blank": describe(provider.inspect(blank), blank),
                "two_copies": describe(provider.inspect(duplicate), duplicate),
            }
        if args.candidate:
            image = read_bgr(args.candidate, args.candidate_sha256)
            candidate = provider.inspect(image)
            report.update(candidate=describe(candidate, image),
                          sface_cosine_diagnostic=provider.similarity(source, candidate))
            if args.local_face_crops:
                save_face_crop(provider, image, candidate, args.local_face_crops / "archived_f0_yunet.png")
    else:
        pairs = json.loads(args.pairs.read_text(encoding="utf-8"))["pairs"]

        def observe(left, right):
            faces = [provider.inspect(read_bgr(Path(item["path"]), item["sha256"])) for item in (left, right)]
            return provider.similarity(*faces), faces[0].status, faces[1].status

        report = score_pairs(pairs, observe, frozen_threshold=args.frozen_threshold)
    report["model_load_and_admission_seconds"] = load_seconds
    report["opencv_version"] = provider.cv.__version__
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
