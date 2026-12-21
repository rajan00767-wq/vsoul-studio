"""Isolated local OpenCV face diagnostics."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

if __package__:
    from .commercial_model_admission import Artifact, admit
else:
    from commercial_model_admission import Artifact, admit


FACE_FILES = {
    "yunet": ("face_detection_yunet_2023mar.onnx", "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4", "face_detection_yunet", "MIT"),
    "sface": ("face_recognition_sface_2021dec.onnx", "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79", "face_recognition_sface", "Apache-2.0"),
}


@dataclass
class Face:
    status: str
    count: int
    confidence: float | None = None
    landmarks: object = None
    box: object = None
    embedding: object = None


class FaceProvider:
    def __init__(self, root: Path, reviewed: dict[str, Artifact]):
        for name, (file, sha256, _, _) in FACE_FILES.items():
            entry = reviewed.get(name)
            if entry is not None and (entry.path, entry.sha256) != (file, sha256):
                raise ValueError(f"Unexpected publisher checkpoint for {name}")
        paths = admit(root, tuple(FACE_FILES), reviewed)
        import cv2

        self.cv = cv2
        self.detector = cv2.FaceDetectorYN.create(
            str(paths["yunet"]), "", (320, 320), .65, .3, 5000,
            cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU,
        )
        self.recognizer = cv2.FaceRecognizerSF.create(
            str(paths["sface"]), "", cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU,
        )

    def inspect(self, bgr, *, embed=True):
        import numpy as np

        if bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8 or min(bgr.shape[:2]) < 32:
            return Face("invalid_image", 0)
        height, width = bgr.shape[:2]
        scale = min(1.0, 1024 / max(width, height))
        size = (round(width * scale), round(height * scale))
        if min(size) < 32:
            return Face("invalid_image", 0)
        source = self.cv.resize(bgr, size, interpolation=self.cv.INTER_AREA) if scale < 1 else bgr
        self.detector.setInputSize(size)
        _, faces = self.detector.detect(source)
        if faces is None or len(faces) == 0:
            return Face("no_face", 0)
        if len(faces) != 1:
            return Face("multiple_faces", len(faces))
        detection = faces[0].copy()
        confidence = float(detection[14])
        detection[:14:2] *= width / size[0]
        detection[1:14:2] *= height / size[1]
        points = detection[4:14].reshape(5, 2)
        box = detection[:4]
        if (not np.isfinite(detection).all() or confidence < .85 or min(box[2:4]) < 48
                or np.any(points < 0) or np.any(points >= (width, height))
                or np.linalg.norm(points[1] - points[0]) < 16):
            return Face("uncertain_face", 1, confidence)
        embedding = None
        if embed:
            aligned = self.recognizer.alignCrop(bgr, detection)
            embedding = self.recognizer.feature(aligned)
            if not np.isfinite(embedding).all() or np.linalg.norm(embedding) == 0:
                return Face("uncertain_embedding", 1, confidence, points, box)
        return Face("observed", 1, confidence, points, box, embedding)

    def inspect_at(self, bgr, detection_row, *, embed=True):
        """Build a Face from an already-known detection row instead of running
        the detector again.

        Used when a geometric transform (e.g. a known rotation matrix) has
        already told us exactly where the face landmarks ended up, and
        re-running YuNet on the transformed image would only add a second,
        independent source of landmark-regression noise on top of the first
        (see correct_roll_deterministic's identity gate). Reuses the exact
        same alignCrop/feature validation inspect() already does -- this is
        not a second alignment mechanism, it is the same one, fed a detection
        row that didn't come from a fresh detector call.
        """
        import numpy as np

        if bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8:
            return Face("invalid_image", 0)
        height, width = bgr.shape[:2]
        detection = np.asarray(detection_row, dtype=np.float32)
        if detection.shape != (15,) or not np.isfinite(detection).all():
            return Face("invalid_image", 0)
        confidence = float(detection[14])
        points = detection[4:14].reshape(5, 2)
        box = detection[:4]
        if (min(box[2:4]) < 48 or np.any(points < 0)
                or np.any(points >= (width, height))
                or np.linalg.norm(points[1] - points[0]) < 16):
            return Face("uncertain_face", 1, confidence)
        embedding = None
        if embed:
            aligned = self.recognizer.alignCrop(bgr, detection)
            embedding = self.recognizer.feature(aligned)
            if not np.isfinite(embedding).all() or np.linalg.norm(embedding) == 0:
                return Face("uncertain_embedding", 1, confidence, points, box)
        return Face("observed", 1, confidence, points, box, embedding)

    def similarity(self, source, candidate):
        if source.embedding is None or candidate.embedding is None:
            return None
        return float(self.recognizer.match(source.embedding, candidate.embedding, self.cv.FaceRecognizerSF_FR_COSINE))


def measure(provider, bgr):
    start = perf_counter()
    cold = provider.inspect(bgr)
    first = perf_counter() - start
    warm = []
    for _ in range(5):
        start = perf_counter()
        provider.inspect(bgr)
        warm.append(perf_counter() - start)
    return cold, {"cold_seconds": first, "warm_seconds": warm}
