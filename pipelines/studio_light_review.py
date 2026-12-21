"""CPU lighting guidance and evidence for the ordinary Studio review queue."""
import logging
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

_LOG = logging.getLogger(__name__)


def _measure(rgb, points):
    # Analyze at a common inter-eye scale. Never resample the generation input.
    a, b = sorted(points[:2], key=lambda p: p[0])
    axis = b - a
    matrix = np.array([axis, [-axis[1], axis[0]]]) * (100 / (axis @ axis))
    affine = np.c_[matrix, [135, 100] - matrix @ ((a + b) / 2)]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    crop = cv2.warpAffine(gray.astype(np.float32), affine, (270, 220), borderValue=-1)
    residual = crop - cv2.GaussianBlur(crop, (0, 0), 1.25)

    def patch(x, y, w, h):
        region = np.s_[y-h:y+h, x-w:x+w]
        if crop[region].min() < 0:
            raise ValueError("Incomplete face sample")
        return region

    gaps = {}
    for name, offset, y, w, h in (("brow", 50, 88, 19, 6), ("cheek", 55, 145, 16, 12),
                                  ("forehead", 36, 41, 20, 12)):
        # Several brow rows limit sensitivity to the detector's eye-center offset.
        differences = []
        for row in ((79, 84, 89) if name == "brow" else (y,)):
            left, right = [np.median(crop[patch(135 + s * offset, row, w, h)]) for s in (-1, 1)]
            differences.append(abs(left - right))
        gaps[name] = round(float(np.median(differences)), 2)
    nose = crop[patch(135, 130, 24, 23)]
    glare = float(np.percentile(nose, 95) - np.median(nose))
    detail = []
    for x, y in ((80, 149), (190, 149), (135, 45)):
        values = residual[patch(x, y, 14, 11)]
        detail.append(np.median(abs(values - np.median(values))))
    return dict(gaps=gaps, glare=round(glare, 2), detail=float(np.median(detail)),
                shadows=max(gaps.values()) >= 20, sunlight=glare >= 40)


def guidance(prompt, evidence):
    if not evidence:
        return prompt
    if evidence["sunlight"] or evidence["shadows"]:
        regions = [key for key, gap in evidence["gaps"].items() if gap >= 20]
        if evidence["sunlight"]:
            regions.append("nose")
        light = ("Use diffuse frontal fill on the " + ", ".join(regions) +
                 ". Reduce hard sun patches and cast shadows across the face, hair, neck and "
                 "uniform together. Retain soft chin shading and natural cloth folds.")
    else:
        light = "Keep the existing exposure, skin tone and natural facial shading."
    return (prompt + " " + light + " Preserve original fine skin texture, brow hairs, eyelids, "
            "smile lines and jaw shape. Avoid smoothing, whitening or redrawing the face.")


class StudioLightReview:
    """Job-local state. Measurements never grant approval or change pixels."""
    def __init__(self, person):
        self.source = None
        try:
            from pipelines.adaptive_lighting import _face_provider
            self.provider = _face_provider()
            self.face, self.source = self._inspect(person)
        except Exception as exc:
            _LOG.warning("Studio lighting source unavailable (%s)", type(exc).__name__)

    def _inspect(self, image):
        if isinstance(image, Image.Image):
            rgb = np.asarray(image.convert("RGB"))
        else:
            with Image.open(Path(image)) as im:
                rgb = np.asarray(im.convert("RGB"))
        face = self.provider.inspect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if face.status != "observed":
            raise ValueError("Single face required")
        face.embedding = face.embedding.copy()
        return face, _measure(rgb, face.landmarks)

    def finish(self, result):
        flags = []
        report = dict(source=self.source, status="PENDING_HUMAN_REVIEW", flags=flags,
                      threshold=.95, auto_approved=False, delivery=False)
        try:
            if self.source is None:
                raise ValueError("Source unavailable")
            face, after = self._inspect(result)
            score = self.provider.similarity(self.face, face)
            if not np.isfinite(score):
                raise ValueError("Invalid similarity")
            report.update(candidate=after, sface=score)
            if score < .95:
                flags.append("sface_below_0.95")
            if after["sunlight"]:
                flags.append("possible_glare")
            if after["shadows"]:
                flags.append("uneven_light")
            if self.source["detail"] <= .01:
                flags.append("detail_unmeasurable")
            else:
                ratio = after["detail"] / self.source["detail"]
                report["texture_ratio"] = ratio
                if ratio < .70 or ratio > 1.40:
                    flags.append("texture_loss" if ratio < .70 else "excess_texture")
        except Exception as exc:
            _LOG.warning("Studio lighting review unavailable (%s)", type(exc).__name__)
            flags.append("lighting_review_unavailable")
        return report
