"""Experimental source preparation with source-aspect preservation."""
from dataclasses import dataclass
import math

import numpy as np
from PIL import Image

from school_id_adaptive_framing import conditioning_size, inspect_face
from school_id_photographic_enhancement import Enhancement, diagnostics, enhance
from school_id_face_guard import face_gate


@dataclass(frozen=True)
class SourcePreparation:
    garment_face_heights: float = .50
    minimum_face_gain: float = .07


def plan(image, detector, profile=SourcePreparation()):
    face = inspect_face(detector, image)
    if face_gate(face, output_height=480):
        raise ValueError("Source face failed the existing resolution or visibility gate")
    original_box = [float(v) for v in face.box]
    _, y, _, h = original_box
    # Keep the full image width and top because YuNet alone does not locate the crown or accessories.
    height = min(image.height, max(image.width, math.ceil(y + h*(1+profile.garment_face_heights))))
    box = (0, 0, image.width, height)
    candidate = image.crop(box)

    def measure(source):
        result = source.resize(conditioning_size(source.size), Image.Resampling.LANCZOS)
        observed = inspect_face(detector, result)
        if face_gate(observed, output_height=480):
            raise ValueError("Conditioned face failed the existing gate")
        return result, [float(v) for v in observed.box]

    baseline, baseline_face = measure(image)
    conditioned, candidate_face = measure(candidate)
    gain = candidate_face[3] / baseline_face[3] - 1
    selected = candidate if gain >= profile.minimum_face_gain else image
    exposure = diagnostics(np.asarray(image), face)["cheek_luma_median"]
    options = Enhancement(exposure=min(.22, (105-exposure)/140) if exposure < 90 else 0)
    enhanced_rgb, times = enhance(np.asarray(selected), options)
    enhanced = Image.fromarray(enhanced_rgb)
    return selected, enhanced, {
        "original_size": image.size, "original_face_box": original_box,
        "attempted_box": box, "selected_box": box if selected is candidate else (0, 0, *image.size),
        "baseline_conditioning_size": baseline.size, "baseline_conditioning_face_box": baseline_face,
        "attempted_conditioning_size": conditioned.size, "attempted_conditioning_face_box": candidate_face,
        "attempted_face_height_gain": gain, "selected_crop": selected is candidate,
        "source_cheek_luma_median": exposure, "enhancement": vars(options),
        "enhancement_cpu_seconds": times,
    }
