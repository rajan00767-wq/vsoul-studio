"""Local image analysis and fallback plans for constrained uniform fitting."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from utils.logger import get_logger

logger = get_logger(__name__)

def make_hair_inspection_crop(image: Image.Image) -> Image.Image:
    """Return a face-centred crop that still contains the complete visible hair.

    The old analysis cropped only by image height, leaving most of the backdrop
    and uniform in the supposedly focused hair pass.  Small clips then occupied
    too few visual tokens for reliable inspection.  Haar is used only to place
    the crop; Qwen-VL remains the authority for all semantic hair findings.
    """
    rgb = image.convert("RGB")
    array = np.asarray(rgb)
    height, width = array.shape[:2]
    face_box: Optional[Tuple[int, int, int, int]] = None
    try:
        cascade = cv2.CascadeClassifier(
            str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
        )
        faces = cascade.detectMultiScale(
            cv2.cvtColor(array, cv2.COLOR_RGB2GRAY),
            scaleFactor=1.08,
            minNeighbors=5,
            minSize=(max(28, width // 14), max(28, height // 14)),
        )
        if len(faces):
            # Prefer the largest central face. Background faces or printed
            # portraits near an edge must not steer the hair crop.
            def face_rank(box: np.ndarray) -> float:
                x, y, w, h = (float(value) for value in box)
                centre_penalty = abs((x + w / 2.0) - width / 2.0) / max(1.0, width)
                return w * h * (1.0 - min(0.7, centre_penalty))

            face_box = tuple(int(value) for value in max(faces, key=face_rank))
    except Exception as exc:
        logger.debug("[UniformVL] Face-centred hair crop fallback: %s", exc)

    if face_box is None:
        # Conservative portrait fallback: remove only narrow side margins and
        # lower torso. It preserves crown, both ears, long hair and shoulders.
        return rgb.crop((
            int(width * 0.04), 0,
            max(1, int(width * 0.96)), max(1, int(height * 0.84)),
        ))

    x, y, face_w, face_h = face_box
    centre_x = x + face_w / 2.0
    crop_left = max(0, int(centre_x - face_w * 1.65))
    crop_right = min(width, int(centre_x + face_w * 1.65))
    crop_top = max(0, int(y - face_h * 1.15))
    crop_bottom = min(height, int(y + face_h * 2.35))
    # Avoid a very narrow crop when the detector sees only the inner face;
    # clips and long side hair commonly sit well beyond that box.
    # Hair flowers, bows and tied ends often sit at the extreme portrait
    # edges.  A 72%-wide face crop kept the eyes/face crisp but could omit the
    # dimmer accessory on one side, causing VL to report a bilateral pair as
    # one object.  Retain nearly the full source width for the focused hair
    # pass; the lower torso is still removed below.
    minimum_width = int(width * 0.96)
    if crop_right - crop_left < minimum_width:
        crop_left = max(0, int(centre_x - minimum_width / 2))
        crop_right = min(width, crop_left + minimum_width)
        crop_left = max(0, crop_right - minimum_width)
    return rgb.crop((crop_left, crop_top, crop_right, crop_bottom))


def make_face_inspection_crop(image: Image.Image) -> Image.Image:
    """Return a tight face/ears crop for identity-trait analysis.

    Wide classroom photographs reduce the face to too few VL visual tokens.
    The full portrait remains available for pose and body context; this crop
    supplies facial maturity, complexion, eyewear reflection and both-ear
    jewelry evidence without asking the model to infer them from clothing.
    """
    rgb = image.convert("RGB")
    array = np.asarray(rgb)
    height, width = array.shape[:2]
    try:
        cascade = cv2.CascadeClassifier(
            str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
        )
        faces = cascade.detectMultiScale(
            cv2.cvtColor(array, cv2.COLOR_RGB2GRAY),
            scaleFactor=1.08,
            minNeighbors=5,
            minSize=(max(28, width // 14), max(28, height // 14)),
        )
        if len(faces):
            def face_rank(box: np.ndarray) -> float:
                x, y, face_w, face_h = (float(value) for value in box)
                centre_penalty = abs((x + face_w / 2.0) - width / 2.0) / max(1.0, width)
                return face_w * face_h * (1.0 - min(.7, centre_penalty))

            x, y, face_w, face_h = (
                int(value) for value in max(faces, key=face_rank)
            )
            return rgb.crop((
                max(0, int(x - face_w * .48)),
                max(0, int(y - face_h * .48)),
                min(width, int(x + face_w * 1.48)),
                min(height, int(y + face_h * 1.52)),
            ))
    except Exception as exc:
        logger.debug("[UniformVL] Face-detail crop fallback: %s", exc)

    hair_crop = make_hair_inspection_crop(rgb)
    crop_w, crop_h = hair_crop.size
    return hair_crop.crop((
        int(crop_w * .16), int(crop_h * .08),
        max(1, int(crop_w * .84)), max(1, int(crop_h * .76)),
    ))


def merge_portrait_pixel_evidence(data: Dict[str, Any], image: Image.Image) -> Dict[str, Any]:
    """Add conservative lighting evidence that does not depend on VL wording."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    height, width = rgb.shape[:2]
    # labels would come from the retired SCHP parser for a face-pixel seed;
    # no commercially-cleared replacement is wired up yet, so this always
    # uses the geometric fallback_region below.
    labels = None
    fallback_region = rgb[
        int(height * .17):int(height * .57),
        int(width * .27):int(width * .73),
    ]
    if labels is not None and int(np.count_nonzero(labels == 13)) >= 128:
        face_pixels = rgb[labels == 13]
    else:
        face_pixels = fallback_region.reshape(-1, 3)
    region = face_pixels.reshape(-1, 1, 3)
    if region.size >= 256:
        lab_l = cv2.cvtColor(region, cv2.COLOR_RGB2LAB)[:, :, 0]
        hsv_s = cv2.cvtColor(region, cv2.COLOR_RGB2HSV)[:, :, 1]
        p20, p95 = np.percentile(lab_l, (20, 95))
        saturation_p80 = float(np.percentile(hsv_s, 80))
        contrast = float(p95 - p20)
        data["measured_light_p20"] = round(float(p20), 2)
        data["measured_light_p95"] = round(float(p95), 2)
        data["measured_light_contrast"] = round(contrast, 2)
        data["measured_light_saturation_p80"] = round(saturation_p80, 2)
        data["measured_sunlight_severity"] = (
            "extreme"
            if p95 >= 198.0 and contrast >= 95.0 and saturation_p80 >= 210.0
            else "hard"
            if p95 >= 185.0 and contrast >= 90.0 and saturation_p80 >= 175.0
            else "normal"
        )
        hard_sun = bool(
            p95 >= 185.0 and contrast >= 90.0 and saturation_p80 >= 175.0
        )
        # Bright silver strands can need local hair correction without the
        # person's face being sunlit. Keep those two facts separate; treating
        # every crown highlight as full-face sunlight made Qwen redraw and
        # beautify otherwise-correct heads.
        hair_hotspot = False
        if labels is not None and int(np.count_nonzero(labels == 2)) >= 128:
            hair_rgb = rgb[labels == 2].reshape(-1, 1, 3)
            hair_l = cv2.cvtColor(hair_rgb, cv2.COLOR_RGB2LAB)[:, :, 0]
            hair_p20, hair_p95 = np.percentile(hair_l, (20, 95))
            hair_hotspot = bool(hair_p95 >= 182.0 and hair_p95 - hair_p20 >= 125.0)
            data["measured_hair_light_contrast"] = round(
                float(hair_p95 - hair_p20), 2,
            )
        data["direct_sunlight_present"] = hard_sun
        data["head_hair_hotspot_present"] = hair_hotspot
        if hard_sun:
            data["head_hair_hotspot_present"] = True
            if str(data.get("sunlight_type") or "").lower() in {"", "none", "unknown"}:
                data["sunlight_type"] = "hard direct sun"
            evidence_text = str(data.get("sunlight_evidence") or "").strip().lower()
            if (
                evidence_text in {"", "none", "unknown", "uncertain"}
                or evidence_text.startswith("no ")
                or "not present" in evidence_text
            ):
                data["sunlight_evidence"] = "high face/crown contrast with saturated directional light"
            existing_regions = str(data.get("sunlight_regions") or "").strip()
            if existing_regions.lower() in {"", "none", "unknown", "uncertain"}:
                existing_regions = "forehead, hairline and crown"
            # Small VL responses sometimes serialize an array into a string.
            # Normalize that representation before it reaches the edit prompt.
            existing_regions = existing_regions.strip("[]")
            region_terms = [
                term.strip().strip("'\"")
                for term in existing_regions.split(",")
                if term.strip().strip("'\"")
            ]
            if not any("face" in term.lower() for term in region_terms):
                region_terms.append("face")
            data["sunlight_regions"] = ", ".join(dict.fromkeys(region_terms))
        elif hair_hotspot:
            data["sunlight_type"] = "localized hair glare"
            data["sunlight_evidence"] = "bright crown strands without measured facial sunlight"
            data["sunlight_regions"] = "hair and crown only"
        else:
            data["sunlight_type"] = "none"
            data["sunlight_evidence"] = "none"
            data["sunlight_regions"] = "none"
    return data


def clean_and_repair_json(text: str) -> Dict[str, Any]:
    """Robustly extract and parse JSON from VL responses, handling code fences, trailing commas, and unclosed braces."""
    if not text or not text.strip():
        raise ValueError("Empty VL response")

    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    candidate = match.group(1) if match else None
    if not candidate:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        candidate = match.group(0) if match else text.strip()

    try:
        parsed = json.loads(candidate)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    cleaned = re.sub(r",\s*([\]}])", r"\1", candidate)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    repaired = cleaned.strip()
    # Deterministic VL occasionally emits valid one-line JSON members but
    # omits the comma between two adjacent lines.  Repair that narrow syntax
    # error before falling back; otherwise Uniform Swap silently receives the
    # generic geometry plan and spends a full diffusion run on the wrong
    # garment/head facts.
    repaired = re.sub(
        r'(?<=[\]}"\deElL])\s*\n\s*(?="[^"\n]+"\s*:)',
        ',\n',
        repaired,
        flags=re.IGNORECASE,
    )
    if repaired.count('"') % 2 != 0:
        repaired += '"'
    open_braces = repaired.count('{') - repaired.count('}')
    if open_braces > 0:
        repaired += '}' * open_braces

    parsed = None
    for attempt in (repaired, candidate, cleaned):
        if not attempt:
            continue
        try:
            parsed = json.loads(attempt, strict=False)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
        # Sanitize unescaped control characters/newlines inside string literals
        sanitized = re.sub(r'[\x00-\x1f\x7f-\x9f]', lambda m: ' ' if m.group(0) in '\r\n\t' else '', attempt)
        try:
            parsed = json.loads(sanitized, strict=False)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

    if isinstance(parsed, dict):
        return parsed
    raise ValueError(f"Could not parse valid JSON from VL response: {text[:200]}")
    raise ValueError(f"Parsed object was not a dictionary: {type(parsed)}")


def flatten_vl_dict(data: Any) -> Dict[str, Any]:
    """Recursively flatten nested dictionaries from VL outputs and format list values as clean strings."""
    if not isinstance(data, dict):
        return {}
    flat: Dict[str, Any] = {}
    for k, v in data.items():
        if isinstance(v, dict):
            sub_flat = flatten_vl_dict(v)
            for sub_k, sub_v in sub_flat.items():
                if sub_k not in flat or flat[sub_k] in (None, "none", "unknown", False, []):
                    flat[sub_k] = sub_v
        else:
            flat[k] = v

    # Normalize list values that should be strings for prompt builders
    for str_key in (
        "hair_accessories",
        "visible_wearables",
        "headwear_description",
        "clothing_description",
        "clothing_color_pattern",
        "clothing_collar",
        "clothing_fasteners",
        "hair_style",
        "hair_color",
        "hair_parting",
        "hair_length",
        "hair_texture",
        "hair_crown_shape",
        "hair_left_side",
        "hair_right_side",
        "hair_ends",
        "hair_fringe",
        "ponytail_side",
        "ponytail_anchor",
        "ponytail_extent",
        "tied_section_count",
        "tied_section_sides",
        "hair_accessory_count",
        "hair_accessory_confidence",
        "hair_accessory_details",
        "glasses_reflection_description",
        "skin_tone",
        "face_shape",
        "eye_description",
        "eyebrow_description",
        "nose_description",
        "mouth_description",
        "earring_description",
        "expression",
        "face_orientation",
        "jewelry_description",
        "shirt_collar",
        "outer_neckline",
        "shirt_color_and_pattern",
        "shirt_primary_color",
        "shirt_secondary_color",
        "shirt_pattern_type",
        "shirt_pattern_scale",
        "outer_primary_color",
        "outer_pattern_type",
        "button_color",
        "outer_garment_color_and_shape",
        "outer_color_under_neutral_light",
        "outer_color_confidence",
        "accent_trim_color",
        "accent_trim_placement",
        "shoulder_trim_present",
    ):
        if str_key in flat and isinstance(flat[str_key], list):
            flat[str_key] = ", ".join(str(item) for item in flat[str_key] if item) or "none"

    return flat


def normalize_hair_accessories(data: Dict[str, Any]) -> Dict[str, Any]:
    """Discard common non-hair objects that VL sometimes labels as clips."""
    value = str(data.get("hair_accessories") or "").strip().lower()
    details = str(data.get("hair_accessory_details") or "").strip().lower()
    raw_hair = data.get("hair_observations_raw")
    if isinstance(raw_hair, dict):
        raw_value = str(raw_hair.get("hair_accessories") or "").strip().lower()
        raw_details = str(raw_hair.get("hair_accessory_details") or "").strip().lower()
        raw_evidence = f"{raw_value} {raw_details}"
        # Some VL responses return a nested accessory object which the JSON
        # flattener exposes as shape/color/side/count instead of placing it in
        # hair_accessories. Preserve that visible evidence rather than letting
        # the empty summary erase real flowers, bows, ribbons or clips.
        raw_shape = str(raw_hair.get("shape") or raw_hair.get("type") or "").strip()
        raw_color = str(raw_hair.get("color") or "").strip()
        raw_side = str(raw_hair.get("side") or "").strip()
        raw_count = raw_hair.get("count")
        recognized_shape = raw_shape.lower() in {
            "flower", "bow", "ribbon", "clip", "barrette", "headband",
            "hair band", "hair tie", "elastic", "scrunchie",
        }
        if recognized_shape and value in {"", "none", "unknown", "uncertain"}:
            try:
                inferred_count = max(1, int(raw_count))
            except (TypeError, ValueError):
                inferred_count = 1
            description = " ".join(
                part for part in (raw_color, raw_shape, f"viewer-{raw_side.lower()}" if raw_side else "")
                if part
            )
            data["hair_accessories"] = raw_shape
            data["hair_accessory_details"] = description or raw_shape
            data["hair_accessory_count"] = inferred_count
            value = raw_shape.lower()
            details = description.lower()
        if any(term in raw_evidence for term in ("earring", "ear ring", "ear stud", "hoop")):
            current_wearables = str(data.get("visible_wearables") or "").strip()
            if not current_wearables or current_wearables.lower() in {"none", "unknown", "uncertain"}:
                data["visible_wearables"] = raw_details if raw_details not in {"", "none", "unknown", "uncertain"} else raw_value
            current_earring = str(data.get("earring_description") or "").strip()
            if not current_earring or current_earring.lower() in {"none", "unknown", "uncertain"}:
                data["earring_description"] = raw_details if raw_details not in {"", "none", "unknown", "uncertain"} else raw_value
    actual_hair_objects = (
        "headband", "hair band", "bow", "ribbon", "clip", "barrette",
        "flower", "elastic", "hair tie", "scrunchie",
    )
    non_hair_wearables = (
        "necklace", "chain", "pendant", "earring", "ear ring", "ear stud",
        "hoop", "bindi", "glasses", "eyeglass", "spectacle",
    )
    # Mixed lists such as "flower; necklace" used to pass merely because one
    # valid hair object was present. That made the necklace part of the hair
    # count and directly instructed Qwen to preserve it. Sanitize each object
    # independently. If any item is removed, leave the count unknown and let
    # the face-free full-hair visual reference provide the literal count.
    value_parts = [
        part.strip() for part in re.split(r"[,;]", value) if part.strip()
    ]
    detail_parts = [
        part.strip() for part in re.split(r"[;]", details) if part.strip()
    ]
    removed_wearables = [
        part for part in value_parts + detail_parts
        if any(term in part for term in non_hair_wearables)
    ]
    valid_value_parts = [
        part for part in value_parts
        if any(term in part for term in actual_hair_objects)
        and not any(term in part for term in non_hair_wearables)
    ]
    valid_detail_parts = [
        part for part in detail_parts
        if any(term in part for term in actual_hair_objects)
        and not any(term in part for term in non_hair_wearables)
    ]
    mixed_accessory_taxonomy = bool(removed_wearables)
    if mixed_accessory_taxonomy:
        data["hair_accessories"] = "; ".join(valid_value_parts) or "none"
        data["hair_accessory_details"] = "; ".join(valid_detail_parts) or "none"
        data["hair_accessory_count"] = "unknown" if valid_value_parts else 0
        data["hair_accessory_confidence"] = "low"
        current_wearables = str(data.get("visible_wearables") or "").strip()
        wearable_additions = [] if current_wearables.lower() in {
            "", "none", "unknown", "uncertain",
        } else [current_wearables]
        wearable_additions.extend(removed_wearables)
        data["visible_wearables"] = "; ".join(dict.fromkeys(wearable_additions))
        removed_earring_details = [
            part for part in removed_wearables
            if any(term in part for term in ("earring", "ear ring", "ear stud", "hoop"))
        ]
        if removed_earring_details:
            current_earring = str(data.get("earring_description") or "").strip().lower()
            if current_earring in {"", "none", "unknown", "uncertain"}:
                # Prefer the most descriptive entry (usually the details field)
                # rather than the generic category from hair_accessories.
                data["earring_description"] = max(
                    removed_earring_details, key=lambda item: len(item.split())
                )
        value = str(data["hair_accessories"]).lower()
        details = str(data["hair_accessory_details"]).lower()
    if value and value not in {"none", "unknown", "uncertain"}:
        if not any(term in value for term in actual_hair_objects):
            # The focused hair pass occasionally identifies a real earring but
            # puts it in the hair-accessory field. Do not silently erase that
            # evidence: move it to the wearable fields used by generation.
            # This remains image-driven and does not invent an accessory for
            # portraits where neither response saw one.
            misplaced = f"{value} {details}"
            if any(term in misplaced for term in ("earring", "ear ring", "ear stud", "hoop")):
                current_wearables = str(data.get("visible_wearables") or "").strip()
                if not current_wearables or current_wearables.lower() in {"none", "unknown", "uncertain"}:
                    data["visible_wearables"] = details if details not in {"", "none", "unknown", "uncertain"} else value
                current_earring = str(data.get("earring_description") or "").strip()
                if not current_earring or current_earring.lower() in {"none", "unknown", "uncertain"}:
                    data["earring_description"] = details if details not in {"", "none", "unknown", "uncertain"} else value
            data["hair_accessories"] = "none"
            data["hair_accessory_details"] = "none"
            data["hair_accessory_count"] = 0
    elif value in {"none", "unknown", "uncertain", ""}:
        # Do not allow a stale count from another response branch to invent an
        # accessory. Preserve explicit uncertain location details for review.
        if not any(term in details for term in actual_hair_objects):
            data["hair_accessory_count"] = 0
            if value == "none":
                data["hair_accessory_details"] = "none"

    # A tie/elastic is not a free-standing crown ornament: it must visibly
    # gather hair into a ponytail, bun, braid or similar tied structure. The VL
    # model occasionally calls two tiny bright crown clips a single "hair tie"
    # even while reporting loose curls and no traceable tail. Do not turn that
    # internally contradictory label into a generation fact. The source pixels
    # remain authoritative and the generator receives the literal head crop.
    value = str(data.get("hair_accessories") or "").strip().lower()
    details = str(data.get("hair_accessory_details") or "").strip().lower()
    tie_claimed = any(term in f"{value} {details}" for term in (
        "hair tie", "elastic", "scrunchie",
    ))
    tied_style = any(term in str(data.get("hair_style") or "").lower() for term in (
        "ponytail", "bun", "braid", "plait", "tied",
    ))
    tail_extent = str(data.get("ponytail_extent") or "").strip().lower()
    concrete_tail = tail_extent not in {
        "", "none", "unknown", "uncertain", "not visible", "not detected",
        "n/a", "not applicable",
    }
    if tie_claimed and not (tied_style or concrete_tail):
        data["hair_accessories"] = "uncertain source hair accessory"
        data["hair_accessory_details"] = (
            "unresolved small source-visible crown accessories; copy literal source pixels"
        )
        data["hair_accessory_count"] = "unknown"
        data["hair_accessory_confidence"] = "low"
    count = data.get("hair_accessory_count")
    try:
        if count is not None:
            data["hair_accessory_count"] = max(0, int(count))
    except (TypeError, ValueError):
        data["hair_accessory_count"] = "unknown"
    confidence = str(data.get("hair_accessory_confidence") or "").strip().lower()
    if confidence not in {"high", "medium", "low"}:
        data["hair_accessory_confidence"] = "low" if "uncertain" in f"{value} {details}" else "unknown"

    # Merge corroborating wearable fields instead of allowing one short VL
    # list to erase another observation. A response may say
    # visible_wearables="earrings" while independently reporting reflections
    # on both eyeglass lenses; both facts describe the same source portrait.
    wearable_text = str(data.get("visible_wearables") or "").strip()
    wearable_terms = [
        term.strip() for term in re.split(r"[,;]", wearable_text)
        if term.strip() and term.strip().lower() not in {"none", "unknown", "uncertain"}
    ]
    reflection_value = data.get("glasses_reflection_present")
    reflection_present = (
        reflection_value is True
        or str(reflection_value or "").strip().lower() in {"true", "yes", "1"}
    )
    reflection_detail = str(data.get("glasses_reflection_description") or "").strip().lower()
    reflection_supported = reflection_present or (
        reflection_detail not in {"", "none", "no", "no reflections", "unknown", "uncertain"}
        and any(term in reflection_detail for term in ("lens", "lenses", "reflection", "glare"))
    )
    if reflection_supported and not any(
        term in item.lower() for item in wearable_terms
        for term in ("glasses", "eyeglass", "spectacle")
    ):
        wearable_terms.append("glasses")
    earring_text = str(data.get("earring_description") or "").strip().lower()
    if (
        earring_text not in {"", "none", "unknown", "uncertain", "source earrings"}
        and not any("earring" in item.lower() or "hoop" in item.lower() for item in wearable_terms)
    ):
        wearable_terms.append("earrings")
    # Prefer the descriptive observation over a generic category introduced by
    # another VL branch.  Keeping both (for example ``earrings`` and ``small
    # silver earrings``) wastes prompt budget and can be interpreted as two
    # different pairs by the image editor.
    if any(
        item.lower() != "earrings" and "earring" in item.lower()
        for item in wearable_terms
    ):
        wearable_terms = [item for item in wearable_terms if item.lower() != "earrings"]
    data["visible_wearables"] = ", ".join(wearable_terms) if wearable_terms else "none"
    return data


def build_portrait_repair_plan(data: Dict[str, Any]) -> Dict[str, Any]:
    """Convert noisy VL observations into one conservative edit contract.

    Semantic labels are useful for locating a defect, but the uploaded pixels
    remain authoritative for identity, hair geometry and jewelry.  This layer
    prevents contradictory labels (for example ``ponytail`` plus no visible
    tail, or a flower described as a bow) from becoming generation facts.
    """
    sunlight = _coerce_bool(data.get("direct_sunlight_present")) or _coerce_bool(
        data.get("head_hair_hotspot_present")
    )
    regions = str(data.get("sunlight_regions") or "").strip()
    if regions.lower() in {"", "none", "unknown", "uncertain"}:
        regions = "the visibly overlit crown, hairline and face" if sunlight else "none"

    style = str(data.get("hair_style") or "").strip()
    ponytail_side = str(data.get("ponytail_side") or "").strip().lower()
    try:
        tied_section_count = max(0, int(data.get("tied_section_count") or 0))
    except (TypeError, ValueError):
        tied_section_count = 0
    tied_section_sides = str(data.get("tied_section_sides") or "").strip().lower()
    left_side = str(data.get("hair_left_side") or "").strip().lower()
    right_side = str(data.get("hair_right_side") or "").strip().lower()
    tied_claim = any(term in style.lower() for term in ("ponytail", "pigtail", "braid", "bun", "tied"))
    # Side fields must describe actual hair geometry. A small model can put an
    # accessory label such as "bow" or "clip" into hair_left_side; that is not
    # evidence for a tied tail and previously made a hallucinated ponytail look
    # trustworthy to generation.
    non_geometry_side_values = {
        "", "none", "unknown", "uncertain", "not visible", "not-visible",
        "bow", "clip", "flower", "ribbon", "barrette", "hair tie", "elastic",
    }
    bilateral_tied_geometry = bool(
        tied_section_count >= 2
        and any(term in tied_section_sides for term in ("both", "bilateral"))
        or (
            tied_section_count >= 2
            and "left" in tied_section_sides
            and "right" in tied_section_sides
        )
    )
    single_tied_geometry = bool(
        tied_section_count == 1
        and any(term in tied_section_sides for term in (
            "left", "right", "center", "back",
        ))
    )
    legacy_tied_geometry = bool(
        ponytail_side not in {
            "", "none", "not visible", "not-visible", "unknown", "uncertain",
        }
        and tied_section_count == 1
    )
    tied_evidence_missing = bool(
        tied_claim
        and not (bilateral_tied_geometry or single_tied_geometry or legacy_tied_geometry)
    )
    tied_geometry_ambiguous = bool(
        tied_claim
        and tied_section_count == 0
        and (
            left_side not in non_geometry_side_values
            or right_side not in non_geometry_side_values
        )
    )
    if tied_geometry_ambiguous:
        tied_evidence_missing = True

    accessory_confidence = str(data.get("hair_accessory_confidence") or "").strip().lower()
    try:
        accessory_count = max(0, int(data.get("hair_accessory_count") or 0))
    except (TypeError, ValueError):
        accessory_count = 0
    accessory_details = str(data.get("hair_accessory_details") or "").strip()
    accessory_terms = ("flower", "bow", "ribbon", "clip", "barrette", "band", "tie", "elastic")
    accessories_trusted = (
        accessory_count > 0
        and accessory_confidence in {"high", "medium"}
        and any(term in accessory_details.lower() for term in accessory_terms)
    )

    conflicts: List[str] = []
    if tied_evidence_missing:
        conflicts.append("tied hairstyle label lacks visible tail geometry")
    raw_hair = data.get("hair_observations_raw")
    raw_accessories = str(raw_hair.get("hair_accessories") or "") if isinstance(raw_hair, dict) else ""
    summary_accessories = str(data.get("hair_accessories") or "")
    if raw_accessories and summary_accessories and raw_accessories.lower() != summary_accessories.lower():
        conflicts.append("hair accessory labels disagree")

    clauses: List[str] = []
    if sunlight:
        clauses.append(
            f"Relight {regions} with soft neutral frontal studio light using this subject's shaded pixels as complexion and hair-color authority; remove direct-sun hot spots, orange/yellow cast, metallic hair glare and paired hard shadows without whitening, tanning, smoothing or changing geometry"
        )
    else:
        clauses.append("Keep the source head lighting and natural skin texture")
    if tied_evidence_missing:
        clauses.append(
            "Hairstyle labels conflict; copy the visible silhouette, part, curls and ends"
        )
    else:
        clauses.append("Copy visible hairstyle geometry without restyling")
    if accessories_trusted:
        clauses.append(
            "Preserve every visible hair accessory at its literal source position; do not trust a numeric count over the pixels"
        )
    else:
        clauses.append("Copy only visible hair accessories; invent none")
    clauses.append(
        "Source pixels override VL wording for facial geometry and ear accessories"
    )

    stable_face_fields = (
        ("face", "face_shape"),
        ("eyes", "eye_description"),
        ("brows", "eyebrow_description"),
        ("nose", "nose_description"),
        ("mouth", "mouth_description"),
    )
    face_observations: List[str] = []
    for label, key in stable_face_fields:
        observation = str(data.get(key) or "").strip()
        if observation.lower() in {
            "", "none", "unknown", "uncertain", "source face shape",
            "source eye geometry",
        }:
            continue
        face_observations.append(f"{label}: {observation[:64]}")
    if face_observations:
        clauses.append(
            "VL identity cues: "
            + "; ".join(face_observations)
        )

    return {
        "repair_required": sunlight,
        "repair_targets": [regions] if sunlight else [],
        "preserve_targets": [
            "face identity and current apparent age",
            "hair silhouette, part, texture and visible ends",
            "hair accessory count and side",
            "ear jewelry pixels",
        ],
        "hair_geometry_trusted": not tied_evidence_missing,
        "hair_accessories_trusted": accessories_trusted,
        "earring_semantics_trusted": False,
        "conflicts": conflicts,
        "prompt": ". ".join(clauses) + ".",
    }


def normalize_uniform_analysis(data: Any) -> Dict[str, Any]:
    """Keep garment-layer context when VL returns objects instead of strings."""
    if not isinstance(data, dict):
        return {}

    def describe(value: Any) -> str:
        if isinstance(value, dict):
            return "; ".join(f"{key.replace('_', ' ')}: {describe(item)}"
                             for key, item in value.items() if item is not None)
        if isinstance(value, list):
            return ", ".join(describe(item) for item in value if item is not None)
        return str(value)

    result = flatten_vl_dict(data)
    descriptions = {
        "garment_components", "shirt_color_and_pattern", "outer_garment_color_and_shape",
        "shirt_collar", "outer_neckline", "button_layout", "button_color",
        "pocket_count", "pocket_placement", "pocket_style",
        "fabric_detail", "construction_detail", "outer_color_under_neutral_light", "outer_color_confidence",
        "accent_trim_placement", "shoulder_trim_present",
    }
    # Preserve canonical fields even inside a response wrapper. Never promote a
    # generic 'color' leaf into another garment's color field.
    def visit(node: Dict[str, Any]) -> None:
        for key, value in node.items():
            if key in descriptions:
                result[key] = describe(value) if value is not None else "unknown"
            elif isinstance(value, dict):
                visit(value)

    visit(data)
    components = str(result.get("garment_components") or "").lower()
    outer_terms = (
        "vest", "waistcoat", "pinafore", "blazer", "jacket", "sweater",
        "cardigan", "coat", "outer garment", "outer layer",
    )
    if components and not any(term in components for term in outer_terms):
        # A contrast collar, placket, cuff or pocket is trim on one shirt, not
        # a separate outer garment. Promoting accent cloth to an outer layer
        # makes Qwen invent shoulder yokes, epaulettes and coloured caps.
        result["outer_garment_color_and_shape"] = "none"
        result["outer_primary_color"] = "none"
        result["outer_pattern_type"] = "none"
        result["outer_color_under_neutral_light"] = "none"
        result["outer_neutral_rgb"] = None
        result["outer_color_confidence"] = "not_applicable"
    # Preserve the literal collar construction reported from the template.
    # A former heuristic rewrote every standing/band collar on a checked shirt
    # into a folded pointed collar. Pattern and trim do not determine collar
    # geometry; that rewrite caused Qwen to replace the uploaded mandarin-style
    # collar with ordinary triangular points in d0bce584.
    return result


def _coerce_bool(value: Any) -> bool:
    """Interpret Qwen-VL boolean fields without treating the string "false" as true."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    return str(value or "").strip().lower() in {"true", "yes", "1", "present"}


def parse_bbox_pixels(bbox: Any, w: int, h: int) -> Optional[Tuple[int, int, int, int]]:
    """Parse bounding box into (x1, y1, x2, y2) pixel integers, handling normalized (0-1, 0-1000) and absolute pixels."""
    if not bbox or not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        vals = [float(v) for v in bbox]
    except (ValueError, TypeError):
        return None

    if max(vals) <= 1.05:
        c0, c1, c2, c3 = [v * 1000.0 for v in vals]
        is_normalized = True
    else:
        c0, c1, c2, c3 = vals
        is_normalized = (max(vals) <= 1000.0 and (w > 1100 or h > 1100))

    if is_normalized:
        y1_norm, y2_norm = min(c0, c2), max(c0, c2)
        x1_norm, x2_norm = min(c1, c3), max(c1, c3)
        x1 = int(round(x1_norm * w / 1000.0))
        x2 = int(round(x2_norm * w / 1000.0))
        y1 = int(round(y1_norm * h / 1000.0))
        y2 = int(round(y2_norm * h / 1000.0))
    else:
        pA = (min(c0, c2), max(c0, c2))
        pB = (min(c1, c3), max(c1, c3))
        if pB[1] > w and pB[1] <= h * 1.05:
            x1, x2 = int(round(pA[0])), int(round(pA[1]))
            y1, y2 = int(round(pB[0])), int(round(pB[1]))
        elif pA[1] > w and pA[1] <= h * 1.05:
            x1, x2 = int(round(pB[0])), int(round(pB[1]))
            y1, y2 = int(round(pA[0])), int(round(pA[1]))
        else:
            x1, x2 = int(round(pA[0])), int(round(pA[1]))
            y1, y2 = int(round(pB[0])), int(round(pB[1]))

    x1 = max(0, min(w - 1, x1))
    x2 = max(0, min(w, x2))
    y1 = max(0, min(h - 1, y1))
    y2 = max(0, min(h, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _rgb_hex(value: np.ndarray) -> str:
    """Format an RGB colour measurement for a prompt without rounding ambiguity."""
    r, g, b = (int(np.clip(channel, 0, 255)) for channel in value[:3])
    return f"#{r:02X}{g:02X}{b:02X}"


def extract_template_visual_evidence(template: Image.Image, components: Optional[str] = None) -> Dict[str, str]:
    """Measure palette anchors from the prepared, unpadded uniform template."""
    rgb = np.asarray(template.convert("RGB"))
    if rgb.size == 0:
        return {}
    height, width = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    yy, xx = np.indices((height, width))
    non_canvas = lab[:, :, 0] < 242
    outer_terms = ("vest", "waistcoat", "pinafore", "blazer", "jacket", "sweater", "cardigan", "coat")
    has_outer = components is None or any(term in str(components).lower() for term in outer_terms)
    outer = non_canvas & (lab[:, :, 0] < 130) & (yy > height * 0.04)
    shirt_area = (xx > width * 0.12) & (xx < width * 0.88) & (yy > height * 0.02)
    shirt = (
        non_canvas
        & shirt_area
        & (lab[:, :, 0] >= 130)
        & (rgb[:, :, 2].astype(np.int16) >= rgb[:, :, 0].astype(np.int16) + 6)
    )
    evidence: Dict[str, str] = {}
    if np.count_nonzero(shirt) >= 100:
        evidence["measured_shirt_base_color"] = _rgb_hex(np.median(rgb[shirt], axis=0))
    if has_outer and np.count_nonzero(outer) >= 100:
        evidence["measured_outer_garment_color"] = _rgb_hex(np.median(rgb[outer], axis=0))
    if evidence:
        evidence["template_palette_evidence"] = "; ".join(
            # This blue-selective mask measures the colored checks, not the
            # white base fabric. Calling it a base color tinted the whole shirt.
            f"{'shirt colored pattern threads (not base fabric)' if key == 'measured_shirt_base_color' else key.removeprefix('measured_').replace('_', ' ')} {value}"
            for key, value in evidence.items()
            if key.startswith("measured_")
        )
    return evidence



class UniformVLAnalyzer:
    def inpaint_badge(
        image: Image.Image,
        badge_bbox: Optional[List[int]] = None,
    ) -> Image.Image:
        """Inpaint school badge/emblem area with surrounding garment fabric using seamless texture blending."""
        if not badge_bbox or len(badge_bbox) != 4:
            return image
        try:
            rgba = image.convert("RGBA")
            arr = np.array(rgba)
            h, w = arr.shape[:2]

            box = parse_bbox_pixels(badge_bbox, w, h)
            if not box:
                return image
            x1, y1, x2, y2 = box

            # Sample fabric to the left of the badge (or right if near left edge)
            if x1 > 40:
                sample_x1, sample_x2 = max(0, x1 - 60), max(0, x1 - 10)
            else:
                sample_x1, sample_x2 = min(w, x2 + 10), min(w, x2 + 60)
            sample_y1, sample_y2 = max(0, y1), min(h, y2)
            fabric_sample = arr[sample_y1:sample_y2, sample_x1:sample_x2, :3]
            if fabric_sample.size == 0:
                mean_color = np.array([30, 40, 55], dtype=np.float32)
                std_color = np.array([6, 6, 8], dtype=np.float32)
            else:
                mean_color = np.mean(fabric_sample, axis=(0, 1))
                std_color = np.std(fabric_sample, axis=(0, 1))

            mask = np.zeros((h, w), dtype=np.uint8)
            center = ((x1 + x2) // 2, min(h - 1, (y1 + y2) // 2 + 12))
            axes = (max(4, (x2 - x1) // 2 + 12), max(4, (y2 - y1) // 2 + 30))
            cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)

            noise = np.random.normal(mean_color, std_color, (h, w, 3)).clip(0, 255).astype(np.uint8)
            mask_f = cv2.GaussianBlur(mask, (11, 11), 0).astype(np.float32) / 255.0
            mask_3d = mask_f[:, :, None]

            rgb = arr[:, :, :3].astype(np.float32)
            blended = rgb * (1.0 - mask_3d) + noise.astype(np.float32) * mask_3d
            arr[:, :, :3] = np.clip(blended, 0, 255).astype(np.uint8)

            logger.info("[UniformVL] Seamlessly inpainted badge in template bbox=[%d, %d, %d, %d]", x1, y1, x2, y2)
            return Image.fromarray(arr)
        except Exception as err:
            logger.warning("[UniformVL] Badge inpainting failed: %s", err)
            return image

    def analyze_portrait(self, image: Image.Image) -> Dict[str, Any]:
        """Build a portrait plan from local pixel evidence."""
        result: Dict[str, Any] = {
            "source_subject_count": 1,
            "crown_near_top_edge": False,
            "hair_edge_risk": "low",
            "direct_sunlight_present": False,
            "head_hair_hotspot_present": False,
            "sunlight_type": "none",
            "sunlight_direction": "none",
            "sunlight_evidence": "none",
            "sunlight_regions": "none",
            "glasses_present": False,
            "glasses_reflection_present": False,
            "glasses_reflection_description": "none",
            "headwear_present": False,
            "headwear_description": "none",
            "hair_style": "copy source-visible hairstyle without reinterpretation",
            "hair_parting": "source hair parting",
            "hair_length": "source hair length",
            "hair_texture": "source hair texture",
            "hair_color": "source-visible hair color under neutral light",
            "hair_crown_shape": "source crown shape",
            "hair_left_side": "source left hair silhouette",
            "hair_right_side": "source right hair silhouette",
            "hair_ends": "source visible hair ends",
            "hair_fringe": "source fringe and loose strands",
            "tied_section_count": 0,
            "tied_section_sides": "unknown",
            "hair_accessories": "copy source-visible hair accessories only",
            "hair_accessory_count": None,
            "hair_accessory_confidence": "unknown",
            "hair_accessory_details": "none",
            "clothing_description": "source clothing",
            "clothing_color_pattern": "source clothing color and pattern",
            "clothing_collar": "source neckline",
            "clothing_fasteners": "source garment details",
            "garment_visibility": "upper garment visible",
            "skin_tone": "source natural skin tone",
            "face_shape": "source face shape",
            "eye_description": "source eye geometry",
            "eyebrow_description": "source eyebrow geometry",
            "nose_description": "source nose geometry",
            "mouth_description": "source mouth geometry",
            "earring_description": "source earrings",
            "face_orientation": "source camera orientation",
            "head_tilt": "uncertain",
            "shoulder_alignment": "uncertain",
            "expression": "source expression",
            "jewelry_description": "visible source jewelry",
            "apparent_age_band": "source apparent age",
            "facial_maturity": "source facial maturity",
            "cheek_fullness": "source cheek fullness",
            "jaw_shape": "source jaw shape",
            "chin_shape": "source chin shape",
            "face_width": "source face width",
            "source": "fallback",
        }
        result = merge_portrait_pixel_evidence(result, image)
        result["portrait_repair_plan"] = build_portrait_repair_plan(result)
        return result

    @staticmethod
    def fallback(person: Image.Image, template: Image.Image) -> Dict[str, Any]:
        width, height = person.size
        result = {
            "pose": "front portrait",
            "torso_visibility": "limited" if height < width * 1.2 else "visible",
            "shoulders_visible": True,
            "head_to_waist_visible": False,
            "template_type": "product cutout",
            "collar_free_tip_count": None,
            "badge_present": False,
            "badge_location": "none",
            "badge_bbox": None,
            "garment_components": ["shirt", "vest"],
            "shirt_color_and_pattern": "checkered shirt",
            "outer_garment_color_and_shape": "unknown outer garment color and shape",
            "outer_color_under_neutral_light": "unknown",
            "outer_neutral_rgb": None,
            "outer_color_confidence": "low",
            "sleeve_length": "unknown",
            "button_layout": "front placket buttons",
            "shirt_collar": "mandarin band collar at neck base",
            "outer_neckline": "V-neck vest",
            "hair_style": "copy source-visible hairstyle without reinterpretation",
            "hair_color": "source-visible hair color under neutral light",
            "hair_crown_shape": "source crown shape",
            "hair_left_side": "source left hair silhouette",
            "hair_right_side": "source right hair silhouette",
            "hair_ends": "source visible hair ends",
            "hair_fringe": "source fringe and loose strands",
            "hair_accessories": "copy source-visible hair accessories only",
            "hair_accessory_count": None,
            "hair_accessory_confidence": "unknown",
            "visible_wearables": "none",
            "gender": "unknown",
            "apparent_age_band": "unknown",
            "glasses_reflection_present": False,
            "glasses_reflection_description": "none",
            "direct_sunlight_present": False,
            "head_hair_hotspot_present": False,
            "sunlight_type": "none",
            "sunlight_direction": "none",
            "sunlight_evidence": "none",
            "sunlight_regions": "none",
            "garment_risks": ["Preserve every visible template layer."],
            "risks": ["Use deterministic face lock and seam-only repair."],
            "source": "geometry fallback",
        }
        result.update(extract_template_visual_evidence(template))
        return result

    def analyze(
        self, person: Image.Image, template: Image.Image, second_image: str = "the required uniform template"
    ) -> Dict[str, Any]:
        """Derive a fitting plan from local image evidence."""
        return self.fallback(person, template)

    def analyze_board(self, board: Image.Image) -> Dict[str, Any]:
        """Build a conservative fallback plan for the fitting board."""
        result = self.fallback(board, board)
        result.update({"collar_anchor_ratio": 0.96, "uniform_scale": 1.0, "fit_confidence": "limited"})
        return result


uniform_vl_analyzer = UniformVLAnalyzer()
