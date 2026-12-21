"""Job-local verified hair annotation precedence over contradictory VL analysis.

Session 4 root-caused the no_bows failure: VL reported
`visible_tied_hair_geometry: false` and a hallucinated "red hair accessory,
top crown" for a portrait that actually has a single tied-back braid over the
chest and a pink floral bow at chest level. Because no tied evidence survived,
the prompt builder took its negative branch and shipped the literal instruction
"Image 1 has no tied-back hairstyle: do not add a ponytail, pigtail, bun,
braid, plait, hair tie or trailing hair bundle" -- i.e. Qwen was actively told
to delete the real hairstyle.

This module lets a job supply operator-approved masks for that one portrait and
derives the tied-hair facts from the mask geometry and the source pixels under
it, rather than from VL prose. Evidence is bound to the exact source image by a
checksum of its decoded pixels, so a bundle can never leak into another
student's job. Without a bundle every caller keeps its existing behaviour.
"""
from __future__ import annotations

from hashlib import sha256
import io
import json
import logging
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

VERIFIED_HAIR_EVIDENCE_ENV = "VSOUL_VERIFIED_HAIR_EVIDENCE_DIR"
MANIFEST_VERSION = "vsoul-verified-hair-evidence-v1"
MANIFEST_NAME = "manifest.json"
EVIDENCE_LABELS = ("braid", "bow", "earrings", "scalp_hair")

# A braid/ponytail bundle only counts as chest-overlapping once it hangs this
# many face-heights below the chin. Shorter dark regions below the jaw are
# routinely the nape shadow or a dark collar, which is what made the original
# colour/connectivity detectors unreliable here.
CHEST_OVERLAP_FACE_HEIGHTS = 0.5
# Hair pulled back still shows a thin rim beside the temples. Loose hair fills
# most of the lateral band beside the cheek. Measured on the approved scalp
# mask, not inferred from a style word.
SWEPT_BACK_LATERAL_FRACTION = 0.35


class VerifiedHairEvidenceError(ValueError):
    """The supplied bundle does not provably describe this source image."""


def _read(directory: Path, relative: str, expected: str | None = None) -> bytes:
    path = (directory / relative)
    if path.resolve() != path or not path.resolve().is_relative_to(directory):
        raise VerifiedHairEvidenceError("Verified hair artifact escapes the job directory")
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise VerifiedHairEvidenceError(f"Verified hair artifact unreadable: {relative}") from exc
    if expected is not None and sha256(data).hexdigest() != expected:
        raise VerifiedHairEvidenceError(f"Verified hair artifact checksum mismatch: {relative}")
    return data


def load_verified_masks(directory, source_image: Image.Image) -> dict[str, np.ndarray]:
    """Validate bundle provenance against this source image, then return its masks.

    Provenance is the decoded-pixel checksum of the source portrait, so a
    re-encoded copy of the same photograph still validates while a different
    photograph never does.
    """
    directory = Path(directory).resolve()
    manifest = json.loads(_read(directory, MANIFEST_NAME).decode("utf-8"))

    source_rgb = source_image.convert("RGB")
    source_digest = sha256(source_rgb.tobytes()).hexdigest()
    if (manifest.get("version") != MANIFEST_VERSION
            or manifest.get("operator_approved") is not True
            or not str(manifest.get("operator", "")).strip()
            or manifest.get("coordinates") != "native_image_pixels_top_left"):
        raise VerifiedHairEvidenceError("Explicit operator approval is required for hair evidence")
    if manifest.get("source_sha256") != source_digest:
        raise VerifiedHairEvidenceError("Verified hair evidence is bound to a different source image")
    if manifest.get("dimensions") != list(source_rgb.size):
        raise VerifiedHairEvidenceError("Verified hair evidence does not match the source dimensions")

    declared = manifest.get("masks")
    if not isinstance(declared, dict) or not declared:
        raise VerifiedHairEvidenceError("Verified hair evidence declares no masks")
    unknown = set(declared) - set(EVIDENCE_LABELS)
    if unknown:
        raise VerifiedHairEvidenceError(f"Verified hair evidence declares unknown labels: {sorted(unknown)}")

    masks: dict[str, np.ndarray] = {}
    for label, info in declared.items():
        payload = _read(directory, info["file"], info["sha256"])
        with Image.open(io.BytesIO(payload)) as image:
            if image.mode != "L" or image.size != source_rgb.size:
                raise VerifiedHairEvidenceError(f"Expected a native-size grayscale mask for {label}")
            array = np.array(image)
        if not np.isin(array, (0, 255)).all():
            raise VerifiedHairEvidenceError(f"Approved hair masks must be binary: {label}")
        masks[label] = array > 0
    return masks


def _measure_color(pixels_rgb) -> dict:
    """Name the dominant colour of a region from its saturated pixels.

    A mean is the wrong statistic for a patterned ornament: averaging this
    fixture's pink-and-blue floral bow produced a flat "purple", and averaging
    gold jewellery against skin produced "orange". Taking the hue mode of the
    saturated pixels keeps the dominant material colour and separately reports
    whether the region is genuinely multicoloured.
    """
    pixels = np.asarray(pixels_rgb, dtype=np.uint8).reshape(-1, 1, 3)
    hsv = cv2.cvtColor(pixels, cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(int)
    hue, saturation, value = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    saturated = (saturation >= 60) & (value >= 110)
    if not saturated.any():
        median_value = int(np.median(value))
        if median_value < 60:
            return {"name": "black", "multicolour": False}
        if int(np.median(saturation)) < 40:
            return {"name": "white" if median_value > 200 else "grey", "multicolour": False}
        saturated = np.ones_like(hue, dtype=bool)

    dominant = int(np.bincount(hue[saturated], minlength=180).argmax())
    median_value = int(np.median(value[saturated]))
    median_saturation = int(np.median(saturation[saturated]))
    # Circular dispersion of the saturated hues: near 0 for one material,
    # clearly above 0 once a second colour family covers part of the region.
    spread = float(1.0 - abs(np.exp(1j * hue[saturated] * np.pi / 90.0).mean()))

    if 10 <= dominant < 34 and median_value >= 120 and median_saturation < 200:
        name = "gold"
    elif dominant < 8 or dominant >= 170:
        name = "red"
    elif dominant < 20:
        name = "orange"
    elif dominant < 34:
        name = "dark gold"
    elif dominant < 85:
        name = "green"
    elif dominant < 100:
        name = "cyan"
    elif dominant < 130:
        name = "blue"
    elif dominant < 150:
        name = "purple"
    else:
        name = "pink"
    return {"name": name, "multicolour": spread >= 0.15, "dominant_hue": dominant}


def _components(mask: np.ndarray, minimum_pixels: int):
    count, labelled = cv2.connectedComponents(mask.astype(np.uint8))
    for index in range(1, count):
        component = labelled == index
        if int(component.sum()) >= minimum_pixels:
            yield component


def derive_tied_hair_evidence(source_image: Image.Image, masks: dict, face_bbox) -> dict:
    """Measure tied-hair facts from approved masks and the pixels underneath them."""
    x1, y1, x2, y2 = (float(value) for value in list(face_bbox)[:4])
    face_width = max(x2 - x1, 1.0)
    face_height = max(y2 - y1, 1.0)
    face_center_x = (x1 + x2) / 2.0
    rgb = np.asarray(source_image.convert("RGB"))
    height = rgb.shape[0]
    speck_floor = max(64, int(face_width * face_height * 0.002))

    # An ornament tied onto a braid interrupts it: on this fixture the bow cut
    # one plait into three components and it was counted as three tied sections.
    # The fastener bridges the hair it fastens, so sections are counted on the
    # union and only the colours are read from each mask separately.
    blank = np.zeros(rgb.shape[:2], bool)
    section_region = masks.get("braid", blank) | masks.get("bow", blank)

    sections = []
    for component in _components(section_region, speck_floor):
        ys, xs = np.nonzero(component)
        sections.append({
            "side": "viewer-left" if float(xs.mean()) < face_center_x else "viewer-right",
            "below_chin_face_heights": round((float(ys.max()) - y2) / face_height, 3),
            "cropped_by_source_frame": bool(int(ys.max()) >= height - 2),
            "pixels": int(component.sum()),
        })
    sections.sort(key=lambda item: item["pixels"], reverse=True)
    chest_overlapping = [
        item for item in sections
        if item["below_chin_face_heights"] >= CHEST_OVERLAP_FACE_HEIGHTS
    ]
    sides = sorted({item["side"] for item in sections})
    if len(sides) > 1:
        sides_label = "bilateral"
    elif sides:
        sides_label = sides[0]
    else:
        sides_label = "unknown"

    accessories = []
    bow = None
    for component in _components(masks.get("bow", blank), speck_floor):
        ys, xs = np.nonzero(component)
        centroid_y = float(ys.mean())
        if centroid_y >= y2 + face_height * 0.4:
            placement = "chest level"
        elif centroid_y <= y1:
            placement = "top crown"
        else:
            placement = "beside the head"
        measured = _measure_color(rgb[component])
        bow = {
            "color": measured["name"],
            "multicolour": measured["multicolour"],
            "placement": placement,
            "side": "viewer-left" if float(xs.mean()) < face_center_x else "viewer-right",
            "pixels": int(component.sum()),
        }
        bow["description"] = (
            f"{bow['color']}{' multicolour' if bow['multicolour'] else ''} floral "
            f"fabric bow at {placement} on the {bow['side']} tied hair"
        )
        accessories.append(bow["description"])
        break

    earrings = None
    earring_components = list(
        _components(masks.get("earrings", blank), max(16, speck_floor // 8))
    )
    if earring_components:
        union = np.logical_or.reduce(earring_components)
        earrings = {
            "color": _measure_color(rgb[union])["name"],
            "count": len(earring_components),
            "pixels": int(union.sum()),
        }
        accessories.append(f"{earrings['color']} ear studs/earrings on the ear lobe")

    scalp = masks.get("scalp_hair")
    swept_back = None
    lateral_fraction = None
    if scalp is not None and scalp.any():
        band = slice(int(y1 + face_height * 0.25), max(int(y1 + face_height * 0.75), int(y1 + face_height * 0.25) + 1))
        left = scalp[band, max(0, int(x1 - face_width * 0.45)):max(int(x1), 1)]
        right = scalp[band, int(x2):int(x2 + face_width * 0.45)]
        total = left.size + right.size
        if total:
            lateral_fraction = round(float(left.sum() + right.sum()) / total, 4)
            swept_back = lateral_fraction < SWEPT_BACK_LATERAL_FRACTION

    tied_confirmed = bool(chest_overlapping) or (
        bool(sections) and bool(bow) and bow["placement"] != "top crown"
    )
    return {
        "tied_hair_confirmed": tied_confirmed,
        "tied_section_count": len(sections) if tied_confirmed else 0,
        "tied_section_sides": sides_label if tied_confirmed else "unknown",
        "sections": sections,
        "chest_overlapping_sections": len(chest_overlapping),
        "bow": bow,
        "earrings": earrings,
        "accessory_description": "; ".join(accessories) if accessories else "none",
        "scalp_swept_back": swept_back,
        "scalp_lateral_hair_fraction": lateral_fraction,
    }


def _hair_style_phrase(evidence: dict) -> str:
    count = int(evidence["tied_section_count"])
    noun = "tied-back braid" if count == 1 else "tied-back braids"
    phrase = f"{'single' if count == 1 else count} {noun}"
    if evidence["chest_overlapping_sections"]:
        phrase += " brought forward over the chest"
    if evidence.get("scalp_swept_back"):
        phrase = f"swept-back tied scalp hair gathered into a {phrase}"
    return phrase


def apply_verified_hair_precedence(vl_plan: dict, evidence: dict) -> list[str]:
    """Let measured evidence override contradictory VL hairstyle/accessory fields.

    Returns the overridden keys. Nothing is forced when the approved masks do
    not actually confirm tied hair -- a verified loose-hair portrait keeps the
    existing negative instruction.
    """
    overridden = []

    def put(key, value):
        previous = vl_plan.get(key)
        try:
            changed = bool(previous != value)
        except ValueError:
            # Some plan entries hold numpy masks, whose != is elementwise.
            changed = previous is not value
        if changed:
            overridden.append(key)
        vl_plan[key] = value

    put("verified_hair_evidence", True)
    put("verified_tied_hair_confirmed", bool(evidence["tied_hair_confirmed"]))

    if evidence["tied_hair_confirmed"]:
        put("hair_style", _hair_style_phrase(evidence))
        put("visible_tied_hair_geometry", True)
        put("tied_section_count", int(evidence["tied_section_count"]))
        put("tied_section_sides", evidence["tied_section_sides"])
        primary = evidence["sections"][0]
        put("ponytail_side", evidence["tied_section_sides"]
            if int(evidence["tied_section_count"]) == 1 else "not-applicable-bilateral")
        put("ponytail_anchor", "operator-verified nape/behind-ear root")
        put("ponytail_extent", (
            f"{primary['below_chin_face_heights']:.2f} face-heights below the chin on the "
            f"{primary['side']} side, overlapping the chest"
            if primary["below_chin_face_heights"] >= CHEST_OVERLAP_FACE_HEIGHTS else
            f"to the {primary['side']} shoulder"
        ))
        if evidence.get("scalp_swept_back"):
            put("hair_parting", "swept back off the forehead, no loose hair over the cheeks")

    # The crown-accessory reading came from the CV cross-check, not VL prose, so
    # the corrected description has to replace both fields or the hallucinated
    # "red ... top crown" survives into the prompt.
    put("hair_accessories", evidence["accessory_description"])
    put("hair_accessory_details", evidence["accessory_description"])
    put("hair_accessory_count", len([
        part for part in (evidence.get("bow"), evidence.get("earrings")) if part
    ]))
    bow = evidence.get("bow")
    put("cv_hair_accessory_info", {
        "detected": bool(bow or evidence.get("earrings")),
        "pixels": int((bow or {}).get("pixels") or 0),
        "color": (bow or {}).get("color"),
        "placement": (bow or {}).get("placement"),
        "description": evidence["accessory_description"],
        "source": "operator_verified_masks",
    })
    put("cv_hair_accessory_mask", None)
    if (bow or {}).get("placement") == "chest level":
        put("hair_crown_shape", "smooth and flat; the bow is at chest level, not on the crown")
    return overridden


def build_verified_hair_instruction(evidence: dict) -> str:
    """One affirmative sentence group naming only what the masks measured."""
    if not evidence.get("tied_hair_confirmed"):
        return ""
    primary = evidence["sections"][0]
    count = int(evidence["tied_section_count"])
    parts = []
    if evidence.get("scalp_swept_back"):
        parts.append(
            "Image 1's scalp hair is swept back and gathered off the forehead and cheeks: "
            "keep that exact pulled-back scalp shape and centre no new part in it"
        )
    parts.append(
        f"it carries exactly {count} tied hair section(s), the main one on the "
        f"{primary['side']} side"
        + (", brought forward over the chest"
           if primary["below_chin_face_heights"] >= CHEST_OVERLAP_FACE_HEIGHTS else "")
    )
    if count == 1:
        parts.append(
            "there is no second tied section and no loose shoulder-length hair on either side: "
            "do not add, mirror or drape any further hair over the shoulders or chest"
        )
    bow = evidence.get("bow")
    if bow:
        parts.append(
            f"the only hair ornament is a {bow['color']}"
            f"{' multicolour' if bow.get('multicolour') else ''} floral fabric bow at "
            f"{bow['placement']} on the {bow['side']} section; there is no crown ornament"
        )
    earrings = evidence.get("earrings")
    if earrings:
        parts.append(
            f"keep the {earrings['color']} earrings on the ear lobe exactly as in image 1"
        )
    if primary["cropped_by_source_frame"]:
        parts.append(
            "image 1's own frame crops the lower end of that section: "
            "stop it at the frame edge and do not invent a tapered tip"
        )
    return "Verified source hair facts: " + "; ".join(parts) + "."


def build_compact_verified_hair_lock(evidence: dict) -> str:
    """A budget-sized version of the verified facts for the compact prompt.

    The full instruction lives in hair_shape_instruction, which the compact
    dynamic contract does not carry: the positive prompt is already trimmed
    from ~1266 tokens to the 512-token encoder budget, so the facts have to
    ride inside a unit that survives rather than as prose of their own.
    """
    if not evidence.get("tied_hair_confirmed"):
        return ""
    primary = evidence["sections"][0]
    clauses = []
    if evidence.get("scalp_swept_back"):
        clauses.append("scalp hair swept back off the face")
    clauses.append(
        f"one braid at {primary['side']}"
        + (" lying over the chest"
           if primary["below_chin_face_heights"] >= CHEST_OVERLAP_FACE_HEIGHTS else "")
    )
    clauses.append("no loose shoulder-length hair on either side")
    bow = evidence.get("bow")
    if bow:
        clauses.append(
            f"a {bow['color']} floral bow at {bow['placement']} and no crown ornament"
        )
    if evidence.get("earrings"):
        clauses.append(f"{evidence['earrings']['color']} earrings kept on the ear lobe")
    text = "VERIFIED SOURCE HAIR: " + "; ".join(clauses) + ". "
    if primary["cropped_by_source_frame"]:
        text += "Image 1's frame cuts the braid's lower end: stop it at the frame edge, do not invent a tip. "
    return text


def resolve_verified_hair_evidence(source_image: Image.Image, face_bbox, directory=None):
    """Env-driven entry point. Returns None (and logs) when nothing is verified.

    Never raises: a missing, stale or cross-job bundle must leave the existing
    VL-driven behaviour untouched rather than failing a student's job.
    """
    directory = directory or os.environ.get(VERIFIED_HAIR_EVIDENCE_ENV, "").strip()
    if not directory:
        return None
    try:
        masks = load_verified_masks(directory, source_image)
        evidence = derive_tied_hair_evidence(source_image, masks, face_bbox)
    except (VerifiedHairEvidenceError, OSError, ValueError, TypeError, KeyError) as exc:
        logger.warning("[VERIFIED_HAIR_EVIDENCE] Ignoring unusable bundle %s: %s", directory, exc)
        return None
    evidence["provenance"] = f"operator-verified hair masks {Path(directory).name}"
    logger.info(
        "[VERIFIED_HAIR_EVIDENCE] tied=%s sections=%d sides=%s accessories=%s swept_back=%s",
        evidence["tied_hair_confirmed"], evidence["tied_section_count"],
        evidence["tied_section_sides"], evidence["accessory_description"],
        evidence["scalp_swept_back"],
    )
    return evidence
