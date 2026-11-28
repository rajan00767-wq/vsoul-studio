"""V13.3.13 §3-4 — staged, high-recall accessory discovery (opt-in experiment).

Why a redesign rather than a threshold tweak
--------------------------------------------
Measured: ~95% of the accessory pixels lost under translation NEVER BECOME
CANDIDATES (4,999 of 5,255 px). Candidate recall is 0.7979 at baseline and
collapses to 0.5447 after a 25x20 px shift. Ownership filtering can touch at
most the remaining ~5%, so the defect lives in discovery.

The spec forbids fixing this by inflating dilation, relaxing hair overlap or
widening distance-to-hair limits — all of which previously caused garment
leakage. So discovery is rebuilt as explicit stages with a different principle:

    hair overlap is EVIDENCE, not a PREREQUISITE.

A genuine bow may cover the hair it is tied to, extend past the silhouette, or
sit almost entirely off it (see `pos_minimal_hair_overlap`). Requiring overlap
is what loses it. Instead, several independent weak cues are accumulated per
component, and ownership is decided on the balance of evidence, with garment
continuity as an explicit *negative* cue so colourful clothing cannot win.

Stages (§3), each independently measurable:
  1. semantic evidence construction   `build_evidence`
  2. high-recall candidate discovery  `discover_candidates`
  3. component-level ownership        `classify_components`
  4. boundary refinement              `refine_boundaries`
  5. final source-preserving alpha    `compose_alpha`
  6. RGB quality validation           caller's responsibility (quality_validator)

Deliberate non-goals
--------------------
- No colour rule that assumes accessories are vibrant. Dark bows, white ribbons
  and multicoloured florals must all work, so saturation is only ever one cue
  among several and is never sufficient alone.
- No fabricated confidence. SCHP exposes true softmax; BiSeNet does not, so its
  hard labels are used as hard labels. Measured and documented, not invented.
- BiRefNet alpha is foreground SUPPORT only, never accessory ownership.
- No PA_04 colours, coordinates or hairstyles. All geometry is a ratio of
  measured face size.

This module performs no model inference; it consumes already-computed semantic
evidence, so it is fully unit-testable on CPU.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Confidence bands for SCHP's true softmax. Pixels between the bands are
# genuinely uncertain and are where accessories most often live.
HAIR_CONF_HIGH = 0.80
HAIR_CONF_LOW = 0.15
GARMENT_CONF_HIGH = 0.80

# Evidence weights. Positive cues support accessory ownership; negative cues
# support garment ownership. Tuned on the synthetic fixture suite, NOT on PA_04.
W_TOUCHES_HAIR = 1.0
W_INSIDE_HAIR_BAND = 1.0
W_UNCERTAIN_SEMANTICS = 0.8
W_RGB_BOUNDARY = 0.7
W_COMPACT = 0.5
W_OFF_HAIR_EXTENSION = 0.6
W_GARMENT_CONTINUITY = -1.6
W_GARMENT_COLOUR_MATCH = -1.4
W_DEEP_IN_GARMENT = -1.0
W_MEDIAL_TORSO = -1.2
# V13.3.13 §3: texture continuity into the surroundings, and membership of the
# garment's repeating lattice. Both are NEGATIVE-ONLY cues, which is the whole
# point: a checked SHIRT's pattern continues past any one check square, while a
# checked BOW's pattern stops at the bow's boundary. An accessory is therefore
# never penalised for carrying a repeating pattern of its own.
W_PATTERN_CONTINUITY = -1.5
W_LATTICE_MEMBERSHIP = -1.0
# V13.3.13 §4: bare skin is decisive evidence AGAINST accessory ownership, and
# is weighted to dominate: a region that is mostly skin cannot be an ornament,
# however well it scores on hair contact or boundary strength.
W_SKIN_CONTENT = -3.0
# Continuity below this is evidence of a distinct object, not of garment.
PATTERN_CONTINUITY_FLOOR = 0.55

ACCEPT_SCORE = 1.2
UNCERTAIN_SCORE = 0.5


@dataclass
class Evidence:
    """Stage 1 output: the semantic fields discovery is allowed to consult."""

    rgb: np.ndarray
    hair_high: np.ndarray          # confident hair
    hair_uncertain: np.ndarray     # ambiguous hair band
    garment_high: np.ndarray       # confident garment
    ambiguous_fg: np.ndarray       # foreground that is neither confidently
    foreground: np.ndarray         # BiRefNet support only
    # Garment-labelled foreground near hair: an accessory resting on clothing
    # lands here, so it must stay eligible for candidacy (§5).
    garment_contested: np.ndarray
    face: np.ndarray
    neck: np.ndarray
    # Skin-coloured foreground anywhere, not just the labelled face/neck. An
    # accessory is never bare skin, and exposed chest/shoulder skin outside the
    # face and neck masks was being accepted as one (§4).
    skin: np.ndarray
    face_center: Tuple[float, float]
    face_height: float
    face_width: float
    chin_y: float
    probabilities_available: bool
    diagnostics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Component:
    """A candidate object with its accumulated evidence."""

    index: int
    mask: np.ndarray
    area: int
    centroid: Tuple[float, float]
    bbox: Tuple[int, int, int, int]
    median_rgb: Tuple[int, int, int]
    score: float = 0.0
    verdict: str = "pending"  # accepted | rejected | uncertain
    cues: Dict[str, float] = field(default_factory=dict)
    reason: str = ""


def _ellipse(k: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


# ───────────────────────── stage 1: evidence ─────────────────────────

def build_evidence(
    rgb: np.ndarray,
    hair_mask: np.ndarray,
    garment_mask: np.ndarray,
    face_mask: np.ndarray,
    neck_mask: Optional[np.ndarray],
    face_center: Tuple[float, float],
    face_height: float,
    face_width: float,
    chin_y: float,
    hair_prob: Optional[np.ndarray] = None,
    garment_prob: Optional[np.ndarray] = None,
    foreground_alpha: Optional[np.ndarray] = None,
) -> Evidence:
    """Construct confidence bands from whatever evidence genuinely exists.

    When SCHP probabilities are supplied, the high/uncertain bands come from the
    real softmax. When they are not, the bands degrade to morphological proxies
    (eroded core = confident, boundary ring = uncertain) and
    `probabilities_available` records that, so a consumer can tell a measured
    confidence from a geometric stand-in. No confidence value is invented from a
    hard label and then presented as a probability.
    """
    h, w = rgb.shape[:2]
    hair_mask = hair_mask.astype(bool)
    garment_mask = garment_mask.astype(bool)
    probs_available = hair_prob is not None

    if hair_prob is not None:
        hair_high = hair_prob >= HAIR_CONF_HIGH
        hair_uncertain = (hair_prob > HAIR_CONF_LOW) & (hair_prob < HAIR_CONF_HIGH)
    else:
        hair_high = cv2.erode(hair_mask.astype(np.uint8), _ellipse(7)) > 0
        hair_uncertain = (cv2.dilate(hair_mask.astype(np.uint8), _ellipse(9)) > 0) & ~hair_high

    if garment_prob is not None:
        garment_high = garment_prob >= GARMENT_CONF_HIGH
    else:
        garment_high = cv2.erode(garment_mask.astype(np.uint8), _ellipse(7)) > 0

    fg = (foreground_alpha > 80) if foreground_alpha is not None else (hair_mask | garment_mask | face_mask.astype(bool))

    # Ambiguous foreground means "the models do not claim this pixel", not
    # "this pixel is near a class boundary".
    #
    # Without real probabilities the high-confidence bands are EROSIONS, so
    # `fg & ~hair_high & ~garment_high` is dominated by the erosion rings of
    # hair and garment. Measured on the negative fixtures, every one of the
    # 5,563 "ambiguous" pixels was such a ring (3,331 hair, 2,232 garment, 0
    # genuinely unlabelled), which handed a strong positive cue to plain
    # garment boundaries and leaked ~30k px. Subtract the full hard masks, not
    # just the confident cores.
    claimed = hair_mask | garment_mask | face_mask.astype(bool)
    if neck_mask is not None:
        claimed = claimed | neck_mask.astype(bool)
    ambiguous_fg = fg & ~claimed

    # V13.3.13 §5: semantic garment membership must NOT be an unconditional veto.
    #
    # Measured on PA_04: the floral bow rests ON the dress, so SCHP labels it
    # clothing. With `ambiguous_fg = fg & ~claimed` alone, every bow pixel was
    # excluded from candidacy before ownership could speak, and the bow ROI
    # collapsed from 13,594 px to 316 px — the bow was destroyed, not cleaned.
    #
    # `garment_contested` marks garment-labelled foreground that sits near hair,
    # i.e. where an accessory could legitimately be mislabelled as clothing. It
    # is a DISCOVERY aid only: these pixels still have to win on ownership
    # evidence, so a plain dress adjacent to a braid is not admitted on this
    # basis alone.
    hair_reach = cv2.dilate(hair_mask.astype(np.uint8), _ellipse(31)) > 0
    garment_contested = fg & garment_mask & hair_reach & ~face_mask.astype(bool)
    if neck_mask is not None:
        garment_contested &= ~neck_mask.astype(bool)

    # V13.3.13 §3/§4: skin evidence, independent of the face/neck labels.
    #
    # Measured defect: Configuration G accepted a 4,727 px subregion of bare
    # chest skin as an accessory (source RGB [216,156,124] pasted over the
    # candidate's navy vest [32,35,58]), producing the irregular skin patch on
    # the uniform. Nothing in discovery or ownership tested for skin at all —
    # the face and neck masks did not cover exposed chest, so that skin was
    # eligible.
    #
    # Luminance is required alongside chroma: a chroma-only YCrCb test puts dark
    # brown hair (Cr~138, Cb~120) inside the skin range, which mislabelled 52.6%
    # of the hair mask as skin when I first measured this.
    # Bounds measured from real samples rather than taken from a generic range.
    # A loose Cr>=135 / Cb<=130 window also matched WHITE fabric: a bow's white
    # check squares (252,240,230 -> Cr 135, Cb 121) and a white ribbon
    # (246,246,242 -> Cr 128, Cb 126) were classified as skin, deleting 69% of
    # a genuine patterned bow. Real skin here sits at Cr 150-164, Cb 99-109;
    # whites sit at Cr <= 135, Cb >= 120. The tightened window separates them,
    # and the luminance cap excludes near-white fabric outright.
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    Y, Cr, Cb = ycc[:, :, 0], ycc[:, :, 1], ycc[:, :, 2]
    skin = (Y > 90) & (Y < 225) & (Cr >= 142) & (Cr <= 175) & (Cb >= 85) & (Cb <= 118)
    skin &= fg
    # An accessory lying ON skin is possible, so skin that is also confident
    # hair or already-claimed accessory territory is not treated as bare skin.
    skin &= ~hair_mask
    garment_contested &= ~skin

    return Evidence(
        rgb=rgb,
        hair_high=hair_high,
        hair_uncertain=hair_uncertain,
        garment_high=garment_high,
        ambiguous_fg=ambiguous_fg,
        foreground=fg,
        garment_contested=garment_contested,
        face=face_mask.astype(bool),
        neck=(neck_mask.astype(bool) if neck_mask is not None else np.zeros((h, w), bool)),
        skin=skin,
        face_center=face_center,
        face_height=float(face_height),
        face_width=float(face_width),
        chin_y=float(chin_y),
        probabilities_available=probs_available,
        diagnostics={
            "hair_high_px": int(hair_high.sum()),
            "hair_uncertain_px": int(hair_uncertain.sum()),
            "garment_high_px": int(garment_high.sum()),
            "garment_contested_px": int(garment_contested.sum()),
            "skin_px": int(skin.sum()),
            "ambiguous_fg_px": int(ambiguous_fg.sum()),
            "probabilities_available": probs_available,
        },
    )


# ──────────────────── stage 2: high-recall discovery ────────────────────

def discover_candidates(ev: Evidence) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Propose anything that MIGHT be an accessory. Recall first; precision later.

    Crucially this does NOT require hair contact. It unions several independent
    detectors so an accessory need satisfy only one of them:

      a) semantic disagreement — foreground that is confidently neither hair nor
         garment, which is where an unmodelled object lands
      b) local RGB boundary — a closed region whose colour differs from BOTH the
         surrounding hair and the surrounding garment
      c) hair-band anomaly — pixels inside/near hair whose colour does not match
         the hair's own distribution

    Colour is used as *difference from context*, never as "is it saturated", so
    dark and white accessories are found as readily as vivid ones.
    """
    rgb = ev.rgb
    h, w = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    # (a) semantic disagreement
    cue_semantic = ev.ambiguous_fg.copy()

    # Reference colour distributions, measured from confident regions only.
    def ref_lab(mask: np.ndarray) -> Optional[np.ndarray]:
        if mask.sum() < 50:
            return None
        return np.median(lab[mask], axis=0)

    hair_ref = ref_lab(ev.hair_high)
    garment_ref = ref_lab(ev.garment_high)

    def dist_to(ref: Optional[np.ndarray]) -> np.ndarray:
        if ref is None:
            return np.full((h, w), 1e6, dtype=np.float32)
        return np.linalg.norm(lab - ref[None, None, :], axis=2)

    d_hair = dist_to(hair_ref)
    d_garment = dist_to(garment_ref)

    # (b) differs from both contexts, inside the foreground.
    # Includes garment-labelled pixels near hair (§5): an accessory lying on
    # clothing is labelled clothing, and excluding it here destroyed the PA_04
    # floral bow. Ownership still has to accept it.
    colour_zone = (ev.foreground | ev.garment_contested) & ~ev.face & ~ev.neck
    cue_colour = colour_zone & (d_hair > 22.0) & (d_garment > 22.0)

    # (c) anomaly within the hair region itself (a bow sitting ON the hair).
    # Must EXCLUDE confident hair: including it meant the hair mass itself
    # became one giant candidate that merged with every real accessory, so
    # ownership then scored an inseparable hair+accessory+garment blob.
    hair_zone = cv2.dilate((ev.hair_high | ev.hair_uncertain).astype(np.uint8), _ellipse(9)) > 0
    cue_hair_anomaly = hair_zone & (d_hair > 26.0) & ~ev.hair_high & ~ev.face & ~ev.neck

    candidates = (cue_semantic | cue_colour | cue_hair_anomaly) & (
        ev.foreground | ev.garment_contested
    )
    candidates &= ~ev.face & ~ev.neck
    # Never propose confidently-classified hair or garment as an accessory; an
    # accessory is by definition something those classes do not already explain.
    candidates &= ~ev.hair_high
    # Nor bare skin: an accessory is never exposed skin, and accepting chest
    # skin pasted the source over the replacement uniform (§3).
    candidates &= ~ev.skin

    # Close small gaps so one physical object is one component, without the
    # aggressive dilation the spec rules out (this does not grow the silhouette
    # outward on net; it joins what is already nearly joined).
    candidates = cv2.morphologyEx(candidates.astype(np.uint8), cv2.MORPH_OPEN, _ellipse(3)) > 0
    candidates = cv2.morphologyEx(candidates.astype(np.uint8), cv2.MORPH_CLOSE, _ellipse(5)) > 0

    diag = {
        "cue_semantic_px": int(cue_semantic.sum()),
        "cue_colour_px": int(cue_colour.sum()),
        "cue_hair_anomaly_px": int(cue_hair_anomaly.sum()),
        "candidates_px": int(candidates.sum()),
        "hair_ref_lab": None if hair_ref is None else [round(float(v), 1) for v in hair_ref],
        "garment_ref_lab": None if garment_ref is None else [round(float(v), 1) for v in garment_ref],
    }
    return candidates, diag


# ──────────────── stage 3: component-level ownership ────────────────

def _iter_regions(
    ev: Evidence,
    candidates: np.ndarray,
    min_area: int,
    enable_partitioning: bool,
):
    """Yield (mask, index) for each independently ownable region.

    With partitioning off this is one region per connected component, the
    V13.3.13 behaviour. With it on, mixed-ownership components are split first
    (§4), so a bow resting on a dress is scored on its own evidence instead of
    inheriting the dress's.
    """
    if enable_partitioning:
        from pipelines.uniform_swap.candidate_partitioning import partition_candidates

        hair_any = ev.hair_high | ev.hair_uncertain
        subs, diag = partition_candidates(
            ev.rgb, candidates, hair_mask=hair_any, min_component_area=min_area
        )
        # Record before yielding: a generator's trailing statements never run
        # if the consumer stops early.
        ev.diagnostics["partitioning"] = diag
        for i, s in enumerate(subs):
            yield s.mask, i
        return

    n, labels, stats, _ = cv2.connectedComponentsWithStats(candidates.astype(np.uint8))
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            continue
        yield labels == i, i


def classify_components(
    ev: Evidence,
    candidates: np.ndarray,
    min_area: int = 60,
    max_area_ratio: float = 0.25,
    enable_texture_evidence: bool = True,
    enable_partitioning: bool = False,
) -> List[Component]:
    """Decide ownership per connected object on the balance of evidence.

    Hair contact is one positive cue. Garment continuity is a strong negative
    cue: an object that is colour-continuous with the surrounding garment, or
    that merely extends the garment region, is clothing no matter how colourful.
    """
    h, w = ev.rgb.shape[:2]
    lab = cv2.cvtColor(ev.rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    hair_any = ev.hair_high | ev.hair_uncertain
    hair_dil = cv2.dilate(hair_any.astype(np.uint8), _ellipse(13)) > 0
    garment_dil = cv2.dilate(ev.garment_high.astype(np.uint8), _ellipse(13)) > 0
    dist_to_hair = cv2.distanceTransform((~hair_any).astype(np.uint8), cv2.DIST_L2, 5)

    def ref_lab(mask: np.ndarray) -> Optional[np.ndarray]:
        return np.median(lab[mask], axis=0) if mask.sum() >= 50 else None

    garment_ref = ref_lab(ev.garment_high)
    fcx, _fcy = ev.face_center
    fw, fh = ev.face_width, ev.face_height
    max_area = int(max_area_ratio * h * w)

    out: List[Component] = []
    for comp, i in _iter_regions(ev, candidates, min_area, enable_partitioning):
        area = int(comp.sum())
        if area < min_area or area > max_area:
            continue
        rys, rxs = np.where(comp)
        cx, cy = float(rxs.mean()), float(rys.mean())
        med = np.median(ev.rgb[comp], axis=0).astype(int)
        comp_lab = np.median(lab[comp], axis=0)

        cues: Dict[str, float] = {}

        # ── positive cues ──
        touches = bool((comp & hair_dil).any())
        cues["touches_hair"] = W_TOUCHES_HAIR if touches else 0.0

        inside_frac = float((comp & hair_any).sum()) / area
        cues["inside_hair_band"] = W_INSIDE_HAIR_BAND * min(1.0, inside_frac * 2.0)

        unc_frac = float((comp & ev.ambiguous_fg).sum()) / area
        cues["uncertain_semantics"] = W_UNCERTAIN_SEMANTICS * min(1.0, unc_frac * 1.5)

        # Local RGB boundary: a real object has a crisp edge against its context.
        ring = (cv2.dilate(comp.astype(np.uint8), _ellipse(7)) > 0) & ~comp
        if ring.sum() > 20:
            ring_lab = np.median(lab[ring], axis=0)
            edge = float(np.linalg.norm(comp_lab - ring_lab))
            cues["rgb_boundary"] = W_RGB_BOUNDARY * min(1.0, edge / 30.0)
        else:
            cues["rgb_boundary"] = 0.0

        # Compactness: ornaments are blob-like; garment regions are extended.
        # Geometry from the region's own mask: with partitioning enabled `i`
        # indexes a subregion, not a connected component, so component stats
        # would describe the wrong object.
        bx0, bx1 = int(rxs.min()), int(rxs.max())
        by0, by1 = int(rys.min()), int(rys.max())
        bw, bh = bx1 - bx0 + 1, by1 - by0 + 1
        fill = area / float(max(1, bw * bh))
        extent_ratio = max(bw, bh) / float(max(1, min(bw, bh)))
        cues["compact"] = W_COMPACT * min(1.0, fill * 1.4) * (1.0 if extent_ratio < 6 else 0.3)

        # An accessory legitimately extends past the hair silhouette.
        off_hair = float((comp & ~hair_any & ~ev.garment_high).sum()) / area
        cues["off_hair_extension"] = W_OFF_HAIR_EXTENSION * min(1.0, off_hair * 1.5) if touches else 0.0

        # ── negative cues ──
        # V13.3.13 §5: an accessory RESTING ON clothing is labelled clothing, so
        # raw garment overlap cannot be charged at full weight. But discounting
        # it entirely inside the contested band also excused a checked shirt's
        # own squares (measured: both checked negatives leaked again). Contested
        # overlap is therefore charged at a REDUCED weight rather than zero, and
        # the texture cues below carry the burden of separating an ornament on
        # cloth from cloth on cloth.
        g_frac = float((comp & ev.garment_high).sum()) / area
        g_contested = float((comp & ev.garment_high & ev.garment_contested).sum()) / area
        g_open = max(0.0, g_frac - g_contested)
        cues["garment_continuity"] = W_GARMENT_CONTINUITY * (g_open + 0.35 * g_contested)

        if garment_ref is not None:
            gd = float(np.linalg.norm(comp_lab - garment_ref))
            # Colour-continuous with the garment => it IS the garment, however vivid.
            cues["garment_colour_match"] = W_GARMENT_COLOUR_MATCH * max(0.0, 1.0 - gd / 24.0)
        else:
            cues["garment_colour_match"] = 0.0

        deep = float((comp & (dist_to_hair > 0.10 * fh)).sum()) / area
        cues["deep_in_garment"] = W_DEEP_IN_GARMENT * deep * (1.0 if g_frac > 0.25 else 0.3)

        medial = abs(cx - fcx) < 0.30 * fw and cy > ev.chin_y + 0.15 * fh
        cues["medial_torso"] = W_MEDIAL_TORSO if (medial and g_frac > 0.3) else 0.0

        # Bare skin content: decisive against accessory ownership (§4).
        skin_frac = float((comp & ev.skin).sum()) / area
        cues["skin_content"] = W_SKIN_CONTENT * skin_frac

        # ── texture cues (negative only, §3) ──
        # These answer "is this region a tile of its surroundings?", never
        # "does this region contain a pattern?". A patterned bow scores low
        # continuity because its pattern stops at its boundary.
        if enable_texture_evidence:
            from pipelines.uniform_swap.texture_evidence import (
                lattice_membership,
                pattern_continuity,
            )

            gray = cv2.cvtColor(ev.rgb, cv2.COLOR_RGB2GRAY)
            pc = pattern_continuity(gray, comp)
            if pc["measurable"] and pc["continuity"] > PATTERN_CONTINUITY_FLOOR:
                # Scale from the floor to 1.0 so only genuine continuation bites.
                excess = (pc["continuity"] - PATTERN_CONTINUITY_FLOOR) / (
                    1.0 - PATTERN_CONTINUITY_FLOOR
                )
                cues["pattern_continuity"] = W_PATTERN_CONTINUITY * float(excess)
            else:
                cues["pattern_continuity"] = 0.0

            lm = lattice_membership(gray, comp, ev.garment_high)
            cues["lattice_membership"] = (
                W_LATTICE_MEMBERSHIP * float(lm["membership"]) if lm["measurable"] else 0.0
            )
        else:
            cues["pattern_continuity"] = 0.0
            cues["lattice_membership"] = 0.0

        score = float(sum(cues.values()))
        if score >= ACCEPT_SCORE:
            verdict, reason = "accepted", "evidence balance favours accessory"
        elif score >= UNCERTAIN_SCORE:
            verdict, reason = "uncertain", "mixed evidence; requires human review"
        else:
            verdict, reason = "rejected", "evidence balance favours original garment"

        out.append(Component(
            index=i, mask=comp, area=area, centroid=(cx, cy),
            bbox=(bx0, by0, bw, bh),
            median_rgb=(int(med[0]), int(med[1]), int(med[2])),
            score=round(score, 3), verdict=verdict,
            cues={k: round(v, 3) for k, v in cues.items()}, reason=reason,
        ))
    return out


# ──────────────── stage 4: boundary refinement ────────────────

def refine_boundaries(ev: Evidence, components: List[Component]) -> np.ndarray:
    """Trim accepted components back to their own colour support.

    This removes bleed into the garment WITHOUT the blanket distance-stripping
    that previously cut genuine bows: a pixel is dropped only if it is both
    confidently garment AND colour-continuous with the garment.
    """
    h, w = ev.rgb.shape[:2]
    lab = cv2.cvtColor(ev.rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    garment_ref = (
        np.median(lab[ev.garment_high], axis=0) if ev.garment_high.sum() >= 50 else None
    )
    out = np.zeros((h, w), dtype=bool)
    for c in components:
        if c.verdict != "accepted":
            continue
        m = c.mask.copy()
        if garment_ref is not None:
            d = np.linalg.norm(lab - garment_ref[None, None, :], axis=2)
            # V13.3.13 §5: strip only pixels that are BOTH confidently garment
            # AND colour-continuous with it. A floral bow on a floral dress
            # shares a palette, so a tighter colour radius is used here than the
            # discovery threshold, and contested pixels the component won on
            # evidence are never stripped purely for being labelled garment.
            bleed = m & ev.garment_high & ~ev.garment_contested & (d < 16.0)
            m &= ~bleed
        m &= ~ev.face & ~ev.neck
        if m.sum() >= 20:
            out |= m
    return out


# ──────────────── stage 5: source-preserving alpha ────────────────

def compose_alpha(
    ev: Evidence, accessory_mask: np.ndarray, feather_px: int = 2
) -> np.ndarray:
    """Build the accessory alpha, clipped to real foreground support.

    Feathering is minimal and clipped to the discovered mask dilated by the same
    radius: the spec forbids blindly increasing Gaussian feathering, and an
    unclipped blur would pull background into the composite.
    """
    m = accessory_mask.astype(np.uint8) * 255
    if feather_px > 0:
        k = 2 * feather_px + 1
        blurred = cv2.GaussianBlur(m, (k, k), 0)
        limit = cv2.dilate(accessory_mask.astype(np.uint8), _ellipse(k)) > 0
        m = np.where(limit, blurred, 0).astype(np.uint8)
    return np.where(ev.foreground, m, 0).astype(np.uint8)


# ──────────────── orchestration ────────────────

def run(
    ev: Evidence,
    enable_confidence_fusion: bool = True,
    enable_independent_discovery: bool = True,
    enable_refined_ownership: bool = True,
    enable_texture_evidence: bool = True,
    enable_partitioning: bool = False,
) -> Dict[str, Any]:
    """Run the staged pipeline. Flags exist so §6 can ablate each stage.

    - `enable_independent_discovery` False: candidates must touch hair, i.e. the
      legacy prerequisite, for an A/B against the current behaviour.
    - `enable_refined_ownership` False: accept any candidate touching hair
      without evidence scoring.
    """
    candidates, diag = discover_candidates(ev)

    if not enable_independent_discovery:
        hair_dil = cv2.dilate(
            (ev.hair_high | ev.hair_uncertain).astype(np.uint8), _ellipse(13)
        ) > 0
        n, lbl = cv2.connectedComponents(candidates.astype(np.uint8))[:2]
        keep = np.zeros_like(candidates)
        for i in range(1, n):
            c = lbl == i
            if (c & hair_dil).any():
                keep |= c
        candidates = keep
        diag["legacy_hair_prerequisite_applied"] = True

    comps = classify_components(
        ev, candidates,
        enable_texture_evidence=enable_texture_evidence,
        enable_partitioning=enable_partitioning,
    )

    if not enable_refined_ownership:
        hair_dil = cv2.dilate(
            (ev.hair_high | ev.hair_uncertain).astype(np.uint8), _ellipse(13)
        ) > 0
        for c in comps:
            c.verdict = "accepted" if (c.mask & hair_dil).any() else "rejected"
            c.reason = "legacy: hair contact only"

    accessory = refine_boundaries(ev, comps)
    alpha = compose_alpha(ev, accessory)

    accepted = [c for c in comps if c.verdict == "accepted"]
    rejected = [c for c in comps if c.verdict == "rejected"]
    uncertain = [c for c in comps if c.verdict == "uncertain"]

    unc_mask = np.zeros_like(accessory)
    for c in uncertain:
        unc_mask |= c.mask
    rej_mask = np.zeros_like(accessory)
    for c in rejected:
        rej_mask |= c.mask

    return {
        "candidates": candidates,
        "accessory_mask": accessory,
        "accessory_alpha": alpha,
        "uncertain_mask": unc_mask,
        "rejected_mask": rej_mask,
        "components": comps,
        "counts": {
            "accepted": len(accepted),
            "rejected": len(rejected),
            "uncertain": len(uncertain),
        },
        "diagnostics": {**diag, **ev.diagnostics},
    }
