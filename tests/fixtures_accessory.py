"""V13.3.13 §7 — synthetic accessory positive/negative fixtures.

These exist to make the §7 rule enforceable: "a candidate discovery improvement
is not acceptable if it increases original clothing leakage." Each fixture is a
small synthetic portrait with KNOWN ground truth, so precision and recall are
exactly computable without annotations or model inference.

Deliberately covers the cases the spec names, including the ones that break
colour-based heuristics:
  - accessories that are dark, white, floral or multicoloured (not just vibrant)
  - accessories with minimal direct hair overlap
  - colourful GARMENT touching hair, which must NOT be accepted
  - floral printed dresses and checked shirts, which are colourful and adjacent

No PA_04 colours, coordinates or hairstyles are used: geometry is expressed as
fractions of the synthetic canvas, and palettes are generic.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import cv2
import numpy as np

H, W = 512, 400
BG = (211, 211, 211)
SKIN = (205, 165, 140)
HAIR = (45, 32, 28)


@dataclass
class AccessoryFixture:
    """A synthetic portrait with exact ground truth."""

    name: str
    kind: str  # "positive" (accessory present) | "negative" (garment only)
    description: str
    rgb: np.ndarray
    hair_mask: np.ndarray
    garment_mask: np.ndarray
    face_mask: np.ndarray
    # Pixels a correct extractor MUST recover (empty for negatives).
    accessory_truth: np.ndarray
    # Pixels a correct extractor must NEVER claim as accessory.
    forbidden: np.ndarray
    # Person matte, standing in for BiRefNet. MUST include the accessory: a real
    # matte segments the whole subject including whatever is worn, and omitting
    # it made every configuration score ~0 recall because discovery is correctly
    # clipped to foreground support.
    foreground_alpha: np.ndarray = field(
        default_factory=lambda: np.zeros((H, W), dtype=np.uint8)
    )
    metrics: Dict[str, float] = field(default_factory=dict)

    @property
    def face_center(self) -> Tuple[float, float]:
        ys, xs = np.where(self.face_mask)
        return (float(xs.mean()), float(ys.mean()))

    @property
    def face_height(self) -> float:
        ys, _ = np.where(self.face_mask)
        return float(ys.max() - ys.min() + 1)


def _blank() -> Dict[str, np.ndarray]:
    return {
        "rgb": np.full((H, W, 3), BG, dtype=np.uint8),
        "hair": np.zeros((H, W), dtype=np.uint8),
        "garment": np.zeros((H, W), dtype=np.uint8),
        "face": np.zeros((H, W), dtype=np.uint8),
        "acc": np.zeros((H, W), dtype=np.uint8),
    }


def _base_portrait(layers: Dict[str, np.ndarray], braid: bool = True) -> None:
    """Head, hair, neck, torso garment. Pure geometry, no case-specific numbers."""
    cx = W // 2
    # Hair mass behind the head.
    cv2.ellipse(layers["hair"], (cx, int(H * 0.26)), (int(W * 0.21), int(H * 0.19)), 0, 0, 360, 255, -1)
    if braid:
        # Lateral braid descending over the torso on one side.
        cv2.ellipse(layers["hair"], (int(W * 0.72), int(H * 0.52)),
                    (int(W * 0.055), int(H * 0.22)), 0, 0, 360, 255, -1)
    # Face.
    cv2.ellipse(layers["face"], (cx, int(H * 0.28)), (int(W * 0.145), int(H * 0.155)), 0, 0, 360, 255, -1)
    # Neck.
    cv2.rectangle(layers["face"], (cx - int(W * 0.05), int(H * 0.40)),
                  (cx + int(W * 0.05), int(H * 0.49)), 255, -1)
    # Torso garment.
    cv2.rectangle(layers["garment"], (int(W * 0.18), int(H * 0.48)),
                  (int(W * 0.82), H - 1), 255, -1)


def _paint(layers: Dict[str, np.ndarray], garment_rgb: Tuple[int, int, int]) -> None:
    rgb = layers["rgb"]
    rgb[layers["hair"] > 0] = HAIR
    rgb[layers["garment"] > 0] = garment_rgb
    rgb[layers["face"] > 0] = SKIN


def _finish(name: str, kind: str, desc: str, layers: Dict[str, np.ndarray]) -> AccessoryFixture:
    hair = layers["hair"] > 0
    garment = layers["garment"] > 0
    face = layers["face"] > 0
    acc = layers["acc"] > 0
    # The hair ellipse is drawn BEHIND the face and torso, and _paint overwrites
    # those pixels with skin/garment. The masks must match the painted RGB, or
    # the "confident hair" region ends up containing skin: the eroded hair core
    # had median RGB (205,165,140), i.e. the face, which poisoned every
    # colour-reference measurement downstream.
    hair = hair & ~face & ~garment
    # Accessory pixels are owned by the accessory, not by whatever is beneath.
    hair = hair & ~acc
    garment = garment & ~acc
    # Forbidden: garment and face/neck must never be claimed as accessory.
    forbidden = (garment | face) & ~acc
    # Whole-subject matte, including the accessory, as BiRefNet would produce.
    fg = (hair | garment | face | acc).astype(np.uint8) * 255
    return AccessoryFixture(
        name=name, kind=kind, description=desc,
        rgb=layers["rgb"], hair_mask=hair, garment_mask=garment,
        face_mask=face, accessory_truth=acc, forbidden=forbidden,
        foreground_alpha=fg,
        metrics={"accessory_px": float(acc.sum()), "garment_px": float(garment.sum())},
    )


# ───────────────────────── positive fixtures ─────────────────────────

def pos_dark_bow() -> AccessoryFixture:
    """A near-black bow on dark hair: colour gives almost no signal."""
    L = _blank()
    _base_portrait(L)
    _paint(L, (70, 90, 150))
    cv2.ellipse(L["acc"], (int(W * 0.72), int(H * 0.36)), (int(W * 0.085), int(H * 0.045)), 0, 0, 360, 255, -1)
    L["rgb"][L["acc"] > 0] = (28, 26, 34)  # dark, slightly cooler than hair
    return _finish("pos_dark_bow", "positive",
                   "Dark bow on dark hair — must be found without colour contrast.", L)


def pos_white_ribbon() -> AccessoryFixture:
    """White ribbon: bright, desaturated, easily mistaken for background."""
    L = _blank()
    _base_portrait(L)
    _paint(L, (60, 70, 120))
    cv2.ellipse(L["acc"], (int(W * 0.30), int(H * 0.34)), (int(W * 0.075), int(H * 0.04)), 0, 0, 360, 255, -1)
    L["rgb"][L["acc"] > 0] = (246, 246, 242)
    return _finish("pos_white_ribbon", "positive",
                   "White ribbon — bright and desaturated, near the background value.", L)


def pos_floral_bow() -> AccessoryFixture:
    """Multicoloured floral bow: several hues inside one object."""
    L = _blank()
    _base_portrait(L)
    _paint(L, (40, 55, 100))
    cx, cy = int(W * 0.71), int(H * 0.40)
    cv2.ellipse(L["acc"], (cx, cy), (int(W * 0.09), int(H * 0.05)), 0, 0, 360, 255, -1)
    L["rgb"][L["acc"] > 0] = (232, 96, 140)
    for i, col in enumerate([(250, 220, 90), (120, 200, 130), (240, 240, 230)]):
        cv2.circle(L["rgb"], (cx - 18 + i * 18, cy), 7, col, -1)
    return _finish("pos_floral_bow", "positive",
                   "Multicoloured floral bow — one object, several hues.", L)


def pos_minimal_hair_overlap() -> AccessoryFixture:
    """Clip sitting almost entirely off the hair silhouette.

    This is the case that a hard 'must overlap hair' prerequisite rejects, and
    the reason §3 demands hair overlap be supporting evidence only.
    """
    L = _blank()
    _base_portrait(L)
    _paint(L, (55, 65, 110))
    hair = L["hair"] > 0
    ys, xs = np.where(hair)
    # Place it just outside the hair's right edge, touching by a sliver.
    ex, ey = int(xs.max()) + int(W * 0.045), int(H * 0.30)
    cv2.ellipse(L["acc"], (ex, ey), (int(W * 0.06), int(H * 0.035)), 0, 0, 360, 255, -1)
    L["rgb"][L["acc"] > 0] = (210, 70, 90)
    return _finish("pos_minimal_hair_overlap", "positive",
                   "Clip mostly outside the hair silhouette — minimal direct overlap.", L)


def pos_long_braid_over_garment() -> AccessoryFixture:
    """Hair tie low on a braid that crosses the garment."""
    L = _blank()
    _base_portrait(L)
    _paint(L, (35, 50, 95))
    cv2.ellipse(L["acc"], (int(W * 0.72), int(H * 0.68)), (int(W * 0.05), int(H * 0.028)), 0, 0, 360, 255, -1)
    L["rgb"][L["acc"] > 0] = (225, 160, 60)
    return _finish("pos_long_braid_over_garment", "positive",
                   "Hair tie low on a braid, deep inside the garment region.", L)


def pos_partially_occluded() -> AccessoryFixture:
    """Bow split into two visible parts by an occluder."""
    L = _blank()
    _base_portrait(L)
    _paint(L, (50, 60, 105))
    cx, cy = int(W * 0.29), int(H * 0.38)
    cv2.ellipse(L["acc"], (cx, cy), (int(W * 0.095), int(H * 0.05)), 0, 0, 360, 255, -1)
    L["rgb"][L["acc"] > 0] = (120, 90, 200)
    # Occluding strand of hair across the middle, splitting the bow in two.
    band = np.zeros((H, W), dtype=np.uint8)
    cv2.rectangle(band, (cx - 8, cy - int(H * 0.06)), (cx + 8, cy + int(H * 0.06)), 255, -1)
    L["acc"][band > 0] = 0
    L["hair"][band > 0] = 255
    L["rgb"][band > 0] = HAIR
    return _finish("pos_partially_occluded", "positive",
                   "Bow split into two components by an occluding hair strand.", L)


# ───────────────────────── negative fixtures ─────────────────────────

def neg_colourful_garment_touching_hair() -> AccessoryFixture:
    """Saturated garment in direct contact with the braid.

    This is precisely what the 'vibrant accessory bypass' accepts, and it must
    be rejected.
    """
    L = _blank()
    _base_portrait(L)
    _paint(L, (230, 60, 120))  # vivid magenta dress
    return _finish("neg_colourful_garment_touching_hair", "negative",
                   "Vivid saturated dress touching the braid — not an accessory.", L)


def neg_floral_printed_dress() -> AccessoryFixture:
    """Floral print: vivid multicoloured blobs on the garment, adjacent to hair."""
    L = _blank()
    _base_portrait(L)
    _paint(L, (70, 80, 130))
    rng = np.random.default_rng(1313)
    g = L["garment"] > 0
    ys, xs = np.where(g)
    for _ in range(45):
        i = int(rng.integers(0, len(ys)))
        col = tuple(int(c) for c in rng.integers(80, 255, size=3))
        cv2.circle(L["rgb"], (int(xs[i]), int(ys[i])), int(rng.integers(6, 14)), col, -1)
    # Keep the print strictly inside the garment.
    L["rgb"][~g & (L["hair"] == 0) & (L["face"] == 0)] = BG
    return _finish("neg_floral_printed_dress", "negative",
                   "Floral printed dress — vivid multicoloured blobs, all garment.", L)


def neg_checked_shirt() -> AccessoryFixture:
    """High-frequency check pattern: strong local RGB boundary evidence."""
    L = _blank()
    _base_portrait(L)
    _paint(L, (200, 205, 225))
    g = L["garment"] > 0
    for y in range(int(H * 0.48), H, 18):
        L["rgb"][y: y + 7, :][g[y: y + 7, :]] = (60, 80, 150)
    for x in range(0, W, 18):
        sl = L["rgb"][:, x: x + 7]
        gm = g[:, x: x + 7]
        sl[gm] = (60, 80, 150)
    return _finish("neg_checked_shirt", "negative",
                   "Checked shirt — strong internal edges, all garment.", L)


def neg_garment_stripe_near_braid() -> AccessoryFixture:
    """A bright stripe running right alongside the braid."""
    L = _blank()
    _base_portrait(L)
    _paint(L, (45, 60, 110))
    g = L["garment"] > 0
    stripe = np.zeros((H, W), dtype=np.uint8)
    cv2.rectangle(stripe, (int(W * 0.63), int(H * 0.48)), (int(W * 0.68), H - 1), 255, -1)
    sel = (stripe > 0) & g
    L["rgb"][sel] = (245, 200, 70)
    return _finish("neg_garment_stripe_near_braid", "negative",
                   "Bright garment stripe immediately beside the braid.", L)


def neg_dark_garment_like_hair() -> AccessoryFixture:
    """Garment almost the same colour as hair: no colour separation at all."""
    L = _blank()
    _base_portrait(L)
    _paint(L, (48, 36, 32))
    return _finish("neg_dark_garment_like_hair", "negative",
                   "Dark garment nearly identical to hair colour.", L)


def neg_original_collar_near_neck() -> AccessoryFixture:
    """A collar fragment adjacent to neck skin, which must not become accessory."""
    L = _blank()
    _base_portrait(L)
    _paint(L, (60, 70, 115))
    collar = np.zeros((H, W), dtype=np.uint8)
    cx = W // 2
    cv2.ellipse(collar, (cx, int(H * 0.49)), (int(W * 0.16), int(H * 0.05)), 0, 0, 180, 255, -1)
    sel = (collar > 0) & (L["garment"] > 0)
    L["rgb"][sel] = (240, 235, 220)  # light collar against navy body
    return _finish("neg_original_collar_near_neck", "negative",
                   "Light original collar fragment beside neck skin.", L)


POSITIVES = [
    pos_dark_bow,
    pos_white_ribbon,
    pos_floral_bow,
    pos_minimal_hair_overlap,
    pos_long_braid_over_garment,
    pos_partially_occluded,
]

NEGATIVES = [
    neg_colourful_garment_touching_hair,
    neg_floral_printed_dress,
    neg_checked_shirt,
    neg_garment_stripe_near_braid,
    neg_dark_garment_like_hair,
    neg_original_collar_near_neck,
]


def all_fixtures() -> List[AccessoryFixture]:
    return [f() for f in POSITIVES] + [f() for f in NEGATIVES]
