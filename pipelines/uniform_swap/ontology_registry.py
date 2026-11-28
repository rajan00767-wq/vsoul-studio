"""Semantic Segmentation Model Ontology Registry (V13.3.6).

Standardizes class label definitions for:
- CelebAMask-HQ 19-class parsing (BiSeNet)
- Look-Into-Person (LIP-20) 20-class parsing (SCHP)

Prevents semantic cross-contamination between skin, facial features, accessories,
and clothing categories.
"""

from __future__ import annotations

from typing import Dict, FrozenSet, Set

# ==============================================================================
# CelebAMask-HQ (19 Classes) - BiSeNet
# ==============================================================================
CELEBAMASK_HQ_CLASSES: Dict[int, str] = {
    0: "background",
    1: "skin",
    2: "l_brow",
    3: "r_brow",
    4: "l_eye",
    5: "r_eye",
    6: "eye_g",      # eyeglasses
    7: "l_ear",
    8: "r_ear",
    9: "ear_r",      # earrings
    10: "nose",
    11: "mouth",
    12: "u_lip",
    13: "l_lip",
    14: "neck",
    15: "neck_l",    # necklace
    16: "cloth",
    17: "hair",
    18: "hat",
}

# BiSeNet Semantic Category Groupings
BISENET_FACIAL_SKIN: FrozenSet[int] = frozenset({1})
BISENET_FACIAL_FEATURES: FrozenSet[int] = frozenset({2, 3, 4, 5, 10, 11, 12, 13})
BISENET_EARS: FrozenSet[int] = frozenset({7, 8})
BISENET_NECK: FrozenSet[int] = frozenset({14})
BISENET_HAIR: FrozenSet[int] = frozenset({17})
BISENET_ACCESSORIES: FrozenSet[int] = frozenset({6, 9, 15, 18})  # glasses, earrings, necklace, hat
BISENET_CLOTH: FrozenSet[int] = frozenset({16})

# Complete authentic skin: face skin + neck skin
BISENET_ALL_SKIN: FrozenSet[int] = frozenset({1, 14})
BISENET_SKIN: FrozenSet[int] = BISENET_FACIAL_SKIN
# Protected face core: skin, features, ears, glasses
BISENET_PROTECTED_FACE: FrozenSet[int] = frozenset({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13})


# ==============================================================================
# Look-Into-Person (LIP-20) - SCHP
# ==============================================================================
LIP20_CLASSES: Dict[int, str] = {
    0: "Background",
    1: "Hat",
    2: "Hair",
    3: "Glove",
    4: "Sunglasses",
    5: "UpperClothes",
    6: "Dress",
    7: "Coat",
    8: "Socks",
    9: "Pants",
    10: "Jumpsuits",
    11: "Scarf",       # Scarf / tie / neckwear
    12: "Skirt",
    13: "Face",        # In LIP-20, Class 13 covers the entire head and neck down to clavicle
    14: "Left-arm",
    15: "Right-arm",
    16: "Left-leg",
    17: "Right-leg",
    18: "Left-shoe",
    19: "Right-shoe",
}

# SCHP LIP-20 Semantic Category Groupings
# CRITICAL: Class 10 is Jumpsuits (clothing), NEVER skin!
SCHP_CLOTHING_CLASSES: FrozenSet[int] = frozenset({5, 6, 7, 9, 10, 11, 12})
SCHP_UPPER_GARMENT: FrozenSet[int] = frozenset({5, 6, 7, 10, 11})
SCHP_HAIR: FrozenSet[int] = frozenset({2})
SCHP_ACCESSORIES: FrozenSet[int] = frozenset({1, 3, 4})  # hat, glove, sunglasses
SCHP_COMPOSITE_HEAD_NECK: FrozenSet[int] = frozenset({13})  # Face + Neck in LIP-20
SCHP_SKIN_CLASSES: FrozenSet[int] = SCHP_COMPOSITE_HEAD_NECK
SCHP_ARMS: FrozenSet[int] = frozenset({14, 15})
SCHP_LEGS: FrozenSet[int] = frozenset({16, 17})
SCHP_SHOES: FrozenSet[int] = frozenset({18, 19})


def validate_ontology() -> bool:
    """Explicitly validate ontology consistency against regression criteria."""
    assert 10 in SCHP_CLOTHING_CLASSES, "LIP-20 Class 10 MUST be classified as clothing (Jumpsuits)"
    assert 14 in BISENET_NECK, "BiSeNet Class 14 MUST be classified as neck skin"
    assert 16 in BISENET_CLOTH, "BiSeNet Class 16 MUST be classified as cloth"
    assert 9 in BISENET_ACCESSORIES, "BiSeNet Class 9 MUST be classified as earrings/accessory"
    assert 17 in BISENET_HAIR, "BiSeNet Class 17 MUST be classified as hair"
    return True


# Run validation at import time
validate_ontology()
