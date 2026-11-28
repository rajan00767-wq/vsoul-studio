"""VSoul Annotation Studio — polygon rasterization and export.

Pure geometry, no UI and no pipeline imports, so it is unit-testable and can
never pull a model prediction into evaluation ground truth.

Coordinate contract
-------------------
Every polygon vertex is stored in ORIGINAL SOURCE-IMAGE pixel space, as floats.
The browser applies zoom/pan purely for display and converts back before
saving, so a mask rasterized from the same JSON is identical regardless of the
zoom at which it was drawn.

Class model
-----------
`bow_knot`, `bow_loops` and `ribbon_tails` are CHILDREN of `bow_complete`:
the parent is their union. `legitimate_gaps` SUBTRACTS from the bow, so an
interior braid gap is not claimed as fabric. Per-shape `holes` cut out of their
own shape.

Overlap is never silently resolved: `class_index_mask` applies an explicit
documented priority, and `detect_overlaps` reports every contested pixel so a
human can see what was drawn twice.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# Leaf classes, plus derived classes computed from them.
LEAF_CLASSES: List[str] = [
    "scalp_hair",
    "upper_braid",
    "lower_braid",
    "fine_hair_strands",
    "bow_knot",
    "bow_loops",
    "ribbon_tails",
    "bow_outline",
    "legitimate_gaps",
    "original_dress",
    "exposed_skin",
    "background",
    "ambiguous",
]

# parent -> children union
PARENTS: Dict[str, List[str]] = {
    "bow_complete": ["bow_knot", "bow_loops", "ribbon_tails", "bow_outline"],
}

# Classes subtracted from a parent after the union.
SUBTRACTS: Dict[str, List[str]] = {
    "bow_complete": ["legitimate_gaps"],
}

# Priority for the single class-index mask. Earlier wins a contested pixel.
# Accessory detail before hair before skin before garment before background,
# with `ambiguous` last so it never masks a positive annotation.
CLASS_PRIORITY: List[str] = [
    "bow_knot",
    "bow_loops",
    "ribbon_tails",
    "bow_outline",
    "legitimate_gaps",
    "fine_hair_strands",
    "upper_braid",
    "lower_braid",
    "scalp_hair",
    "exposed_skin",
    "original_dress",
    "background",
    "ambiguous",
]

CLASS_COLOURS: Dict[str, Tuple[int, int, int]] = {
    "scalp_hair": (0, 70, 180),
    "upper_braid": (0, 120, 255),
    "lower_braid": (0, 190, 255),
    "fine_hair_strands": (120, 200, 255),
    "bow_knot": (255, 0, 160),
    "bow_loops": (255, 90, 200),
    "ribbon_tails": (255, 170, 220),
    "legitimate_gaps": (130, 0, 90),
    "original_dress": (255, 215, 0),
    "exposed_skin": (0, 220, 120),
    "background": (90, 90, 90),
    "ambiguous": (255, 60, 60),
    "bow_complete": (255, 40, 180),
    "bow_outline": (255, 40, 180),
}

ANNOTATION_VERSION = "1.0"


@dataclass
class Shape:
    """One drawn region: an outer ring plus optional interior holes."""

    points: List[Tuple[float, float]]
    holes: List[List[Tuple[float, float]]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"points": [list(p) for p in self.points],
                "holes": [[list(p) for p in h] for h in self.holes]}

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Shape":
        return Shape(
            points=[(float(x), float(y)) for x, y in d.get("points", [])],
            holes=[[(float(x), float(y)) for x, y in h] for h in d.get("holes", [])],
        )


def _fill(mask: np.ndarray, ring: Sequence[Tuple[float, float]], value: int) -> None:
    if len(ring) < 3:
        return
    pts = np.round(np.asarray(ring, dtype=np.float64)).astype(np.int32)
    cv2.fillPoly(mask, [pts], value, lineType=cv2.LINE_8)


def rasterize_shapes(shapes: Sequence[Shape], size: Tuple[int, int]) -> np.ndarray:
    """Rasterize shapes to a boolean mask. `size` is (width, height)."""
    w, h = size
    mask = np.zeros((h, w), dtype=np.uint8)
    for s in shapes:
        if not s.holes:
            _fill(mask, s.points, 1)
            continue
        region = np.zeros_like(mask)
        _fill(region, s.points, 1)
        for hole in s.holes:
            _fill(region, hole, 0)
        mask |= region
    return mask > 0


def rasterize_classes(
    annotation: Dict[str, Any], size: Tuple[int, int]
) -> Dict[str, np.ndarray]:
    """Rasterize every leaf class, then derive parents. Returns name -> mask."""
    shapes_by_class: Dict[str, List[Shape]] = {}
    for name, raw in (annotation.get("classes") or {}).items():
        shapes_by_class[name] = [Shape.from_dict(s) for s in raw]

    masks: Dict[str, np.ndarray] = {}
    for name in LEAF_CLASSES:
        mask = rasterize_shapes(shapes_by_class.get(name, []), size).astype(np.uint8)
        raster = annotation.get("rasters", {}).get(name)
        if raster:
            from PIL import Image

            data = base64.b64decode(raster.split(",", 1)[-1])
            with Image.open(io.BytesIO(data)) as image:
                if image.size != size:
                    raise ValueError("Brush raster dimensions must match the source.")
                mask |= np.asarray(image.convert("RGBA"))[:, :, 3] > 10
        for stroke in annotation.get("strokes", {}).get(name, []):
            points = np.round(stroke["points"]).astype(np.int32)
            width = max(1, round(stroke["width"]))
            value = 0 if stroke["erase"] else 1
            if len(points) == 1:
                cv2.circle(mask, tuple(points[0]), width // 2, value, -1)
            elif len(points) > 1:
                cv2.polylines(mask, [points], False, value, width)
        masks[name] = mask > 0

    for parent, children in PARENTS.items():
        acc = np.zeros(masks[LEAF_CLASSES[0]].shape, dtype=bool)
        for c in children:
            acc |= masks.get(c, np.zeros_like(acc))
        for s in SUBTRACTS.get(parent, []):
            acc &= ~masks.get(s, np.zeros_like(acc))
        masks[parent] = acc
    return masks


def detect_overlaps(masks: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """Report contested pixels rather than silently resolving them."""
    leaf = [c for c in LEAF_CLASSES if c in masks]
    count = np.zeros(masks[leaf[0]].shape, dtype=np.int32)
    for c in leaf:
        count += masks[c].astype(np.int32)
    contested = count > 1
    pairs: List[Dict[str, Any]] = []
    for i, a in enumerate(leaf):
        for b in leaf[i + 1:]:
            n = int((masks[a] & masks[b]).sum())
            if n:
                pairs.append({"a": a, "b": b, "px": n})
    pairs.sort(key=lambda d: -d["px"])
    return {"contested_px": int(contested.sum()), "pairs": pairs,
            "contested_mask": contested}


def class_index_mask(masks: Dict[str, np.ndarray]) -> Tuple[np.ndarray, Dict[int, str]]:
    """Single uint8 index mask using the documented priority. 0 = unlabelled."""
    shape = masks[LEAF_CLASSES[0]].shape
    out = np.zeros(shape, dtype=np.uint8)
    legend: Dict[int, str] = {0: "unlabelled"}
    for idx, name in enumerate(CLASS_PRIORITY, start=1):
        legend[idx] = name
        m = masks.get(name)
        if m is None:
            continue
        out[(out == 0) & m] = idx
    return out, legend


def colour_overlay(masks: Dict[str, np.ndarray]) -> np.ndarray:
    shape = masks[LEAF_CLASSES[0]].shape
    vis = np.zeros((shape[0], shape[1], 3), np.uint8)
    for name in reversed(CLASS_PRIORITY):
        m = masks.get(name)
        if m is not None and name in CLASS_COLOURS:
            vis[m] = CLASS_COLOURS[name]
    return vis


def sha256_file(p: Path) -> str:
    hsh = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            hsh.update(chunk)
    return hsh.hexdigest()


def export(
    annotation: Dict[str, Any],
    source_path: Path,
    out_dir: Path,
    source_rgb: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Write every deliverable the annotation spec requires."""
    from PIL import Image

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "masks").mkdir(exist_ok=True)
    (out_dir / "crops").mkdir(exist_ok=True)

    if source_rgb is None:
        source_rgb = np.array(Image.open(source_path).convert("RGB"))
    h, w = source_rgb.shape[:2]

    masks = rasterize_classes(annotation, (w, h))
    overlaps = detect_overlaps(masks)
    idx, legend = class_index_mask(masks)
    colour = colour_overlay(masks)

    for name, m in masks.items():
        Image.fromarray((m.astype(np.uint8) * 255)).save(out_dir / "masks" / f"{name}.png")
    Image.fromarray(idx).save(out_dir / "class_index_mask.png")
    Image.fromarray(colour).save(out_dir / "annotation_colour.png")

    alpha = (colour.sum(axis=2) > 0).astype(np.uint8) * 170
    Image.fromarray(np.dstack([colour, alpha]), "RGBA").save(
        out_dir / "annotation_transparent.png")

    blend = source_rgb.copy()
    lab = colour.sum(axis=2) > 0
    blend[lab] = (source_rgb[lab] * 0.45 + colour[lab] * 0.55).astype(np.uint8)
    Image.fromarray(blend).save(out_dir / "source_with_annotation.png")

    # Native-resolution crops around each annotated structure.
    for cname, src_classes in (("bow", ["bow_complete"]),
                               ("upper_braid", ["upper_braid"]),
                               ("lower_braid", ["lower_braid"])):
        acc = np.zeros((h, w), bool)
        for c in src_classes:
            acc |= masks.get(c, np.zeros_like(acc))
        if not acc.any():
            continue
        ys, xs = np.where(acc)
        pad = 40
        y1, y2 = max(0, ys.min() - pad), min(h, ys.max() + pad)
        x1, x2 = max(0, xs.min() - pad), min(w, xs.max() + pad)
        Image.fromarray(source_rgb[y1:y2, x1:x2]).save(
            out_dir / "crops" / f"{cname}__source.png")
        Image.fromarray(blend[y1:y2, x1:x2]).save(
            out_dir / "crops" / f"{cname}__annotated.png")

    (out_dir / "polygons.json").write_text(
        json.dumps(annotation, indent=2), encoding="utf-8")

    manifest = {
        "annotation_version": ANNOTATION_VERSION,
        "approval_status": annotation.get("approval_status", "PROVISIONAL"),
        "usage": "EVALUATION ONLY — never supplied to inference",
        "source": {
            "path": str(source_path),
            "sha256": sha256_file(source_path) if source_path.exists() else None,
            "width": w,
            "height": h,
        },
        "coordinate_mapping": {
            "space": "original source-image pixels",
            "note": ("Polygon vertices are stored in source-image pixel space. "
                     "Zoom and pan are display-only and are inverted before "
                     "saving, so masks are identical regardless of the zoom "
                     "level used while drawing."),
        },
        "class_definitions": {
            "leaf_classes": LEAF_CLASSES,
            "parents": PARENTS,
            "subtracts": SUBTRACTS,
            "priority": CLASS_PRIORITY,
            "index_legend": {str(k): v for k, v in legend.items()},
        },
        "pixel_counts": {k: int(v.sum()) for k, v in masks.items()},
        "overlaps": {"contested_px": overlaps["contested_px"],
                     "pairs": overlaps["pairs"]},
    }
    (out_dir / "annotation_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    Image.fromarray((overlaps["contested_mask"].astype(np.uint8) * 255)).save(
        out_dir / "overlap_contested.png")
    return manifest
