"""V13.3.13 §7 — validation tests for VSoul Annotation Studio.

Pure geometry: no UI, no models, no pipeline imports. These guard the property
that matters for ground truth — a mask must depend only on the drawn polygon,
never on the zoom level it was drawn at.
"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.annotation_studio.rasterize import (
    CLASS_PRIORITY,
    LEAF_CLASSES,
    PARENTS,
    Shape,
    class_index_mask,
    detect_overlaps,
    export,
    rasterize_classes,
    rasterize_shapes,
)

SIZE = (400, 300)  # (w, h)


def square(x0, y0, x1, y1):
    return Shape(points=[(x0, y0), (x1, y0), (x1, y1), (x0, y1)])


def annotation_with(**classes):
    return {"classes": {k: [s.to_dict() for s in v] for k, v in classes.items()}}


class RasterizationTests(unittest.TestCase):
    def test_polygon_area_is_correct(self):
        m = rasterize_shapes([square(100, 100, 200, 180)], SIZE)
        self.assertEqual(m.shape, (SIZE[1], SIZE[0]))
        # cv2.fillPoly is inclusive of the boundary, so allow a one-pixel rim.
        self.assertAlmostEqual(int(m.sum()), 100 * 80, delta=200)

    def test_interior_hole_is_subtracted(self):
        s = square(50, 50, 250, 250)
        s.holes = [[(100, 100), (200, 100), (200, 200), (100, 200)]]
        m = rasterize_shapes([s], SIZE)
        self.assertFalse(bool(m[150, 150]), "hole was not cut out")
        self.assertTrue(bool(m[60, 60]), "outer ring missing")

    def test_disconnected_shapes_both_render(self):
        m = rasterize_shapes([square(10, 10, 60, 60), square(300, 200, 360, 260)], SIZE)
        self.assertTrue(bool(m[30, 30]))
        self.assertTrue(bool(m[230, 330]))

    def test_degenerate_shapes_are_ignored(self):
        m = rasterize_shapes([Shape(points=[(5, 5), (9, 9)])], SIZE)
        self.assertEqual(int(m.sum()), 0)

    def test_export_is_deterministic(self):
        ann = annotation_with(bow_loops=[square(100, 100, 200, 180)])
        a = rasterize_classes(ann, SIZE)["bow_loops"]
        b = rasterize_classes(ann, SIZE)["bow_loops"]
        self.assertTrue(np.array_equal(a, b))


class ZoomIndependenceTests(unittest.TestCase):
    """The property that makes the tool trustworthy for ground truth."""

    def test_mask_identical_regardless_of_zoom_used_to_draw(self):
        # Simulate drawing the same shape at 1x, 3.5x and 0.4x: the UI converts
        # screen coordinates back to source space before storing.
        true_pts = [(120.0, 90.0), (260.0, 90.0), (260.0, 210.0), (120.0, 210.0)]
        masks = []
        for zoom, (px, py) in ((1.0, (0, 0)), (3.5, (37, 11)), (0.4, (-19, 5))):
            screen = [((x * zoom) + px, (y * zoom) + py) for x, y in true_pts]
            restored = [((sx - px) / zoom, (sy - py) / zoom) for sx, sy in screen]
            masks.append(rasterize_shapes([Shape(points=restored)], SIZE))
        for m in masks[1:]:
            self.assertTrue(np.array_equal(masks[0], m),
                            "mask depends on the zoom level it was drawn at")

    def test_subpixel_coordinates_survive_round_trip(self):
        pts = [(100.37, 80.62), (200.11, 80.62), (200.11, 160.49), (100.37, 160.49)]
        d = Shape(points=pts).to_dict()
        back = Shape.from_dict(json.loads(json.dumps(d)))
        for (ax, ay), (bx, by) in zip(pts, back.points):
            self.assertAlmostEqual(ax, bx, places=6)
            self.assertAlmostEqual(ay, by, places=6)


class ClassModelTests(unittest.TestCase):
    def test_parent_is_union_of_children(self):
        ann = annotation_with(
            bow_knot=[square(100, 100, 140, 140)],
            bow_loops=[square(140, 100, 220, 140)],
            ribbon_tails=[square(120, 140, 160, 200)],
        )
        m = rasterize_classes(ann, SIZE)
        union = m["bow_knot"] | m["bow_loops"] | m["ribbon_tails"]
        self.assertTrue(np.array_equal(m["bow_complete"], union))

    def test_legitimate_gaps_subtract_from_bow(self):
        ann = annotation_with(
            bow_loops=[square(100, 100, 220, 200)],
            legitimate_gaps=[square(140, 130, 180, 170)],
        )
        m = rasterize_classes(ann, SIZE)
        self.assertFalse(bool(m["bow_complete"][150, 160]),
                         "gap was not subtracted from the bow")
        self.assertTrue(bool(m["bow_complete"][110, 110]))

    def test_every_declared_class_rasterizes(self):
        ann = annotation_with(**{c: [square(10, 10, 30, 30)] for c in LEAF_CLASSES})
        m = rasterize_classes(ann, SIZE)
        for c in LEAF_CLASSES:
            self.assertIn(c, m)
        for p in PARENTS:
            self.assertIn(p, m)

    def test_empty_annotation_is_safe(self):
        m = rasterize_classes({"classes": {}}, SIZE)
        self.assertEqual(int(m["bow_complete"].sum()), 0)
        self.assertEqual(m["scalp_hair"].shape, (SIZE[1], SIZE[0]))


class OverlapTests(unittest.TestCase):
    def test_overlaps_are_reported_not_silently_resolved(self):
        ann = annotation_with(
            original_dress=[square(100, 100, 200, 200)],
            bow_loops=[square(150, 150, 250, 250)],
        )
        m = rasterize_classes(ann, SIZE)
        ov = detect_overlaps(m)
        self.assertGreater(ov["contested_px"], 0)
        names = {(p["a"], p["b"]) for p in ov["pairs"]}
        self.assertTrue(any("bow_loops" in n and "original_dress" in n for n in names))

    def test_index_mask_uses_documented_priority(self):
        ann = annotation_with(
            original_dress=[square(100, 100, 200, 200)],
            bow_loops=[square(100, 100, 200, 200)],
        )
        m = rasterize_classes(ann, SIZE)
        idx, legend = class_index_mask(m)
        self.assertEqual(legend[int(idx[150, 150])], "bow_loops",
                         "accessory must outrank garment on a contested pixel")

    def test_unlabelled_is_zero(self):
        ann = annotation_with(bow_loops=[square(10, 10, 20, 20)])
        idx, legend = class_index_mask(rasterize_classes(ann, SIZE))
        self.assertEqual(legend[0], "unlabelled")
        self.assertEqual(int(idx[280, 380]), 0)


class ExportTests(unittest.TestCase):
    def test_session_round_trip_preserves_vertex_edits_and_eraser(self):
        from unittest.mock import patch

        from PIL import Image
        from tools.annotation_studio import server

        with tempfile.TemporaryDirectory() as temp:
            store = Path(temp)
            source = store / "source.png"
            Image.new("RGB", (64, 64)).save(source)
            data = annotation_with(bow_outline=[square(10, 10, 40, 40)])
            data["classes"]["bow_outline"][0]["points"][0] = [12, 10]
            data["strokes"] = {"bow_outline": [
                {"points": [[20, 20], [30, 20]], "width": 8, "erase": True},
                {"points": [[25, 20]], "width": 2, "erase": False},
                {"points": [[50, 50]], "width": 2, "erase": False},
            ]}
            with patch.multiple(server, STORE=store, SOURCE=source,
                                SAVE_FILE=store / "session.json", EXPORT_DIR=store / "out"):
                self.assertEqual(json.loads(server.get_annotation().body)["classes"], {})
                self.assertEqual(json.loads(server.source_meta().body)["width"], 64)
                self.assertEqual(Path(server.source_image().path), source)
                self.assertTrue(json.loads(server.save(server.Payload(**data)).body)["ok"])
                saved = json.loads(server.get_annotation().body)
                self.assertEqual(saved["classes"], data["classes"])
                self.assertEqual(saved["strokes"], data["strokes"])
                self.assertTrue(json.loads(server.do_export(server.Payload(**saved)).body)["ok"])

            out = store / "out"
            self.assertEqual(json.loads((out / "polygons.json").read_text()), saved)
            with Image.open(out / "masks/bow_complete.png") as image:
                self.assertEqual(image.size, (64, 64))
                self.assertEqual(image.getpixel((20, 20)), 0)
                self.assertEqual(image.getpixel((25, 20)), 255)
                self.assertEqual(image.getpixel((50, 50)), 255)

    def test_hole_is_local_to_its_polygon(self):
        outer = square(1, 1, 40, 40)
        outer.holes = [square(10, 10, 30, 30).points]
        ann = annotation_with(bow_loops=[square(15, 15, 25, 25), outer])
        mask = rasterize_classes(ann, SIZE)["bow_loops"]
        self.assertTrue(mask[20, 20])
        self.assertFalse(mask[12, 12])

    def test_export_round_trip_and_manifest(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            src = td / "src.png"
            rgb = np.full((SIZE[1], SIZE[0], 3), 180, np.uint8)
            Image.fromarray(rgb).save(src)

            ann = annotation_with(
                bow_knot=[square(100, 100, 140, 140)],
                bow_loops=[square(140, 100, 220, 160)],
                legitimate_gaps=[square(150, 110, 170, 130)],
            )
            ann["approval_status"] = "PROVISIONAL"
            man = export(ann, src, td / "out", source_rgb=rgb)

            self.assertEqual(man["approval_status"], "PROVISIONAL")
            self.assertEqual(man["source"]["width"], SIZE[0])
            self.assertEqual(man["source"]["height"], SIZE[1])
            self.assertIsNotNone(man["source"]["sha256"])
            self.assertIn("bow_complete", man["pixel_counts"])
            self.assertTrue((td / "out" / "class_index_mask.png").exists())
            self.assertTrue((td / "out" / "masks" / "bow_complete.png").exists())
            self.assertTrue((td / "out" / "polygons.json").exists())

            # Save / load round trip must reproduce the same masks.
            reloaded = json.loads((td / "out" / "polygons.json").read_text())
            a = rasterize_classes(ann, SIZE)["bow_complete"]
            b = rasterize_classes(reloaded, SIZE)["bow_complete"]
            self.assertTrue(np.array_equal(a, b))

    def test_mask_dimensions_match_source(self):
        ann = annotation_with(bow_loops=[square(10, 10, 50, 50)])
        m = rasterize_classes(ann, SIZE)
        for name, mask in m.items():
            self.assertEqual(mask.shape, (SIZE[1], SIZE[0]), name)

    def test_default_status_is_provisional(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            src = td / "s.png"
            rgb = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
            Image.fromarray(rgb).save(src)
            man = export({"classes": {}}, src, td / "o", source_rgb=rgb)
            self.assertEqual(man["approval_status"], "PROVISIONAL")


class IsolationTests(unittest.TestCase):
    def test_module_imports_no_pipeline_code(self):
        """Ground truth must never be seeded from a model prediction."""
        src = (Path(__file__).resolve().parents[1]
               / "tools" / "annotation_studio" / "rasterize.py").read_text(encoding="utf-8")
        for forbidden in ("pipelines.", "schp", "birefnet", "bisenet", "identity_extractor"):
            self.assertNotIn(forbidden, src.lower(),
                             f"annotation tool references {forbidden}")


if __name__ == "__main__":
    unittest.main()
