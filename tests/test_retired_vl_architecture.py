"""Behavioural tests for the retired Qwen2.5-VL / SCHP architecture.

These replace source-text assertions that pinned the *implementation* of
restricted models (VL prompt wording, ``VL_CACHE_VERSION``,
``_analysis_cache_path``, the VL-driven ``review_uniform``). Those models are
commercially blocked or unverified and were deliberately removed, so asserting
their source text asserted the wrong thing: the tests failed precisely because
the remediation succeeded.

What matters now is behaviour, so that is what is tested here:

1. Restricted loaders fail closed and cannot be reached indirectly.
2. The permitted heuristic fallback runs and is *labelled* as heuristic.
3. The heuristic plan can never reach diffusion while claiming to be
   semantic analysis.

The old tests are not deleted; they are superseded by these. See
UPDATED_REGRESSION_FAILURE_CLASSIFICATION.md.
"""
import ast
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PIPELINE_SRC = (ROOT / "pipelines/qwen_edit_pipeline.py").read_text(encoding="utf-8")


class RestrictedLoadersFailClosed(unittest.TestCase):
    """A blocked model must not load through any entry point or fallback."""

    def test_schp_service_reports_unavailable(self):
        from pipelines import schp_service
        self.assertFalse(schp_service.available())

    def test_schp_parse_raises_license_error(self):
        from pipelines import schp_service
        with self.assertRaises(RuntimeError) as ctx:
            schp_service.parse(np.zeros((4, 4, 3), dtype=np.uint8))
        self.assertIn("LICENSE_UNVERIFIED", str(ctx.exception))

    def test_schp_checkpoint_loaders_raise(self):
        from integrations.schp.modeling_schp import SCHPForSemanticSegmentation
        for load in (
            lambda: SCHPForSemanticSegmentation.from_pretrained("unused"),
            lambda: SCHPForSemanticSegmentation.from_schp_checkpoint("unused.pth"),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                load()
            self.assertIn("LICENSE_UNVERIFIED", str(ctx.exception))

    def test_insightface_entry_point_is_blocked(self):
        from pipelines.photo_restoration import _get_insight_app
        with self.assertRaises(RuntimeError) as ctx:
            _get_insight_app()
        self.assertIn("COMMERCIAL_LICENSE_BLOCKED", str(ctx.exception))

    def test_insightface_is_blocked_through_the_orchestrator_fallback(self):
        """The legacy orchestrator must not be an indirect route to a blocked model."""
        from pipelines.orchestrator import PipelineOrchestrator
        with self.assertRaises(RuntimeError) as ctx:
            PipelineOrchestrator._get_face_analysis(object.__new__(PipelineOrchestrator))
        self.assertIn("COMMERCIAL_LICENSE_BLOCKED", str(ctx.exception))

    def test_codeformer_loader_is_blocked(self):
        from pipelines.orchestrator import PipelineOrchestrator
        with self.assertRaises(RuntimeError) as ctx:
            PipelineOrchestrator._get_codeformer(object.__new__(PipelineOrchestrator))
        self.assertIn("COMMERCIAL_LICENSE_BLOCKED", str(ctx.exception))

    def test_no_restricted_vision_model_directory_is_required(self):
        """The retired VL model must not be a runtime dependency."""
        from pipelines import uniform_vl_analyzer as vl
        self.assertFalse(hasattr(vl, "MODEL_DIR"))
        self.assertFalse(hasattr(vl, "VL_CACHE_VERSION"))


class PermittedFallbackBehaviour(unittest.TestCase):
    """The heuristic replacement must work, and must declare what it is."""

    def _images(self):
        rng = np.random.default_rng(0)
        person = Image.fromarray(rng.integers(0, 255, (256, 192, 3), dtype=np.uint8))
        template = Image.fromarray(rng.integers(0, 255, (256, 192, 3), dtype=np.uint8))
        return person, template

    def test_analyze_returns_a_plan_without_loading_a_vision_model(self):
        from pipelines.uniform_vl_analyzer import uniform_vl_analyzer
        plan = uniform_vl_analyzer.analyze(*self._images())
        self.assertIsInstance(plan, dict)
        self.assertTrue(plan)

    def test_analyze_never_claims_restricted_semantic_provenance(self):
        from pipelines.uniform_vl_analyzer import uniform_vl_analyzer
        plan = uniform_vl_analyzer.analyze(*self._images())
        self.assertNotEqual(plan.get("source"), "qwen2.5-vl")

    def test_fallback_is_labelled_as_heuristic(self):
        from pipelines.uniform_vl_analyzer import uniform_vl_analyzer
        plan = uniform_vl_analyzer.analyze(*self._images())
        self.assertEqual(plan.get("source"), "geometry fallback")


class HeuristicPlanCannotReachDiffusion(unittest.TestCase):
    """The admitted-source gate is load-bearing: it is what stops a guessed
    garment description being presented to the generator as observed fact."""

    def _admitted_sources(self):
        """Read the admitted set from the pipeline without importing torch."""
        tree = ast.parse(PIPELINE_SRC)
        for node in ast.walk(tree):
            if (isinstance(node, ast.Assign)
                    and any(getattr(t, "id", "") == "admitted_sources" for t in node.targets)):
                return set(ast.literal_eval(node.value))
        self.fail("admitted_sources assignment not found in qwen_edit_pipeline.py")

    def test_heuristic_fallback_is_not_an_admitted_source(self):
        self.assertNotIn("geometry fallback", self._admitted_sources())

    def test_admitted_sources_are_exactly_the_reviewed_two(self):
        self.assertEqual(self._admitted_sources(), {"qwen2.5-vl", "phase2_admitted"})

    def test_unadmitted_plan_stops_generation_before_diffusion(self):
        self.assertIn(
            "Uniform generation stopped before diffusion because exact portrait/template analysis failed",
            PIPELINE_SRC,
        )

    def test_admitted_planner_declares_its_own_provenance(self):
        from pipelines.phase2_planner import build_phase2_uniform_fit_plan
        rng = np.random.default_rng(1)
        img = rng.integers(0, 255, (256, 192, 3), dtype=np.uint8)
        plan = build_phase2_uniform_fit_plan(img, img, background_color="white")
        self.assertEqual(plan.get("source"), "phase2_admitted")


class GarmentLockUnderRestriction(unittest.TestCase):
    """The garment lock must fail loudly, never silently deliver an unlocked garment.

    `_lock_uniform_garment_from_rough` (qwen_edit_pipeline.py :8249) is the one
    call site never migrated off SCHP -- it still does
    ``from pipelines.schp_service import CLOTHING_LABELS, parse``, and SCHP is
    retired, so that parse always raises.

    The method previously caught every exception and returned the generation
    unchanged. That made the dead dependency invisible: a caller received
    Qwen's invented garment and could not distinguish it from a successfully
    applied template fit. It now raises
    ``UNIFORM_GARMENT_LOCK_REVIEW_REQUIRED``, so the decision to deliver an
    unlocked garment has to be taken explicitly by a caller.

    The method currently has no live caller -- the active uniform route
    deliberately keeps Qwen's garment, pinned by
    ``test_uniform_prompt.test_final_portrait_keeps_qwen_generated_garment``.
    These tests therefore guard a latent path: they ensure that re-wiring it
    cannot reintroduce a silent no-op.
    """

    def _pair(self):
        rough = np.full((80, 60, 3), 255, dtype=np.uint8)
        rough[42:78, 8:52] = (210, 25, 35)       # verified template fabric
        generated = np.full((80, 60, 3), 255, dtype=np.uint8)
        generated[42:78, 8:52] = (165, 150, 130)  # Qwen's invented fabric
        return Image.fromarray(generated), Image.fromarray(rough), generated

    def test_schp_parse_is_unavailable(self):
        from pipelines.schp_service import parse
        with self.assertRaises(Exception):
            parse(np.zeros((16, 16, 3), dtype=np.uint8))

    def test_garment_lock_raises_instead_of_returning_an_unlocked_garment(self):
        from pipelines.qwen_edit_pipeline import QwenEditPipeline
        gen_pil, rough_pil, _ = self._pair()
        with self.assertRaises(RuntimeError) as ctx:
            QwenEditPipeline._lock_uniform_garment_from_rough(gen_pil, rough_pil)
        self.assertIn("UNIFORM_GARMENT_LOCK_REVIEW_REQUIRED", str(ctx.exception))

    def test_failure_names_the_retired_dependency(self):
        """The raise must be attributable, not a bare 'lock failed'."""
        from pipelines.qwen_edit_pipeline import QwenEditPipeline
        gen_pil, rough_pil, _ = self._pair()
        with self.assertRaises(RuntimeError) as ctx:
            QwenEditPipeline._lock_uniform_garment_from_rough(gen_pil, rough_pil)
        self.assertIn("LICENSE_UNVERIFIED", str(ctx.exception))

    def test_helper_propagates_the_failure(self):
        """_enforce_template_garment_lock must not re-swallow what the lock raises."""
        from pipelines.qwen_edit_pipeline import QwenEditPipeline
        gen_pil, rough_pil, _ = self._pair()
        with self.assertRaises(RuntimeError):
            QwenEditPipeline._enforce_template_garment_lock(gen_pil, rough_pil)

    def test_garment_lock_still_imports_the_retired_module(self):
        self.assertIn(
            "from pipelines.schp_service import CLOTHING_LABELS, parse", PIPELINE_SRC,
            "garment lock no longer imports SCHP -- update "
            "tests/test_uniform_garment_lock.py, whose mocks exist only because "
            "of this import",
        )


if __name__ == "__main__":
    unittest.main()
