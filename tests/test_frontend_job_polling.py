from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


class FrontendJobPollingTests(unittest.TestCase):
    def test_all_pollers_stop_on_missing_jobs(self):
        source = (ROOT / "index.html").read_text(encoding="utf-8")
        self.assertGreaterEqual(source.count("status === 404"), 3)
        self.assertIn("enhanceState.jobId = null", source)
        self.assertIn("uniformState.jobId = null", source)
        uniform_start = source[source.index("async function startUniformSwap()"):source.index("function pollUniformJob")]
        self.assertIn("clearInterval(uniformState.pollInterval)", uniform_start)
        self.assertIn("uniformState.pollInterval = null", uniform_start)
        self.assertIn("Job expired after server restart. Retry this item.", source)
        self.assertNotIn("if (!resp.ok) return;", source)
        self.assertNotIn("if (!jResp.ok) return;", source)

    def test_uniform_queue_has_one_dynamic_vl_worker(self):
        source = (ROOT / "main.py").read_text(encoding="utf-8")
        frontend = (ROOT / "index.html").read_text(encoding="utf-8")
        branch = source[source.index('elif job_type == "uniform_swap":'):]
        self.assertNotIn('job_type == "qwen_uniform_swap"', source)
        self.assertIn("def _cb", branch)
        self.assertIn("qwen_vl_image_edit_uniform_swap", branch)
        self.assertNotIn("prompt_mode=", branch)
        self.assertNotIn("uniform-prompt-mode", frontend)
        self.assertNotIn("Simple Static Prompt Test", frontend)

    def test_frontend_requests_the_dynamic_prompt_mode(self):
        """The static-prompt selector is retired; the UI must request dynamic.

        This test previously asserted a `#enhance-prompt-mode` <select> with a
        "Simple Static Prompt (Test)" option. That selector was removed when
        static_test was retired as a user-facing mode, so the assertion was
        demanding a control that no longer exists.

        What still matters behaviourally is that the frontend sends a
        prompt_mode the backend accepts, and that it is the dynamic one -- so a
        stale cached browser page cannot talk the worker into a retired path.
        """
        frontend = (ROOT / "index.html").read_text(encoding="utf-8")

        self.assertIn("fd.append('prompt_mode', 'dynamic')", frontend)
        # No reachable control may offer the retired mode.
        self.assertNotIn("static_test", frontend)
        self.assertNotIn("Simple Static Prompt", frontend)
        self.assertNotIn('id="enhance-prompt-mode"', frontend)

    def test_enhancement_prompt_mode_is_plumbed_and_defaults_to_dynamic(self):
        """The enhancement path still carries prompt_mode end to end.

        Retiring the UI selector did not remove the parameter: /api/qwen/enhance
        still accepts it, the queue worker still forwards it, and gradio_app
        still honours it. Asserted behaviourally where each layer is callable,
        rather than by grepping for literals.
        """
        import inspect
        from api import routes as routes_mod
        import gradio_app

        # 1. The endpoint accepts prompt_mode and defaults it to "dynamic".
        sig = inspect.signature(routes_mod.api_qwen_enhance)
        self.assertIn("prompt_mode", sig.parameters)
        default = sig.parameters["prompt_mode"].default
        self.assertEqual(getattr(default, "default", default), "dynamic")

        # 2. The enhancement worker accepts it and defaults it to "dynamic".
        enh = inspect.signature(gradio_app.process_single_enhance)
        self.assertIn("prompt_mode", enh.parameters)
        self.assertEqual(enh.parameters["prompt_mode"].default, "dynamic")

        # 3. The static enhancement prompt builder still returns real text.
        built = gradio_app.build_static_enhancement_prompt("plain white studio backdrop")
        self.assertIsInstance(built, str)
        self.assertGreater(len(built.split()), 10)

    def test_uniform_route_rejects_the_retired_prompt_mode(self):
        """static_test is retired for the UNIFORM path specifically.

        It survives only on the enhancement path (covered above). The uniform
        route must not accept the kwarg at all, so a caller cannot silently
        request a retired mode and have it ignored.
        """
        import inspect
        from pipelines.qwen_edit_pipeline import QwenEditPipeline

        sig = inspect.signature(QwenEditPipeline.qwen_vl_image_edit_uniform_swap)
        self.assertNotIn("prompt_mode", sig.parameters)
        self.assertFalse(
            any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()),
            "the uniform route must not absorb prompt_mode through **kwargs",
        )


if __name__ == "__main__":
    unittest.main()
