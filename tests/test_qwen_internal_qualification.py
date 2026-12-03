from PIL import Image
import pytest

from pipelines import qwen_uniform_qualification as qualification
from pipelines.uniform_encoder_inputs import QUALIFICATION_ENCODER_LIMITS, UniformEncoderLimits


def test_experiment_prepares_portrait_from_source_and_leaves_garment_size():
    source = Image.new("RGB", (1076, 1580))
    diffusion_garment = Image.new("RGB", (432, 576))
    portrait, garment = QUALIFICATION_ENCODER_LIMITS.prepare(source, diffusion_garment)
    assert portrait.size == (349, 512)
    assert garment.size == (192, 256)
    assert source.size == (1076, 1580)
    assert diffusion_garment.size == (432, 576)
    small, _ = QUALIFICATION_ENCODER_LIMITS.prepare(Image.new("RGB", (220, 320)), diffusion_garment)
    assert small.size == (220, 320)
    with pytest.raises(ValueError):
        UniformEncoderLimits((600, 512), (192, 256))


def test_qualification_ledger_is_single_use(monkeypatch, tmp_path):
    permit = qualification.Qualification(tmp_path / "source.png", tmp_path / "reference.png", tmp_path)
    monkeypatch.setattr(qualification, "inspect_qualification", lambda _: permit)
    assert qualification.claim_qualification("test") == permit
    with pytest.raises(RuntimeError, match="already consumed"):
        qualification.claim_qualification("test")


def test_qualification_generation_options_pin_seed(tmp_path):
    permit = qualification.Qualification(
        tmp_path / "source.png", tmp_path / "reference.png", tmp_path, "POINTED", 365006046,
    )
    options = permit.generation_options()
    assert options["seed"] == 365006046
    assert options["studio_encoder_limits"] == QUALIFICATION_ENCODER_LIMITS
    assert options["studio_fit_diffusion_source"] is False
    assert permit.steps == 4


def test_diffusion_fit_survives_vae_grid_alignment(tmp_path):
    import json

    from diffusers.image_processor import VaeImageProcessor
    from pipelines.uniform_encoder_inputs import fit_diffusion_portrait, fit_vae_portrait_preprocess

    source = Image.new("RGB", (1076, 1580), "white")
    pad = (4, 126, 246)
    portrait, transform = fit_diffusion_portrait(source, (432, 576), pad)
    assert transform["inverse_affine"][0] == transform["inverse_affine"][4]
    assert transform["offset_xy"][1] == pytest.approx(0)
    assert portrait.size == (432, 576)
    assert portrait.getpixel((0, 288)) == pad
    assert portrait.getpixel((216, 0)) == (255, 255, 255)
    assert portrait.getpixel((216, 575)) == (255, 255, 255)

    processor = VaeImageProcessor(vae_scale_factor=16)
    prepare = fit_vae_portrait_preprocess(processor.preprocess, portrait, source, pad, tmp_path)
    garment = Image.new("RGB", (432, 576), "red")
    assert prepare(garment, 576, 448).equal(processor.preprocess(garment, 576, 448))
    fitted, _ = fit_diffusion_portrait(source, (448, 576), pad)
    assert prepare(portrait, 576, 448).equal(processor.preprocess(fitted, 576, 448))
    geometry = json.loads((tmp_path / "vae_portrait_geometry.json").read_bytes())
    assert geometry["canvas_size"] == [448, 576]
    assert geometry["uniform_scale"] == transform["uniform_scale"]


def test_missing_operator_record_blocks_before_any_generation(monkeypatch, tmp_path):
    monkeypatch.setattr(qualification, "_PRIVATE", tmp_path)
    job_id = "363f39b9-04a1-450a-a22c-84a94ca6036f"
    (tmp_path / job_id).mkdir()
    with pytest.raises(RuntimeError, match="QUALIFICATION_BLOCKED"):
        qualification.claim_qualification(job_id)
    assert not (tmp_path / job_id / "consumed").exists()


def test_alternating_uniform_jobs_keep_portrait_and_garment_roles(monkeypatch, tmp_path):
    from pipelines import phase2_planner, qwen_edit_pipeline, qwen_studio_admission
    from pipelines.qwen_studio_background import run_studio_uniform

    requests = []

    class Recorder:
        def qwen_edit_enhancer(self, **kwargs):
            requests.append(kwargs)

    monkeypatch.setattr(qwen_edit_pipeline, "QwenEditPipeline", Recorder)
    monkeypatch.setattr(qwen_studio_admission, "require_studio_uniform_admission", lambda: None)
    monkeypatch.setattr(phase2_planner, "extract_uniform_garment_only",
                        lambda pixels: (pixels.copy(), {"ref_class": "GARMENT_ONLY"}))

    for index, collar, garment in ((0, "MANDARIN", "red"), (1, "POINTED", "green"), (0, "MANDARIN", "red")):
        source = tmp_path / f"portrait-{index}.png"
        Image.new("RGB", (48, 64), ("blue", "yellow")[index]).save(source)
        run_studio_uniform(source, Image.new("RGB", (48, 64), garment), job_id=str(len(requests)),
                           background="4,126,246", collar_type=collar, size=(600, 800),
                           progress_callback=None)

    assert [request["image_input"].name for request in requests] == [
        "portrait-0.png", "portrait-1.png", "portrait-0.png"
    ]
    assert [request["reference_images"][0].getpixel((0, 0)) for request in requests] == [
        (255, 0, 0), (0, 128, 0), (255, 0, 0)
    ]
    assert all(len(request["reference_images"]) == 1 for request in requests)
    assert requests[0]["prompt"] == requests[2]["prompt"]
    assert "Mandarin band collar" in requests[0]["prompt"]
    assert "Mandarin" not in requests[1]["prompt"]
    for request in requests:
        prompt = request["prompt"].lower()
        assert "photograph of the student in image 1" in prompt
        assert "exact garment shown in image 2" in prompt
        assert "accessories already present in image 1" in prompt
        assert not any(feature in prompt for feature in ("bindi", "earrings", "braids", "ribbons", "ponytails"))

    source = tmp_path / "portrait-0.png"
    reference = tmp_path / "reference.png"
    Image.new("RGB", (48, 64), "green").save(reference)
    permit = qualification.Qualification(source, reference, tmp_path, "POINTED", 365006046, True, 8)
    monkeypatch.setattr(qualification, "claim_qualification", lambda _: permit)
    run_studio_uniform(None, None, job_id="private", qualification_id="private", background="4,126,246",
                       collar_type=None, size=(600, 800), progress_callback=None)
    assert [request["steps"] for request in requests] == [4, 4, 4, 8]
    assert requests[-1]["seed"] == 365006046
    assert requests[-1]["studio_fit_diffusion_source"] is True
    assert requests[-1]["reject_identity_failure"] is True
    assert qwen_edit_pipeline.LORA_FILE_8.as_posix() == qualification._EIGHT_STEP_ADAPTER

    from pipelines import adaptive_lighting

    permit = qualification.Qualification(source, reference, tmp_path, "POINTED", 365006046, True, 4, True)
    monkeypatch.setenv("VSOUL_ADAPTIVE_LIGHTING_ENABLED", "1")
    monkeypatch.setattr(adaptive_lighting, "enhance", lambda rgb, **_:
                        adaptive_lighting.LightingResult("PRESERVE", rgb, "normal"))
    run_studio_uniform(None, None, job_id="lighting", qualification_id="lighting",
                       background="4,126,246", collar_type=None, size=(600, 800), progress_callback=None)
    assert [request["steps"] for request in requests] == [4, 4, 4, 8, 4]
    assert requests[-1]["studio_fit_diffusion_source"] is True


@pytest.mark.parametrize("collar", ["POINTED", "MANDARIN"])
@pytest.mark.parametrize("fit", [False, True])
def test_uniform_encoder_receives_person_wearing_reference_objective(monkeypatch, tmp_path, collar, fit):
    import json

    from pipelines import phase2_planner, qwen_edit_pipeline as qwen

    class CapturedEncoderInput(Exception):
        pass

    def capture(images, prompts, **options):
        assert [image.getpixel((0, 0)) for image in images] == [(0, 0, 255), (255, 0, 0)]
        assert (options["diagnostic_dir"] / "diffusion_portrait_geometry.json").exists() is fit
        assert len(prompts) == 1 and options["text_only_prompts"] == [False]
        assert options["capture_processor"] and not options["allow_encoder_retry"]
        actual = prompts[0]
        assert actual.startswith("BACKGROUND: Generate selected flat solid light blue #047EF6")
        assert "In the photograph of the student in image 1, replace only the student's clothing" in actual
        assert "with the exact garment shown in image 2" in actual
        assert "image 1's exact facial features, expression" in actual
        assert "accessories already present in image 1. Do not introduce new features." in actual
        assert not any(word in actual.lower() for word in ("standalone", "bindi", "earrings", "braids"))
        if collar == "MANDARIN":
            assert "short upright Mandarin band collar, closed front neckline" in actual
        else:
            assert "collar type, neckline, waistcoat, fabric pattern, placket, and buttons" in actual
        consumed = json.loads((options["diagnostic_dir"] / "consumed_prompt.json").read_bytes())
        assert consumed == {"prompts": prompts, "true_cfg_scale": 1.0}
        raise CapturedEncoderInput

    monkeypatch.setattr(qwen.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(qwen, "_encode_prompt_isolated", capture)
    pipeline = object.__new__(qwen.QwenEditPipeline)
    with pytest.raises(CapturedEncoderInput):
        pipeline.qwen_edit_enhancer(
            image_input=Image.new("RGB", (60, 80), "blue"),
            reference_images=[Image.new("RGB", (48, 64), "red")],
            prompt=phase2_planner.build_qwen_uniform_prompt(collar),
            job_id="contract", background_color="4,126,246", seed=365006046, steps=4,
            studio_output_size=(600, 800), studio_encoder_limits=QUALIFICATION_ENCODER_LIMITS,
            studio_artifact_directory=tmp_path,
            studio_fit_diffusion_source=fit,
        )


def test_rendered_encoder_worker_compiles_without_launching(monkeypatch, tmp_path):
    from pathlib import Path
    from types import SimpleNamespace
    from pipelines import qwen_edit_pipeline as qwen

    compiled = []
    monkeypatch.setattr(qwen, "CACHE_DIR", tmp_path)

    def compile_worker(argv, **kwargs):
        path = Path(argv[1])
        compile(path.read_text(encoding="utf-8"), str(path), "exec")
        compiled.append(path)
        return SimpleNamespace(returncode=2, stderr="compile-only test", stdout="")

    monkeypatch.setattr(qwen.subprocess, "run", compile_worker)
    with pytest.raises(RuntimeError, match="compile-only test"):
        qwen._encode_prompt_isolated(
            [Image.new("RGB", (349, 512)), Image.new("RGB", (192, 256))],
            "compile probe", diagnostic_dir=tmp_path, allow_encoder_retry=False,
            capture_processor=True, conditioning_max_dimension=512,
        )
    assert len(compiled) == 1
