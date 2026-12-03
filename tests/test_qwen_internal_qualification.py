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


def test_missing_operator_record_blocks_before_any_generation(monkeypatch, tmp_path):
    monkeypatch.setattr(qualification, "_PRIVATE", tmp_path)
    job_id = "363f39b9-04a1-450a-a22c-84a94ca6036f"
    (tmp_path / job_id).mkdir()
    with pytest.raises(RuntimeError, match="QUALIFICATION_BLOCKED"):
        qualification.claim_qualification(job_id)
    assert not (tmp_path / job_id / "consumed").exists()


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
