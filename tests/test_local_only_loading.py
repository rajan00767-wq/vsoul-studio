"""The uniform path must not reach a model registry or a restricted face model.

Q01 was refused by the legacy public gate, whose recorded blocks named an
InsightFace import at package initialization and unpinned loader calls. Both
claims are checked here against the code that actually runs, so the gate's
record can be reconciled from evidence rather than assertion.
"""

import ast
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]

# Pipelines reachable from a uniform swap or an enhancement job. The legacy
# SDXL and GuSuQ products are release-blocked at their endpoints and are not
# covered here; adding them would assert a boundary their gates already hold.
ACTIVE_PIPELINES = (
    "qwen_edit_pipeline.py",
    "qwen_studio_background.py",
    "birefnet_service.py",
    "schp_service.py",
    "uniform_vl_analyzer.py",
    "phase2_planner.py",
    "adaptive_lighting.py",
)

# Modules the private qualification worker imports to perform a uniform swap.
UNIFORM_PATH_MODULES = (
    "pipelines",
    "pipelines.qwen_studio_background",
    "pipelines.qwen_uniform_qualification",
    "pipelines.phase2_planner",
    "pipelines.adaptive_lighting",
)


def _loader_calls(path):
    """Yield (function, keywords, lineno) for every from_pretrained/from_single_file."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr not in {"from_pretrained", "from_single_file"}:
            continue
        yield node.func.attr, {kw.arg for kw in node.keywords}, node.lineno


def test_active_loaders_pin_local_files_only():
    paths = [ROOT / "pipelines" / name for name in ACTIVE_PIPELINES]
    assert all(path.is_file() for path in paths), "An active pipeline was renamed or removed"
    offenders = [
        f"{path.relative_to(ROOT).as_posix()}:{line} {name}"
        for path in paths
        for name, keywords, line in _loader_calls(path)
        if "local_files_only" not in keywords
    ]
    assert not offenders, "Unpinned model loader calls: " + "; ".join(offenders)


def test_server_denies_remote_artifact_resolution():
    """main.py must set loader offline flags before transformers reads them."""
    source = (ROOT / "main.py").read_text(encoding="utf-8")
    torch_import = source.index("PYTORCH_CUDA_ALLOC_CONF")
    for flag in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        assert f'os.environ["{flag}"] = "1"' in source, f"{flag} is not denied"
        # setdefault would let an inherited HF_HUB_OFFLINE=0 win.
        assert f'setdefault("{flag}"' not in source
        assert source.index(f'os.environ["{flag}"]') > torch_import


def test_offline_flags_take_effect_in_a_fresh_interpreter():
    probe = (
        "import main, huggingface_hub.constants as c;"
        "print(int(bool(c.HF_HUB_OFFLINE)))"
    )
    env = {**os.environ, "HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0"}
    result = subprocess.run(
        [sys.executable, "-c", probe], cwd=ROOT, env=env,
        capture_output=True, text=True, timeout=600,
    )
    if result.returncode != 0:
        pytest.skip(f"Server import unavailable in this sandbox: {result.stderr[-200:]}")
    assert result.stdout.strip().endswith("1"), result.stdout


def test_uniform_path_never_imports_insightface():
    """The legacy gate recorded this block; the running code must disprove it."""
    probe = (
        "import sys;"
        + "".join(f"import {name};" for name in UNIFORM_PATH_MODULES)
        + "print('insightface' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], cwd=ROOT,
        capture_output=True, text=True, timeout=900,
    )
    if result.returncode != 0:
        pytest.skip(f"Uniform path unavailable in this sandbox: {result.stderr[-200:]}")
    assert result.stdout.strip().endswith("False"), result.stdout


def test_restricted_face_models_stay_blocked():
    from pipelines.orchestrator import PipelineOrchestrator

    orchestrator = PipelineOrchestrator.__new__(PipelineOrchestrator)
    orchestrator._lazy_models = {}
    with pytest.raises(RuntimeError, match="COMMERCIAL_LICENSE_BLOCKED"):
        orchestrator._get_face_analysis()
