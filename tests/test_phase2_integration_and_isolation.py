import ast
import inspect
from pathlib import Path
from pipelines.phase2_planner import parse_body_parts_admitted


def test_parse_body_parts_admitted_signature_accepts_only_rgb():
    sig = inspect.signature(parse_body_parts_admitted)
    assert list(sig.parameters.keys()) == ["rgb_u8"]


def test_qwen_edit_enhancer_accepts_job_local_fg_alpha():
    src = Path("pipelines/qwen_edit_pipeline.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    found = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "qwen_edit_enhancer":
            found = node
            break
    assert found is not None
    arg_names = [a.arg for a in found.args.args]
    assert "fg_alpha" in arg_names
