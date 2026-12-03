"""Every collar branch must carry the badge-removal instruction.

Q02 reproduced the reference vest's school badge on the student. The
instruction existed only on the generic branch; the MANDARIN branch returned
before reaching it, so the consumed prompt never contained it.
"""

from pipelines.phase2_planner import build_qwen_uniform_prompt

BADGE = "Remove badges from the replacement garment."


def test_every_collar_branch_removes_badges():
    for collar in ("MANDARIN", "POINTED", "UNKNOWN", "", None):
        assert BADGE in build_qwen_uniform_prompt(collar), collar


def test_mandarin_keeps_its_collar_geometry():
    prompt = build_qwen_uniform_prompt("MANDARIN")
    assert "Mandarin band collar" in prompt
    assert "pointed collar tips" in prompt
    assert BADGE in prompt


def test_portrait_preservation_survives_on_both_branches():
    for collar in ("MANDARIN", "POINTED"):
        prompt = build_qwen_uniform_prompt(collar)
        assert "Preserve the original hairstyle and any accessories" in prompt
        assert "Do not introduce new features." in prompt
