from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from v13_3_28_qwen import professional_uniform_prompt


def test_uniform_prompt_follows_explicit_badge_and_tie_configuration():
    default = professional_uniform_prompt({"badge": "reference", "tie": "absent"})
    alternate = professional_uniform_prompt({"badge": "absent", "tie": "reference"})
    assert "exact reference badge and placement" in default and "Use no tie" in default
    assert "Use no badge" in alternate and "exact reference tie" in alternate
    for prompt in (default, alternate):
        assert "Edit only Picture 1" in prompt and "exact uniform in Picture 2" in prompt
        assert "original head orientation" in prompt and "Do not reshape" in prompt


def test_unspecified_uniform_configuration_fails_closed():
    with pytest.raises(ValueError):
        professional_uniform_prompt({"badge": "reference"})
