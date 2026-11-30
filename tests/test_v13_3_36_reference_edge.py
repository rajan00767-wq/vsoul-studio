from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_v13_3_36_cached_diagnostics import clean_edge
from run_v13_3_36_reference_comparison import approved_reference


def test_pending_reference_cannot_launch(tmp_path):
    with pytest.raises(ValueError, match="Operator approval is required"):
        approved_reference(tmp_path / "missing_approval.json")


def test_mixed_edge_only_and_matte_preserved():
    matte = np.zeros((9, 17), dtype=np.uint16)
    matte[:, :8] = 65535
    matte[:, 8] = 49151
    rgb = np.full((9, 17, 3), 246, dtype=np.uint8)
    rgb[:, :8] = 46
    rgb[:, 8] = 96

    original_matte = matte.copy()
    result, eligible = clean_edge(rgb, matte)
    assert eligible[:, 8].all()
    assert eligible.sum() == 9
    assert (result[:, 8] < rgb[:, 8]).all()
    assert np.array_equal(result[~eligible], rgb[~eligible])
    assert np.array_equal(matte, original_matte)


def test_edge_without_bright_background_evidence_is_preserved():
    rgb = np.full((9, 17, 3), 90, dtype=np.uint8)
    matte = np.zeros((9, 17), dtype=np.uint16)
    matte[:, :8] = 65535
    matte[:, 8] = 49151
    result, eligible = clean_edge(rgb, matte)
    assert not eligible.any()
    assert np.array_equal(result, rgb)
