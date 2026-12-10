"""Verify immutable CPU weight streaming restores CPU references on failure/cancellation."""

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.qwen_inference_core import (
    _mount_module_on_device,
    _restore_module_cpu_state,
    _snapshot_module_cpu_state,
)


def test_restore_module_cpu_state_on_exception():
    block = torch.nn.Sequential(
        torch.nn.Linear(8, 8),
        torch.nn.LayerNorm(8),
    )
    orig_weight = block[0].weight
    orig_bias = block[0].bias

    snap = _snapshot_module_cpu_state(block)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    try:
        _mount_module_on_device(snap, dev)
        if torch.cuda.is_available():
            assert block[0].weight.device.type == "cuda"
        raise RuntimeError("Simulated generation failure / cancellation")
    except RuntimeError:
        pass
    finally:
        _restore_module_cpu_state(snap)

    assert block[0].weight is orig_weight
    assert block[0].bias is orig_bias
    assert block[0].weight.device.type == "cpu"
    assert block[0].bias.device.type == "cpu"
