import os
from pathlib import Path
import subprocess
import sys

import numpy as np


def test_live_only_invalid_job_does_not_initialize_parent_cuda():
    root = Path(__file__).resolve().parents[1]
    program = """
import asyncio
import main
from types import SimpleNamespace

updates = {}
main._js = SimpleNamespace(remove_from_queue=lambda _: None, get_job=lambda _: {},
                           update_job=lambda _, **values: updates.update(values))
def forbidden(_):
    raise AssertionError('CPU-only server attempted CUDA cleanup')
main._release_cuda_between_jobs = forbidden
asyncio.run(main._execute_queued_job('invalid', {'metadata': {'type': 'rejected-test'}}))
assert updates['status'] == 'failed'
"""
    subprocess.run([sys.executable, "-B", "-c", program], cwd=root,
                   env={**os.environ, "VSOUL_LIVE_ONLY": "1"}, check=True, timeout=20)


def test_background_validation_accepts_only_exact_effectively_clear_pixels(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v13_3_26_delivery import composite, validate_background

    alpha = np.full((4, 4), 128, np.uint16)
    rgb = np.full((4, 4, 3), 255, np.uint8)
    result = composite(rgb, alpha, "#000000")
    assert validate_background(result, alpha, "#000000")
    result.putpixel((0, 0), (1, 0, 0))
    assert not validate_background(result, alpha, "#000000")
