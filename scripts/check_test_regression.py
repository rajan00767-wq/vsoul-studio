"""V13.3.13 §11 — diff the current test outcome against the recorded baseline.

Proves by IDENTITY that no previously passing test became a failure, which an
aggregate count cannot do: one fixed test and one newly broken test cancel out.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_13"
BASELINE = OUT / "test_baseline.json"


def main() -> None:
    import transformers.utils.import_utils as _tiu

    _tiu.is_kernels_available = lambda *a, **k: False

    if not BASELINE.exists():
        raise SystemExit(f"no baseline at {BASELINE}; run record_test_baseline.py first")
    base = json.loads(BASELINE.read_text(encoding="utf-8"))

    loader = unittest.TestLoader()
    suite = loader.discover(str(ROOT / "tests"), top_level_dir=str(ROOT))
    runner = unittest.TextTestRunner(
        stream=open(ROOT / "scratch" / "regression_run.log", "w", encoding="utf-8"),
        verbosity=0,
    )
    result = runner.run(suite)

    cur_fail = {str(t) for t, _ in result.failures}
    cur_err = {str(t) for t, _ in result.errors}
    cur_bad = cur_fail | cur_err
    base_bad = set(base["failures"]) | set(base["errors"])

    new_breaks = sorted(cur_bad - base_bad)
    fixed = sorted(base_bad - cur_bad)

    report = {
        "baseline_total": base["total_run"],
        "current_total": result.testsRun,
        "tests_added": result.testsRun - base["total_run"],
        "baseline_bad_count": len(base_bad),
        "current_bad_count": len(cur_bad),
        "new_breakages": new_breaks,
        "newly_fixed": fixed,
        "regression_free": not new_breaks,
    }
    (OUT / "test_regression.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"baseline: {base['total_run']} tests, {len(base_bad)} failing")
    print(f"current : {result.testsRun} tests, {len(cur_bad)} failing")
    print(f"tests added: {report['tests_added']}")
    print(f"NEW breakages ({len(new_breaks)}): {new_breaks or 'none'}")
    print(f"newly fixed ({len(fixed)}): {fixed or 'none'}")
    print(f"\nregression free: {report['regression_free']}")
    if new_breaks:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
