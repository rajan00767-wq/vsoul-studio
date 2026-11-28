"""V13.3.13 §11 — record the test suite's failures BY IDENTITY, not by count.

An aggregate "57 failures, 14 errors" cannot prove that no previously passing
test became a new failure: a fixed test and a newly broken one cancel out. This
captures every failure/error test id so later runs can be diffed exactly.

Writes outputs/production_acceptance/pa04_v13_3_13/test_baseline.json
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_13"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    # Mirror _run_tests.py: the optional `kernels` integration has a blocked DLL
    # on this machine and its failed import would mask real results.
    import transformers.utils.import_utils as _tiu

    _tiu.is_kernels_available = lambda *a, **k: False

    loader = unittest.TestLoader()
    suite = loader.discover(str(ROOT / "tests"), top_level_dir=str(ROOT))

    runner = unittest.TextTestRunner(stream=open(ROOT / "scratch" / "baseline_run.log", "w",
                                                 encoding="utf-8"), verbosity=0)
    result = runner.run(suite)

    def ids(items) -> List[str]:
        return sorted(str(t) for t, _ in items)

    record: Dict[str, object] = {
        "total_run": result.testsRun,
        "failure_count": len(result.failures),
        "error_count": len(result.errors),
        "skipped_count": len(result.skipped),
        "failures": ids(result.failures),
        "errors": ids(result.errors),
        "skipped": ids(result.skipped),
        "load_errors": sorted(str(x) for x in getattr(loader, "errors", []) or []),
    }
    (OUT / "test_baseline.json").write_text(json.dumps(record, indent=2), encoding="utf-8")

    print(f"ran={result.testsRun} failures={len(result.failures)} "
          f"errors={len(result.errors)} skipped={len(result.skipped)}")
    print(f"Wrote {OUT / 'test_baseline.json'}")


if __name__ == "__main__":
    main()
