"""V13.3.12 regression: accessory classification must not depend on component order.

`touches_hair` once read `closed_comp` before it was assigned in the component
loop, so each component was tested against the PREVIOUS component's closed mask.
Classification then depended on connected-component label order, which changes
under translation — the T04 accessory-loss failure mode.

This is a static check: it needs no models, matching the suite's conventions.
"""
import ast
import unittest
from pathlib import Path

MODULE = Path(__file__).resolve().parents[1] / "pipelines" / "uniform_swap" / "identity_extractor.py"


class ClosedCompOrderingTests(unittest.TestCase):
    def test_closed_comp_assigned_before_first_use(self):
        tree = ast.parse(MODULE.read_text(encoding="utf-8"))
        checked = 0
        for node in ast.walk(tree):
            if not isinstance(node, ast.For):
                continue
            loads, stores = [], []
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and sub.id == "closed_comp":
                    (stores if isinstance(sub.ctx, ast.Store) else loads).append(sub.lineno)
            if not (loads and stores):
                continue
            checked += 1
            self.assertLessEqual(
                min(stores), min(loads),
                msg=(f"closed_comp read at line {min(loads)} before its assignment at "
                     f"line {min(stores)} in the loop at line {node.lineno}; accessory "
                     f"ownership would depend on component label order."),
            )
        self.assertGreater(checked, 0, "no loop using closed_comp found — test is stale")


if __name__ == "__main__":
    unittest.main()
