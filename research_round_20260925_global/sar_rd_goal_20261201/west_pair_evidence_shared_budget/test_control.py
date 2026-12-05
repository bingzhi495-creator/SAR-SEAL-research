"""Regression checks for the matched-support score control."""

import sys
import unittest
from pathlib import Path
from types import ModuleType

import numpy as np

from control import counterfactual


class ControlTest(unittest.TestCase):
    def test_preserves_score_bin_and_availability_without_using_labels(self):
        original = np.array([0.02, 0.03, 0.04, 0.26, 0.27, 0.03, 0.04])
        residual = np.array([0.1, 0.2, 0.4, 0.9, 0.8, 0.3, np.nan])
        short = np.array([True, True, True, True, True, False, False])
        old = np.array([True, True, True, True, True, True, False])
        got, totals = counterfactual(original, residual, short, old)
        np.testing.assert_allclose(got, [0.4, 0.1, 0.2, 0.8, 0.9, 0.3, np.nan], equal_nan=True)
        self.assertEqual(totals["available"], 6)
        self.assertEqual(totals["changed"], 5)

    def test_an_all_missing_scene_stays_missing(self):
        scores = np.array([0.5, -1.0])
        got, facts = counterfactual(scores, np.array([np.nan, np.nan]),
                                    np.zeros(2, dtype=bool), np.zeros(2, dtype=bool))
        self.assertTrue(np.isnan(got).all())
        self.assertEqual(facts["groups"], 0)


class PhaseImportTest(unittest.TestCase):
    def test_local_flat_module_does_not_survive_pair_phase(self):
        from study import isolated_research_imports

        name = "pair_capacity_test_flat_feature_module"
        previous = sys.path[:]
        research_root = Path(__file__).resolve().parent
        fake = ModuleType(name)
        fake.__file__ = str(research_root / "test_phase_source.py")
        self.assertNotIn(name, sys.modules)
        with isolated_research_imports(research_root):
            sys.modules[name] = fake
            sys.path.insert(0, str(research_root))
        self.assertNotIn(name, sys.modules)
        self.assertEqual(sys.path, previous)

    def test_bundled_package_is_not_reloaded_with_its_native_extension_alive(self):
        from study import isolated_research_imports

        name = "pair_capacity_test_bundled_extension_package"
        research_root = Path(__file__).resolve().parent
        fake = ModuleType(name)
        fake.__file__ = str(research_root / "tools_local" / "test_package" / "__init__.py")
        try:
            with isolated_research_imports(research_root):
                sys.modules[name] = fake
            self.assertIs(sys.modules.get(name), fake)
        finally:
            sys.modules.pop(name, None)


if __name__ == "__main__":
    unittest.main()
