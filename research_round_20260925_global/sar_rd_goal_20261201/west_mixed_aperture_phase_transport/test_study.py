import runpy
import unittest
from pathlib import Path

import numpy as np

from study import central, feature_sets, prepare_features, scores


class ApertureTests(unittest.TestCase):
    def test_nested_eight_matches_previous_feature_formula(self):
        old = runpy.run_path(str(Path(__file__).resolve().parents[1]/"west_mixed_8x9_phase_closure/study.py"))
        rng = np.random.default_rng(716)
        wave = rng.normal(size=(64, 9))+1j*rng.normal(size=(64, 9))
        before = old["feature_sets"](wave[28:36])
        after = feature_sets(central(wave, 8))
        for a,b in (("power","brightness"),("closure","zero"),("rolled","average")):
            np.testing.assert_array_equal(after[a], before[b])

    def test_apertures_use_the_same_source_for_control(self):
        rng = np.random.default_rng(188)
        wave = rng.normal(size=(64,9))+1j*rng.normal(size=(64,9))
        frame = dict(role=np.array(["tp"]), windows={n:[((0,0,0),central(wave,n))]
                                                    for n in (64,32,16,8)})
        facts = {"all":{key:{"tp":1} for key in ("parent_32x9","parent_16x9","parent_8x9_pm1_union")}}
        _, routes = prepare_features(frame, facts, lambda labels, mask: {"tp":int(mask.sum())})
        self.assertEqual(routes["longest"][0][0],64)
        self.assertEqual(routes["same64"][0][0],64)
        np.testing.assert_array_equal(routes["longest"][0][1][8]["closure"],feature_sets(wave[28:36])["closure"])
        fit = {8:{"closure":(lambda f:f[:,1],.2,np.array([.1,.2,.3]))}}
        score, margin, observed = scores(routes["longest"],8,"closure",fit,2)
        self.assertGreaterEqual(score[0],0)
        self.assertTrue(np.isnan(margin[1]))
        np.testing.assert_array_equal(observed,[8,0])


if __name__=="__main__":
    unittest.main()
