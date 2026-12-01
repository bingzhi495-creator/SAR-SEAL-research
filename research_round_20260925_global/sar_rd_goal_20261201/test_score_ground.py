"""Check ground matching, uncertain labels and score ties on synthetic metre coordinates."""
import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from score_ground import curve, geocode, mark_scene, read_predictions


class GroundMatching(unittest.TestCase):
    def test_every_box_requires_a_score(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "predictions.json"
            path.write_text(json.dumps({"23": {"boxes": [[0, 0, 2, 4]], "scores": []}}))
            args = SimpleNamespace(format="projected", predictions=path)
            with self.assertRaisesRegex(ValueError, "differ in size for chart 23"):
                read_predictions(args)

    def test_full_prediction_roster_does_not_replace_missing_chart(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "predictions.json"
            pieces = {str(i): None for i in range(311)}
            rows = {k: {"boxes": [], "scores": []} for k in pieces}
            path.write_text(json.dumps(rows))
            args = SimpleNamespace(format="projected", predictions=path, validation=Path(d))
            with self.assertRaisesRegex(ValueError, "Signal coverage differs"):
                geocode(args, {}, pieces)

    def test_repeated_ship_and_unmatched_contact(self):
        point = lambda m: np.array([float(m),0,0])
        events = [(r,point(i)) for r,i in (("ship",0),("nonship",800),("uncertain",1600))]
        calls = [(s,point(i),patch) for s,i,patch in (
            (.9,15,"a"),(.8,19,"b"),(.7,21,"a"),(.6,900,"a"),(.5,1580,"a"),(.4,3000,"a"))]
        marked, merged = mark_scene(events, calls)
        self.assertEqual(merged,1)
        self.assertEqual([r[1] for r in marked],["tp","duplicate","explicit_nonship","ignored","unmatched"])
        last=curve(marked,1,2000)[-1]
        self.assertEqual((last["tp"],last["fp"],last["fn"],last["fp_per_1000_km2"]),(1,3,0,1.5))

    def test_tie_and_empty_reference(self):
        marked, merged = mark_scene([],[(.5,np.zeros(3),"a")])
        self.assertEqual((marked,merged),([(.5,"unmatched")],0))
        scores=curve([(.8,"tp"),(.8,"explicit_nonship")],2,2000)
        self.assertEqual(len(scores),1)
        self.assertEqual((scores[0]["precision"],scores[0]["recall"]),(.5,.5))


if __name__=="__main__":
    unittest.main()
