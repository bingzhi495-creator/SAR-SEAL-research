"""Check ground matching, uncertain labels and score ties on synthetic metre coordinates."""
import unittest

import numpy as np

from score_ground import curve, mark_scene


class GroundMatching(unittest.TestCase):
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
