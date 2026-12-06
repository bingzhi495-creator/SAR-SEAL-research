import unittest
from study import choose_window

class WindowTests(unittest.TestCase):
    def test_symmetric_and_nearest_shortfall(self):
        clock={3:0., 5:2., 8:5., 10:7.}
        self.assertEqual(choose_window(clock,5,6.),(8,3))
        self.assertEqual(choose_window(clock,5,2.),(5,None))
        self.assertEqual(choose_window({5:2.,8:5.},5,6.),(8,None))
