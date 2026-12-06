import unittest

from study import overlaps, parse_clips


class CameraClockTest(unittest.TestCase):
    def test_physical_clock_overlap_and_duplicate_text(self):
        clips = parse_clips("epoch 1600961941 to 1600962001. (epoch 1600961941 to 1600962001.)")
        self.assertEqual(clips, [(1600961941, 1600962001)])
        self.assertEqual(overlaps(clips[0], (1600962181, 1600962200)), 180)
        self.assertEqual(overlaps(clips[0], (1600962182, 1600962200)), 181)
        self.assertEqual(overlaps(clips[0], (1600961900, 1600961943)), 0)


if __name__ == "__main__":
    unittest.main()
