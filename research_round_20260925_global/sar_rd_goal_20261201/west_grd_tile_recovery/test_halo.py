"""Direct seam checks on synthetic tiles and on an optional ordinary local COG cache."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import halo
from halo import FastGRD, HaloGRD
from early_reference import utm


class Stub(HaloGRD):
    def __init__(self, image, absent=()):
        self.trials = []
        self.tile_height = self.tile_width = 8
        self.tile_cols = self.tile_rows = 3
        self.height, self.width = image.shape
        self._used = False
        self.receipt = {}
        self.image = image
        self.absent = absent

    def decoded_tiles(self, keys):
        for index in keys:
            self.trials.append(index)
            if index in self.absent:
                continue
            y, x = index // self.tile_cols * 8, index % self.tile_cols * 8
            yield index, self.image[y:y + 8, x:x + 8]


class TestHalo(unittest.TestCase):
    def test_four_blocks_and_one_pass(self):
        image = np.arange(1, 24 * 24 + 1, dtype=np.uint16).reshape(24, 24)
        rc = np.array([[4, 4], [8, 8], [7, 7], [9, 9]])
        test = Stub(image)
        with patch.object(halo, "ground_pixels", return_value=np.column_stack((np.arange(len(rc)), rc))):
            old, one, full = test.sample(np.zeros((len(rc), 2)))
        expected = [10 * np.log10(np.mean(image[y - 1:y + 2, x - 1:x + 2].astype("f8") ** 2))
                    for y, x in rc]
        np.testing.assert_allclose(full, expected, rtol=0, atol=1e-5)
        np.testing.assert_array_equal(np.isfinite(old), [True, False, False, False])
        np.testing.assert_array_equal(np.isfinite(one), [True, False, False, True])
        self.assertEqual(len(test.trials), len(set(test.trials)))
        self.assertEqual(test.receipt["seam_valid"], 2)

    def test_missing_and_stored_zeros(self):
        image = np.arange(1, 24 * 24 + 1, dtype=np.uint16).reshape(24, 24)
        image[8, 8], image[7, 16] = 0, 0
        rc = np.array([[8, 8], [8, 16], [8, 7], [3, 3]])
        test = Stub(image, absent=(3,))
        with patch.object(halo, "ground_pixels", return_value=np.column_stack((np.arange(len(rc)), rc))):
            old, one, full = test.sample(np.zeros((len(rc), 2)))
        np.testing.assert_array_equal(full, [np.nan, np.nan, np.nan, old[-1]])
        self.assertEqual(test.receipt["seam_missing_payload"], 2)
        self.assertEqual(test.receipt["seam_neighbor_nodata"], 1)

    def test_component_nodata_split(self):
        dn = np.ones((3, 9), dtype=np.uint16)
        seen = np.ones(dn.shape, dtype=bool)
        dn[0, 4], dn[1, 8], seen[2, 1] = 0, 0, False
        power, missing, center, neighbor = halo.seam_db(dn, seen)
        self.assertTrue(np.isnan(power).all())
        self.assertEqual((missing, center, neighbor), (1, 1, 1))


def check_ordinary(archive):
    checked = {}
    for day in ("20200824", "20200910"):
        current = json.loads((archive / f"inventory_{day}.json").read_text())["current"]
        args = current["product"], current["vh"], current["annotation"], 31, archive
        test = HaloGRD(*args)
        prior = FastGRD(*args)
        local = {int(p.stem): p for p in test.folder.glob("*.deflate")}

        @lru_cache(maxsize=4)
        def raw(index):
            if index in local:
                encoded = local[index].read_bytes()
                assert len(encoded) == test.page.databytecounts[index]
                return test.page.decode(encoded, index)[0][0, :, :, 0]
            return None

        def dn(y, x):
            iy, ry = divmod(y, test.tile_height)
            ix, rx = divmod(x, test.tile_width)
            tile = raw(iy * test.tile_cols + ix)
            return None if tile is None else int(tile[ry, rx])

        points = set()
        for t in local:
            y, x = t // test.tile_cols * test.tile_height, t % test.tile_cols * test.tile_width
            h, w = test.tile_height, test.tile_width
            for dy, dx in ((80, 80), (1, 10), (h - 2, 10), (0, 90), (90, 0),
                           (h - 1, 107), (107, w - 1), (h - 1, w - 1), (0, 0)):
                r, c = y + dy, x + dx
                if 3 <= r < test.height - 3 and 3 <= c < test.width - 3:
                    points.add((r, c))
        rc = np.array(sorted(points))
        la, lo = test.geometry.evaluate(rc)[0].T
        xy = utm(lo, la, 31)
        back = test.geometry.pixel(halo.inverse_utm(xy, 31))
        np.testing.assert_array_equal(np.rint(back).astype(int), rc)
        old, one, full = test.sample(xy)
        np.testing.assert_array_equal(old, prior.points(xy))
        errors = []
        for i, (y, x) in enumerate(rc):
            raw_dn = [dn(y + dy, x + dx) for dy, dx in halo.STENCIL]
            same_tile = (0 < y % test.tile_height < test.tile_height - 1
                         and 0 < x % test.tile_width < test.tile_width - 1)
            allowed = (None not in raw_dn and bool(raw_dn[4]) and (same_tile or all(raw_dn)))
            if allowed:
                expected = 10 * np.log10(max(np.mean(np.square(raw_dn, dtype="f8")), 1.))
                errors.append(abs(full[i] - expected))
                if same_tile:
                    np.testing.assert_array_equal(one[i], full[i])
            else:
                assert np.isnan(full[i])
        assert errors and max(errors) < 1e-5 and test.network_bytes == prior.network_bytes == 0
        assert test.receipt["seam_valid"] > 0
        checked[day] = dict(queries=len(rc), original_bitwise=int(np.isfinite(old).sum()),
                            same_tile_finite=int(np.isfinite(one).sum()),
                            cross_tile_finite=int(np.isfinite(full).sum()),
                            seam_missing_payload=test.receipt["seam_missing_payload"],
                            seam_valid=test.receipt["seam_valid"], maximum_direct_dn_error_db=float(max(errors)))
    return checked


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path)
    options = cli.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestHalo)
    if not unittest.TextTestRunner().run(suite).wasSuccessful():
        raise SystemExit(1)
    if options.archive:
        print(json.dumps(check_ordinary(options.archive), indent=2))
