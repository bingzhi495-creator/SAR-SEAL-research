"""Synthetic range-plan safety controls and exact ordinary archive comparison."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from sampling import HaloGRD, measure, open_assets, plan, plan_open, product_identity, required_keys, validate_asset
from early_reference import utm

PRODUCT = "S1A_IW_GRDH_1SDV_20200824T052155_20200824T052224_034044_03F3B6_6212"
URL = f"https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2020/8/24/IW/DV/{PRODUCT}"
ASSET = dict(product=PRODUCT, measurement=f"{URL}/measurement/iw-vh.tiff",
             annotation=f"{URL}/annotation/iw-vh.xml", date="20200824", relative_orbit=22,
             flight_direction="DESCENDING")


class SamplingTests(unittest.TestCase):
    def test_geometry_needs_all_four_tiles_at_corner(self):
        four_tiles = SimpleNamespace(tile_width=16, tile_height=16, tile_cols=2)
        self.assertEqual(required_keys(four_tiles, np.array([[0,8,8]])), (0,))
        self.assertEqual(required_keys(four_tiles, np.array([[0,15,15]])), (0,1,2,3))
        self.assertEqual(required_keys(four_tiles, np.array([[0,16,16]])), (0,1,2,3))
        self.assertEqual(required_keys(four_tiles, np.empty((0,3),dtype=int)), ())

    def test_official_product_identity_and_url(self):
        self.assertEqual(product_identity(PRODUCT), ("S1A", "20200824", 34044, 22))
        self.assertEqual(validate_asset(ASSET), ASSET)
        with self.assertRaises(ValueError):
            validate_asset(dict(ASSET, relative_orbit=23))
        with self.assertRaises(ValueError):
            validate_asset(dict(ASSET, measurement=ASSET["measurement"].replace("/8/","/9/")))
        with self.assertRaises(ValueError):
            validate_asset(dict(ASSET, annotation=ASSET["annotation"].replace("iw-vh","iw-vv")))


def check_archive(path):
    reader = HaloGRD(PRODUCT,ASSET["measurement"],ASSET["annotation"],31,path, fetch=False)
    permitted = sorted(int(p.stem) for p in (path/PRODUCT).glob("*.deflate"))[:12]
    if not permitted:
        raise RuntimeError("Expected ordinary closed archive tiles for exact offline test")
    rc = []
    for key in permitted:
        row, col = divmod(key,reader.tile_cols)
        for y,x in ((20,20),(32,64),(48,48),(64,64),(96,96),(128,128),(256,256)):
            r,c = row*reader.tile_height + y,col*reader.tile_width + x
            if r < reader.height-3 and c < reader.width-3:
                rc.append((r,c))
    latlon, _, _ = reader.geometry.evaluate(np.array(rc))
    utm_points = utm(latlon[:,1],latlon[:,0],31)
    points = np.r_[utm_points, [[np.nan,np.nan]]]
    established = reader.sample(points)[-1]
    p = plan([ASSET],path,31,points, network=False, per_asset_cap=0, total_cap=0)
    summary = p.report(full_intervals=True)
    measured,receipts = measure(p)
    assert summary["fits"] and summary["exact_network_upper_bytes"] == 0
    assert receipts[0]["network_bytes"] == 0
    assert np.isfinite(established).sum() > 0
    np.testing.assert_array_equal(measured,established)
    assert summary["union_geometric_points"] == reader.receipt["halo_geometric_points"]
    assert receipts[0]["local_tiles"] == reader.receipt["local_tiles"]
    try:
        measure(p)
    except RuntimeError:
        pass
    else:
        raise AssertionError("The same exact image-read plan was reusable")
    print(f"Ordinary archive point equality at {len(points)} queries, "
          f"{int(np.isfinite(established).sum())} finite and {receipts[0]['local_tiles']} tiles; zero transfer.")


def ascending_smoke(manifest, archive, cap, report):
    public = json.loads(manifest.read_text(encoding="utf8"))
    names = public["cases"]["20200824"]["groups"][0]["products"]
    asset = public["assets"][names[0]]
    readers = open_assets([asset], archive, 31, per_asset_cap=cap, total_cap=cap)
    reader = readers[0]
    y = (reader.height // (2*reader.tile_height))*reader.tile_height + reader.tile_height//2
    x = (reader.width // (2*reader.tile_width))*reader.tile_width + reader.tile_width//2
    rc = np.array([[y+dy,x+dx] for dy in (-12,0,12) for dx in (-12,0,12)])
    ll, _, _ = reader.geometry.evaluate(rc)
    points = utm(ll[:,1],ll[:,0],31)
    receipt = plan_open(readers,points,per_asset_cap=cap,total_cap=cap)
    denied = plan_open(readers,points,per_asset_cap=cap,total_cap=receipt.metadata_bytes)
    assert receipt.fits and not denied.fits and receipt.expected_range_bytes > 0
    try:
        measure(denied)
    except RuntimeError:
        pass
    else:
        raise AssertionError("The plan exceeded its explicit group cap")
    assert reader.network_bytes == receipt.metadata_bytes
    values, executed = measure(receipt)
    assert np.isfinite(values).all() and executed[0]["network_tiles"]==1
    result = dict(plan=receipt.report(full_intervals=True),execution=executed,
                  all_queries_use_tile_center_group=True, budget_refusal_verified=True,
                  candidate_or_label_read=False, raw_raster_written=False)
    if report is not None:
        report.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(f"Ascending actual range check: {np.isfinite(values).sum()} finite, "
          f"{executed[0]['network_bytes']} bytes including public header and XML.")


if __name__ == "__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--archive",type=Path)
    args.add_argument("--ascending-manifest",type=Path)
    args.add_argument("--report",type=Path)
    parsed=args.parse_args()
    archive=parsed.archive
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(SamplingTests)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)
    if archive is not None:
        check_archive(archive)
    if parsed.ascending_manifest is not None:
        if archive is None:
            args.error("--ascending-manifest also needs an ordinary --archive directory")
        ascending_smoke(parsed.ascending_manifest,archive,8 << 20,parsed.report)

