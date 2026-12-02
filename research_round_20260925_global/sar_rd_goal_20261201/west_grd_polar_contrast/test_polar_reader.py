"""Validate separate VH/VV assets and optionally probe four genuine VV COG headers."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from polar_reader import MAX_NETWORK_BYTES, PolarGRD, PolarGeometry, paired_assets

PRODUCT = "S1A_IW_GRDH_1SDV_20200910T053004_20200910T053033_034292_03FC65_77DE"
ROOT = f"https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2020/9/10/IW/DV/{PRODUCT}"
VV = f"{ROOT}/measurement/iw-vv.tiff", f"{ROOT}/annotation/iw-vv.xml"
VH = f"{ROOT}/measurement/iw-vh.tiff", f"{ROOT}/annotation/iw-vh.xml"


def annotation(pol):
    values = [(r, c, 5. - r / 1000, 3. + c / 1000) for r in (0, 15) for c in (0, 15)]
    records = "".join(f"""<geolocationGridPoint>
<line>{r}</line><pixel>{c}</pixel><latitude>{lat}</latitude><longitude>{lon}</longitude>
</geolocationGridPoint>""" for r, c, lat, lon in values)
    return f"""<product><adsHeader><polarisation>{pol}</polarisation></adsHeader>
<numberOfLines>16</numberOfLines><numberOfSamples>16</numberOfSamples>
{records}</product>""".encode()


class TestPolar(unittest.TestCase):
    def test_pole_and_asset_mismatch_fail_before_read(self):
        for source, schema, pole in ((VH[0], VV[1], "VV"), (VV[0], VH[1], "VV"),
                                     (VV[0], VV[1], "HH"),
                                     (VV[0], VV[1].replace("/9/10/", "/9/11/"), "VV")):
            with self.assertRaises(ValueError):
                paired_assets(PRODUCT, source, schema, pole)
        with self.assertRaises(ValueError):
            PolarGeometry(annotation("VH"), "VV")
        with self.assertRaises(ValueError):
            PolarGRD(PRODUCT, *VV, 31, "separate_archive", polarization="VV",
                     max_network_bytes=MAX_NETWORK_BYTES + 1)

    def test_separate_cache_and_same_geometry(self):
        array = np.arange(256, dtype=np.uint16).reshape(16, 16)
        stream = io.BytesIO()
        tifffile.imwrite(stream, array, tile=(16, 16))
        seen = []

        def metadata(reader, name, asset, limit, start=None):
            seen.append((reader.folder.parent.name, name, asset))
            return annotation("VV") if name == "vv.xml" else stream.getvalue()

        with patch.object(PolarGRD, "_metadata", metadata, create=True):
            for root in (Path("archive"), Path("archive") / "VV"):
                r = PolarGRD(PRODUCT, *VV, 31, root, polarization="VV", fetch=False)
                assert r.folder.parent.parent.name == "archive"
                assert r.geometry.shape == (16, 16)
                xy = np.array([[4.997, 3.008], [4.986, 3.006]])
                np.testing.assert_allclose(r.geometry.pixel(xy), [[3, 8], [14, 6]], atol=1e-8)
        self.assertEqual([(cache, name) for cache, name, _ in seen],
                         [("VV", "vv.xml"), ("VV", "tiff_head.bin")] * 2)
        self.assertEqual([asset for _, _, asset in seen], list(reversed(VV)) * 2)


def probe(manifest, archive):
    source = json.loads(manifest.read_text(encoding="utf-8-sig"))
    def one(day):
        asset, = source[day]["groups"][2]
        measurement = asset["measurement"].removesuffix("iw-vh.tiff") + "iw-vv.tiff"
        schema = asset["annotation"].removesuffix("iw-vh.xml") + "iw-vv.xml"
        reader = PolarGRD(asset["product"], measurement, schema, source[day]["zone"], archive,
                          polarization="VV", max_network_bytes=8 << 20)
        assert reader.network_failures == 0 and reader.network_tiles == 0
        assert reader.folder.parent.name.upper() == "VV"
        return day, dict(product=asset["product"], asset_polarization=reader.polarization,
                         shape=list(reader.geometry.shape), native_block_shape=[reader.tile_height, reader.tile_width],
                         number_of_declared_image_tiles=len(reader.page.dataoffsets),
                         anonymous_metadata_and_header_bytes=reader.network_bytes, new_measurement_tiles=0)
    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(pool.map(one, ("20200719", "20200724", "20200824", "20200910")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--manifest", type=Path)
    cli.add_argument("--archive", type=Path)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestPolar)
    if not unittest.TextTestRunner().run(suite).wasSuccessful():
        raise SystemExit(1)
    if args.manifest:
        if args.archive is None:
            cli.error("--manifest needs the ordinary archive root")
        details = json.dumps(probe(args.manifest, args.archive), indent=2) + "\n"
        print(details, end="")
        if args.output:
            args.output.write_text(details, encoding="utf-8")
