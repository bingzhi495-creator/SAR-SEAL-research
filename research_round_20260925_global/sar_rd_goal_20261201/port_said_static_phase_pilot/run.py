"""A bounded, label-free check of Port Said RD geometry against companion GEC."""
import argparse
import base64
from datetime import timedelta
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from pyproj import Transformer
import requests
from scipy.stats import spearmanr
import shapely
from shapely.geometry import box, shape
from shapely.ops import transform, unary_union
import tifffile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "public_motion_rd_transfer"))
from measure import geometry, view_readout
from sample import PublicFile, calculate, metadata, read_window

CLOCK = HERE.parent / "port_said_clock_second_look" / "clock.json"
ADB = "https://api.github.com/repos/ADB-Data-Division/ais_passageways/contents/data/suez_canal.geojson"
PREFIX = 262_144
CPHD_CAP = 3 << 20
GEOCODED_CAP = 8 << 20
STEP_M = 24
EPSG = 32636
DOPPLER_SHIFT_BINS = 16


class LimitedCPHD(PublicFile):
    def part(self, start, amount):
        if amount > CPHD_CAP - self.total_read:
            raise ValueError("CPHD byte budget reached")
        return super().part(start, amount)


def api(session, url, fields):
    with session.get(url, headers={"Accept-Encoding": "identity"}, stream=True, timeout=(7, 12),
                     allow_redirects=False) as reply:
        assert reply.status_code == 200
        body = reply.raw.read(48_001)
        assert len(body) <= 48_000
    fields[url] = len(body)
    return json.loads(body)


def nominal_zone(phase, focused, adb, ocean_path):
    transform_to_utm = Transformer.from_crs(4326, EPSG, always_xy=True).transform
    sea = json.loads(ocean_path.read_bytes())["features"]
    coastal_geometry = shapely.make_valid(shape(phase["geometry"])).intersection(shape(focused["geometry"]))
    north_anchorage = shape(next(r for r in adb["features"] if r["properties"]["POI"] == "North")["geometry"])
    intersection = coastal_geometry.intersection(north_anchorage)
    sea_window = box(*intersection.bounds)
    ocean = unary_union([shape(f["geometry"]).intersection(sea_window) for f in sea
                         if shape(f["geometry"]).bounds and shape(f["geometry"]).intersects(sea_window)])
    joint = transform(transform_to_utm, intersection.intersection(ocean))
    assert joint.is_valid and joint.area > 10e6
    centered = joint.centroid
    crop = box(centered.x - 2000, centered.y - 2000, centered.x + 2000, centered.y + 2000)
    return joint, crop.intersection(joint.buffer(-250))


class FocusRanges:
    def __init__(self, session, url):
        self.session = session
        self.url = url
        self.etag = self.size = None
        self.ranges = []
        self.transferred = 0

    def part(self, start, size):
        assert 0 < size <= GEOCODED_CAP - self.transferred
        end = start + size - 1
        headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
        if self.etag:
            headers["If-Match"] = self.etag
        with self.session.get(self.url, params={"focus_interval": f"{start}-{end}"}, headers=headers,
                              timeout=(8, 12), stream=True, allow_redirects=False) as reply:
            assert reply.status_code == 206
            span = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", reply.headers["Content-Range"])
            assert span and tuple(map(int, span.groups()[:2])) == (start, end)
            current = (reply.headers["ETag"], int(span[3]))
            if self.etag is not None:
                assert current == (self.etag, self.size)
            self.etag, self.size = current
            body = reply.raw.read(size)
            assert len(body) == size
        self.transferred += size
        self.ranges.append([start, end])
        return body


def focus_at(reader, x, y, stac):
    header = reader.part(0, PREFIX)
    with tifffile.TiffFile(BytesIO(header)) as handle:
        base = handle.pages[0]
        overview = handle.pages[5]
        assert overview.dtype == base.dtype and overview.axes == "YX" and overview.is_tiled
        assert base.axes == "YX" and base.samplesperpixel == 1 and base.tags[42113].value == "0"
        assert stac["proj:epsg"] == EPSG and tuple(stac["proj:shape"]) == tuple(base.shape)
        sx, sy, _ = base.tags[33550].value
        xp, yp = base.tags[33922].value[3:5]
        st = stac["proj:transform"]
        assert np.allclose((sx, xp, -sy, yp), (st[0], st[2], st[4], st[5]), rtol=0, atol=1e-9)
        w0, h0 = base.imagewidth, base.imagelength
        width, height = overview.imagewidth, overview.imagelength
        assert abs(w0 / width - 32) < .1 and abs(h0 / height - 32) < .1
        c = (x - xp) / (sx * w0 / width) - .5
        r = (yp - y) / (sy * h0 / height) - .5
        floor_c, floor_r = np.floor(c).astype(int), np.floor(r).astype(int)
        inside = (floor_c >= 0) & (floor_c + 1 < width) & (floor_r >= 0) & (floor_r + 1 < height)
        tile_w, tile_h = overview.tilewidth, overview.tilelength
        across = (width + tile_w - 1) // tile_w
        tiles = {}
        min_c, max_c = floor_c[inside].min(), (floor_c[inside] + 1).max()
        min_r, max_r = floor_r[inside].min(), (floor_r[inside] + 1).max()
        for j in range(min_r // tile_h, max_r // tile_h + 1):
            for i in range(min_c // tile_w, max_c // tile_w + 1):
                index = int(j * across + i)
                data = reader.part(overview.dataoffsets[index], overview.databytecounts[index])
                tiles[index] = overview.decode(data, index)[0][0, :, :, 0]
        values = np.full((4, len(x)), np.nan)
        pairs = [(0, 0), (0, 1), (1, 0), (1, 1)]
        for j, (dy, dx) in enumerate(pairs):
            rr, cc = floor_r + dy, floor_c + dx
            ind = (rr // tile_h) * across + cc // tile_w
            for index, tile in tiles.items():
                keep = inside & (ind == index)
                values[j, keep] = tile[rr[keep] % tile_h, cc[keep] % tile_w]
        dx, dy = c - floor_c, r - floor_r
        support = np.all(np.isfinite(values) & (values > 0), axis=0)
        weights = np.stack([(1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy])
        out = np.where(support, np.sum(values * weights, axis=0), np.nan)
        return out, dict(overview_level=5, nominal_decimation=32, tiles_read=len(tiles), overview_shape=[height, width],
                         overview_effective_spacing_metres=[sx * w0 / width, sy * h0 / height],
                         focused_tiff_range_bytes=reader.transferred, focused_tiff_offsets=reader.ranges)


def run(args):
    sys.path.insert(0, str(args.project / "denmark_rd_blind_search"))
    from search import domain_geometry, ring_sum, score_grid
    clock = json.loads(CLOCK.read_bytes())
    session = requests.Session()
    session.trust_env = False
    files = {}
    phase, focused = [api(session, rec["url"], files) for rec in clock["non_range_metadata_objects"][:2]]
    assert phase["properties"]["capella:collect_id"] == focused["properties"]["capella:collect_id"] == clock["collect_id"]
    adb = json.loads(base64.b64decode(api(session, ADB, files)["content"]))
    joint, fixed = nominal_zone(phase, focused, adb, args.ocean)
    assert fixed.area > 0 and fixed.is_valid
    print("Registered static-water subset, km2", fixed.area / 1e6, flush=True)
    cp = LimitedCPHD(clock["cphd"])
    cp.session.trust_env = False
    try:
        m = metadata(cp)
        xyz, basis, active = geometry(m[1])
        projector = Transformer.from_crs(4978, EPSG, always_xy=True)
        for i in (-1, 1):
            for j in (-1, 1):
                a = xyz + (i * basis[0] + j * basis[1]) * STEP_M / 4
                x, y, _ = projector.transform(*np.moveaxis(a, -1, 0))
                active &= shapely.contains_xy(fixed, x, y)
        assert active.sum() >= 1000
        z, p, first = read_window(cp, m)
        spectrum = calculate(m[3], z, p)
        view_count = len(z)
        del z
        pt = xyz[active]
        centers = p["TxTime"].mean()
        static = np.zeros((1, 3))
        correct = view_readout(pt, static, centers, p, spectrum, m[3])[0]
        reverse = view_readout(pt, static, centers, p, spectrum, -m[3])[0]
        spectrum["power"] = np.roll(spectrum["power"], -DOPPLER_SHIFT_BINS, axis=0)
        shifted = view_readout(pt, static, centers, p, spectrum, m[3])[0]
        xx, yy, _ = projector.transform(*np.moveaxis(xyz, -1, 0))
        xy = np.stack((xx, yy), axis=-1)
        url = focused["assets"]["HH"]["href"].replace("capella-open-data.s3.amazonaws.com",
                                                       "capella-open-data.s3.us-west-2.amazonaws.com")
        focal, focal_note = focus_at(FocusRanges(session, url), xx[active], yy[active], focused["properties"])
        frames = [np.full(active.shape, np.nan) for _ in range(4)]
        trials = ("true_rd", "opposite_doppler", "plus_16_doppler_bins")
        for frame, data in zip(frames, (correct, reverse, shifted, focal), strict=True):
            frame[active] = data
        valid = active & np.logical_and.reduce([np.isfinite(a) & (a > 0) for a in frames])
        count = ring_sum(valid.astype("i4"))
        usable = valid & (count >= 36)
        usable[[0, -1], :] = False
        usable[:, [0, -1]] = False
        ranks = [score_grid(frame, valid, usable, count) for frame in frames]
        local = usable & np.logical_and.reduce([np.isfinite(v) for v in ranks])
        _, area = domain_geometry(xy, local)
        assert area > 0 and local.sum() >= 1000
        metrics = {k: dict(raw_power_spearman=float(spearmanr(frame[valid], frames[-1][valid]).statistic),
                           local_score_spearman=float(spearmanr(rank[local], ranks[-1][local]).statistic))
                   for k, frame, rank in zip(trials, frames[:3], ranks[:3], strict=True)}
        origin = pd.Timestamp(m[1].findtext("Global/Timeline/CollectionStart"))
        adjusted = clock["tx"]["offset_fitted_only_at_center_seconds"]
        utc = [(origin + pd.to_timedelta(t + adjusted, unit="s")).isoformat()
               for t in (p["TxTime"][0], centers, p["TxTime"][-1])]
        result = dict(zone_km2=joint.area / 1e6, registered_square_intersection_km2=fixed.area / 1e6,
                      cells_geometrically_eligible=int(active.sum()), cells_same_power_support=int(valid.sum()),
                      cells_same_local_background_support=int(local.sum()), common_local_scored_area_km2=area / 1e6,
                      cphd_bytes=cp.total_read, cphd_used_signal_bytes=view_count * clock["cphd_frequency_samples"] * 4,
                      source_catalogue_metadata_bytes=files, first_vector=first, effective_pulses=view_count,
                      measured_provider_adjusted_first_center_last_tx_utc=utc, focus=focal_note,
                      cphd_spectrum_shape=list(spectrum["power"].shape), cphd_numeric_receipt=spectrum["aq"],
                      frequency_shift_bins=DOPPLER_SHIFT_BINS, rank_checks_against_same_collect_gec=metrics,
                      protocol_sha256=sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(),
                      ships_labelled=0, independent_reference_used=False, detector_evaluation=False)
    finally:
        cp.close()
        session.close()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--ocean", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    outcome = run(args)
    with args.output.open("x", encoding="utf-8") as out:
        out.write(json.dumps(outcome, allow_nan=False, indent=2) + "\n")
    print(json.dumps(outcome["rank_checks_against_same_collect_gec"], indent=2), flush=True)
