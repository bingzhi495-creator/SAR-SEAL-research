"""Verify native-resolution focused VV/VH availability at all four locked historic AIS keys."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
import requests
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import convolve
import shapely
from shapely.geometry import Point, shape
from shapely.ops import transform, unary_union
import tifffile

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path[:0] = [
    str(PUBLIC / "norway_06685c_focused_review_admission"),
    str(PUBLIC / "west_grd_novelty"),
]
from probe_focused_coverage import GRD, HEADER, SLICES, Overview
from raster import RasterGeometry

KYST = "https://kystdatahuset.kystverket.no/ws/api/ais/positions/within-bbox-time"
GROUP_SOURCE = dict(zip((30, 33), SLICES))
POLARIZATIONS = ("vv", "vh")
CAP = 16_000_000
STEP_M = 10
OUTER = 450
INNER = 150
DARK_START = 250
MIN_NEIGHBORHOODS = 100
MIN_VALID_FRACTION = 0.9
CONTRAST_MARKER = 6.0
KERNEL = np.ones((3, 3), dtype=np.int16)


def clock(value):
    time = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if time.tzinfo is None:
        time = time.replace(tzinfo=timezone.utc)
    if time.date().isoformat() != "2024-03-11":
        raise ValueError("Unexpected day in recorded time")
    return time.timestamp()


def get_anchors(ordinary, forward, reverse):
    old = {g: shapely.from_wkb((ordinary / f"domain_{g}.wkb").read_bytes()) for g in GROUP_SOURCE}
    combined = unary_union(list(old.values()))
    if not all(g.is_valid for g in old.values()) or abs(combined.area / 1e6 - 641.604291096447) > 1e-8:
        raise ValueError("The ordinary polygons do not reproduce the published historical geometry")
    query_bounds = transform(reverse, combined.buffer(4_000)).envelope
    params = {
        "bbox": ",".join(f"{x:.5f}" for x in query_bounds.bounds),
        "start": "202403111541", "end": "202403111546", "minSpeed": 0,
    }
    expected = json.loads((PUBLIC / "norway_06685c_ais_grid_membership/audit.json").read_bytes())
    response_body = None
    for env in (True, False):
        try:
            with requests.Session() as session:
                session.trust_env = env
                with session.post(KYST, json=params, headers={"Accept-Encoding": "identity"},
                                  timeout=(8, 16), stream=True, auth=lambda req: req) as response:
                    response.raise_for_status()
                    response_body = response.raw.read(95_001, decode_content=True)
            break
        except requests.RequestException:
            continue
    if not response_body or len(response_body) > 95_000:
        raise ValueError("No bounded official AIS query response")
    doc = json.loads(response_body)
    if doc.get("success") is not True:
        raise ValueError("Official public AIS query did not succeed")
    tracks = defaultdict(lambda: defaultdict(set))
    for key, time, lon, lat, *_ in doc["data"]:
        if not query_bounds.covers(Point(lon, lat)):
            raise ValueError("Outside historical public query rectangle")
        tracks[key][clock(time)].add((lon, lat))
    if (len(doc["data"]), len(tracks)) != (91, 10) or any(
        len(p) != 1 for t in tracks.values() for p in t.values()
    ):
        raise ValueError("The public AIS reply no longer reproduces the known historical support")
    fresh_hash = sha256(response_body).hexdigest()
    clocks = json.loads((PUBLIC / "norway_06685c_focused_clock_water/audit.json").read_bytes())
    prior_memberships = expected["nominal_membership_only"]["250"]["30"]
    contacts = defaultdict(list)
    for group in GROUP_SOURCE:
        endpoints = clocks["per_group"][str(group)]["first_last_utc"]
        target = sum(map(clock, endpoints)) / 2
        for key, loc in tracks.items():
            left = max((t for t in loc if t <= target), default=None)
            right = min((t for t in loc if t >= target), default=None)
            if left is None or right is None or max(target - left, right - target) > 30:
                continue
            before = np.array(next(iter(loc[left])))
            after = np.array(next(iter(loc[right])))
            point = before if left == right else before + ((target - left) / (right - left)) * (after - before)
            x, y = forward(*point)
            if old[group].covers(Point(x, y)):
                contacts[group].append((key, x, y))
        locked_count = prior_memberships["by_group"][str(group)]["actual_window_members_previously_local_to_group"]
        if len(contacts[group]) != locked_count:
            raise ValueError("Original group reference count differs from admitted window intersection")
    identifiers = {key for values in contacts.values() for key, _, _ in values}
    if len(identifiers) != 4 or sum(map(len, contacts.values())) != 5:
        raise ValueError("The original four keys and five contacts were not reproduced")
    return contacts, {
        "url": KYST, "query": params, "body_bytes": len(response_body), "sha256": fresh_hash,
        "matches_published_anonymous_ais_body_hash": (
            fresh_hash == expected["anonymous_public_ais_receipt"]["sha256"]
        ),
        "positions_in_reply": len(doc["data"]), "keys_in_reply": len(tracks),
        "admitted_keys": len(identifiers), "admitted_contacts": sum(map(len, contacts.values())),
        "group_contact_count": {group: len(rows) for group, rows in contacts.items()},
    }


class NativeFocused(Overview):
    """Use the existing bounded range transport at native IFD page 0."""
    def __init__(self, product, pol):
        self.product, self.pol = product, pol
        self.url = GRD + product + f"/measurement/iw-{pol}.tiff"
        self.etag = self.total = None
        self.receipts = []
        head = self.read(0, HEADER)
        with tifffile.TiffFile(BytesIO(head)) as f:
            page = f.pages[0]
            assert f.byteorder == "<" and page.geotiff_tags["GeographicTypeGeoKey"] == 4326
            assert (page.is_tiled and page.dtype == np.dtype("uint16") and page.samplesperpixel == 1
                    and page.compression in (8, 32946) and page.predictor == 1)
            assert page.tags["GDAL_NODATA"].value == "0"
            ties = np.reshape(page.tags["ModelTiepointTag"].value, (-1, 6))
            self.levels = {1: (page.shape, page.tilelength, page.tilewidth,
                               page.dataoffsets, page.databytecounts)}
        self.geometry = self.make_geometry(ties)
        self.inverse = self.invert_lonlat_to_colrow

    def make_geometry(self, ties):
        order = np.lexsort((ties[:, 0], ties[:, 1]))
        sorted_ties = ties[order]
        geometry = RasterGeometry.__new__(RasterGeometry)
        geometry.rows = np.unique(sorted_ties[:, 1])
        geometry.cols = np.unique(sorted_ties[:, 0])
        rows, cols = np.meshgrid(geometry.rows, geometry.cols, indexing="ij")
        expected = np.column_stack((rows.ravel(), cols.ravel()))
        assert np.array_equal(sorted_ties[:, [1, 0]], expected)
        geometry.shape = self.levels[1][0]
        geometry.latlon = sorted_ties[:, [4, 3]].reshape(*rows.shape, 2)
        geometry.initial = LinearNDInterpolator(sorted_ties[:, [4, 3]], expected)
        return geometry

    def invert_lonlat_to_colrow(self, lonlat):
        return self.geometry.pixel(lonlat[:, ::-1])[:, ::-1] + 0.5


def windows_for_groups(contacts, reverse, ocean):
    axis = np.arange(-OUTER - STEP_M, OUTER + STEP_M + 1, STEP_M)
    x, y = np.meshgrid(axis, axis)
    radius = np.hypot(x, y)
    core = radius <= INNER
    background = (radius >= DARK_START) & (radius <= OUTER)
    grids = {}
    for group, rows in contacts.items():
        samples, settings = [], []
        for key, px, py in rows:
            east = px + x
            north = py + y
            wet = shapely.intersects_xy(ocean, east, north)
            # Include a one-pixel halo beyond the annulus only as support for the fixed local mean.
            halo = convolve((core | background).astype(np.int16), KERNEL, mode="constant") > 0
            keep = wet & halo
            lon, lat = reverse(east[keep], north[keep])
            samples.append(np.column_stack((lon, lat)))
            wet_support = convolve(wet.astype(np.int16), KERNEL, mode="constant") == 9
            settings.append((key, keep, wet_support, core, background, len(lon)))
        grids[group] = (np.concatenate(samples), settings)
    return grids


def summarize(grids, sampled):
    results = defaultdict(list)
    for group, (_, settings) in grids.items():
        start = 0
        for key, keep, wet, core, background, n in settings:
            amplitudes = {}
            valid = {}
            shared = wet.copy()
            for pol in POLARIZATIONS:
                window = np.zeros(wet.shape, dtype=np.float64)
                window[keep] = sampled[group, pol][start : start + n]
                valid[pol] = convolve((window > 0).astype(np.int16), KERNEL, mode="constant") == 9
                shared &= valid[pol]
                amplitudes[pol] = convolve(window**2 / 9, KERNEL, mode="constant")
            masks = (core, background)
            expected = np.array([(mask & wet).sum() for mask in masks])
            coverage_by_pol = {
                pol: np.array([(mask & wet & valid[pol]).sum() for mask in masks]) for pol in POLARIZATIONS
            }
            actual = np.array([(mask & shared).sum() for mask in masks])
            joint_ok = bool(np.all(expected >= MIN_NEIGHBORHOODS)
                            and np.all(actual >= MIN_VALID_FRACTION * expected))
            if joint_ok:
                contrast = {
                    pol: float(10 * np.log10(power[core & shared].max() /
                                            np.median(power[background & shared])))
                    for pol, power in amplitudes.items()
                }
            else:
                contrast = None
            results[group].append((key, expected, actual, coverage_by_pol, joint_ok, contrast))
            start += n
    rows = [item for row in results.values() for item in row]
    readable = {row[0] for row in rows if row[4]}
    summary = {
        "contacts_total": len(rows),
        "contacts_jointly_readable": sum(row[4] for row in rows),
        "distinct_keys_with_at_least_one_jointly_readable_contact": len(readable),
        "distinct_keys_with_all_contacts_jointly_readable": len(
            {row[0] for row in rows} - {row[0] for row in rows if not row[4]}
        ),
        "joint_wet_neighborhood_retention_minimum": float(min(
            np.min(np.divide(row[2], row[1], where=row[1] > 0,
                             out=np.ones_like(row[1], dtype=float))) for row in rows
        )),
        "contacts_by_polarization": {},
        "per_group_availability": {
            group: {"jointly_readable": sum(row[4] for row in r), "planned": len(r)}
            for group, r in results.items()
        },
    }
    for pol in POLARIZATIONS:
        vals = [row[5][pol] for row in rows if row[5] is not None]
        summary["contacts_by_polarization"][pol] = {
            "contacts_readable": sum(bool(
                np.all(row[1] >= MIN_NEIGHBORHOODS)
                and np.all(row[3][pol] >= MIN_VALID_FRACTION * row[1])
            ) for row in rows),
            "contrasts_at_least_6_db_on_joint_contacts": sum(v >= CONTRAST_MARKER for v in vals),
            "contrast_range_db_if_jointly_readable": [min(vals), max(vals)] if vals else None,
            "contrast_median_db_if_jointly_readable": float(np.median(vals)) if vals else None,
        }
    summary["contacts_both_polarizations_at_least_6_db"] = sum(
        all(value >= CONTRAST_MARKER for value in row[5].values())
        for row in rows if row[5] is not None
    )
    return summary


def main(old, cache, *, plan_only=False):
    sys.path.append(str(cache / "deps"))
    from pyproj import Transformer
    forward = Transformer.from_crs(4326, 3035, always_xy=True).transform
    reverse = Transformer.from_crs(3035, 4326, always_xy=True).transform
    contacts, ais = get_anchors(old, forward, reverse)
    geo = shape(json.loads((cache / "ocean.json").read_bytes())["features"][0]["geometry"])
    # The 4 km AIS query buffer also makes the public coarse ocean clip safe for a 460 m window.
    box = shapely.box(*map(float, ais["query"]["bbox"].split(",")))
    ocean = transform(forward, geo.intersection(box))
    grids = windows_for_groups(contacts, reverse, ocean)
    keys = [(g, pol) for g in GROUP_SOURCE for pol in POLARIZATIONS]
    with ThreadPoolExecutor(max_workers=4) as pool:
        sources = dict(zip(keys, pool.map(
            lambda pair: NativeFocused(GROUP_SOURCE[pair[0]], pair[1]), keys
        )))
    plans = {key: source.plan(grids[key[0]][0], 1) for key, source in sources.items()}
    planned = sum(plan[2] + HEADER for plan in plans.values())
    common = {
        "protocol_sha256": sha256((HERE / "PROTOCOL.md").read_bytes()).hexdigest(),
        "ais": ais, "tiff_cap_bytes": CAP, "exact_plan_tiff_bytes": planned,
        "tiff_planned_by_asset": {
            f"{group}_{pol}": {"native_tiles": len(plan[1]), "tile_bytes": plan[2]}
            for (group, pol), plan in plans.items()
        },
        "chart_sample_counts": {group: len(samples) for group, (samples, _) in grids.items()},
        "native_sample_counts_after_raster_inversion": {
            f"{group}_{pol}": int((plan[0][:, 2] >= 0).sum())
            for (group, pol), plan in plans.items()
        },
        "stage_no_individual_coordinates_or_scores": True,
    }
    if planned > CAP:
        return {**common, "completed": False, "failure": "planned native bytes exceeded the locked cap"}
    if plan_only:
        return {**common, "headers_read_bytes": 4 * HEADER, "selected_measurement_bytes_read": 0}
    with ThreadPoolExecutor(max_workers=2) as pool:
        parts = {
            key: pool.submit(source.values, plans[key][0], plans[key][1], 1) for key, source in sources.items()
        }
        sampled = {key: work.result() for key, work in parts.items()}
    receipts = {
        f"{g}_{pol}": {
            "public_measurement_url": source.url, "object_size": source.total, "etag": source.etag,
            "bytes_received": sum(item["bytes"] for item in source.receipts),
            "sampled_blocks_hashed_in_range_order": [
                item["sha256"] for item in sorted(source.receipts, key=lambda item: item["offset"])
            ],
        }
        for (g, pol), source in sources.items()
    }
    if sum(row["bytes_received"] for row in receipts.values()) != planned:
        raise ValueError("Confirmed successful payload does not equal the frozen tile plan")
    return {**common, "completed": True, "transport_receipts": receipts, "readability": summarize(grids, sampled)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(main(args.geometry, args.cache, plan_only=args.plan_only), sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
