"""Inventory public dual-polarization training supply and exact native-track geometry."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path
import re
import sys
from xml.etree import ElementTree as ET

import numpy as np
from pyproj import Geod, Transformer
from shapely.geometry import Point, Polygon, shape
from shapely.ops import transform
from shapely.strtree import STRtree

HERE = Path(__file__).resolve().parent
DATES = ("20200511", "20200514", "20200706", "20200719")
WEST = ("20200724", "20200824", "20200910")
PATTERNS = re.compile(r"-VD_(\d+)_rescaled\.npy$")
ROLES = ("ship", "nonship", "uncertain")


def read(path):
    return json.loads(path.read_bytes())


def folders(root, day):
    geom = root / "third_development_footprint"
    signal = root / "third_development_signal"
    if day != DATES[0]:
        suffix = Path("additional") / day
        geom, signal = geom / suffix, signal / suffix
    return geom, signal / "private"


def archive_status(root):
    folder = root / "intake_local/range_cache/train/range_compressed_rescaled"
    size = int((folder / "length.txt").read_text())
    chunk = 32 * 1024 * 1024
    n = (size + chunk - 1) // chunk
    valid = sum(
        (file := folder / f"{i:05d}.bin").is_file()
        and file.stat().st_size == min(chunk, size - i * chunk)
        for i in range(n)
    )
    return dict(expected_archive_bytes=size, expected_chunks=n, locally_complete_by_chunk_sizes=(valid == n))


def roles_at_sea(path, sea, collapse):
    by_id = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            by_id[row["detect_id"]].append(row)
    roles, coords = [], []
    for groups in by_id.values():
        row = groups[0]
        lon, lat = float(row["detect_lon"]), float(row["detect_lat"])
        if not sea.covers(Point(lon, lat)):
            continue
        event, ambiguous = collapse(groups)
        assert not ambiguous
        role = "uncertain"
        if event["confidence"] in ("HIGH", "MEDIUM") and event["is_vessel"] is not None:
            role = "ship" if event["is_vessel"] else "nonship"
        roles.append(role)
        coords.append((lon, lat))
    return np.array(roles), np.array(coords).T


def reference_geometry(roles, lon, lat, source, radar, offsets):
    geod = Geod(ellps="WGS84")
    east, north = (offsets * np.array([20., -20.])).T
    lon13, lat13, _ = geod.fwd(
        np.broadcast_to(lon[:, None], (len(lon), len(offsets))),
        np.broadcast_to(lat[:, None], (len(lon), len(offsets))),
        np.broadcast_to(np.rad2deg(np.arctan2(east, north)), (len(lon), len(offsets))),
        np.broadcast_to(np.hypot(east, north), (len(lon), len(offsets))),
    )
    points = STRtree([Point(x, y) for x, y in zip(lon, lat, strict=True)])
    best = np.full(len(roles), -np.inf)
    at_center, at_stencil, nominal, has_raw = np.zeros((4, len(roles)), dtype=bool)
    for header, rows, raw_pair in source:
        params = tuple(radar.sensor_parameters(header, ann, rows) for ann in radar.SAFE)
        vh = params[1][0]
        ix = points.query(Polygon(zip(vh.longitudes, vh.latitudes, strict=True)), predicate="covers")
        if not len(ix):
            continue
        row, col = radar.inverse_bilinear(vh, lat13[ix], lon13[ix])
        xy_margin = np.minimum.reduce((row, col, 511 - row, 511 - col))
        mid = np.rint(vh.pulse(row) + .5).astype(int)
        usable, within = radar.window_support(params, mid.ravel(), row.ravel(), col.ravel(), rows)
        usable, within = (a.reshape(*row.shape, -1) for a in (usable, within))
        usable &= (xy_margin >= 0)[..., None]
        improved = usable[:, 0, -1] & (xy_margin[:, 0] > best[ix])
        ii = ix[improved]
        best[ii] = xy_margin[improved, 0]
        at_center[ii] = True
        at_stencil[ii] = np.all(usable[improved, :, -1], axis=1)
        nominal[ii] = at_stencil[ii] & np.all(within[improved, :, -1], axis=1)
        has_raw[ii] = at_stencil[ii] & raw_pair
    stages = (at_center, at_stencil, nominal, has_raw)
    labels = ("center_complete", "all_13_points_complete", "all_13_points_nominal",
              "all_13_points_complete_and_vv_materialized")
    counts = {
        label: {name: int(np.count_nonzero(account & (roles == name))) for name in ROLES}
        for label, account in zip(labels, stages, strict=True)
    }
    return counts


def audit(root):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(root)
    public = HERE.parent
    sys.path[:0] = [str(public / "west_nested_rd_observability"), str(root),
                    str(public / "echo_focus_guard")]
    import measure as radar
    from build_source_event_map import collapse
    from confirm import CORE, RING
    from third_development_footprint.admit import safe_coverage

    masks = ("ne", "gshhg")
    historical = read(root / "early_dual_inputs/pair_verification.json")["development_acquisitions"]
    retained = read(root / "later_polar_transfer/admission.json")["count_by_date"]
    west_water = {}
    for day in WEST:
        base = root / "later_acquisitions" / day / "private"
        feature, = read(base / "water_ne.geojson")["features"]
        west_water[day] = shape(feature["geometry"])
    projected_area = Transformer.from_crs(4326, 6933, always_xy=True).transform
    output = {"archive": archive_status(root), "dates": {}}
    for day in DATES:
        geom, signal = folders(root, day)
        selection = read(geom / "private/selection.json")
        keys = set(selection["chart_ids"])
        shapes = read(signal / "native_shapes.json")
        vh_paths = {
            PATTERNS.search(path.name)[1]: path
            for path in (signal / "native").glob("*-s-vh-*_rescaled.npy")
        }
        vv_dir = root / "later_polar_transfer/private" / day / "native_vv"
        vv_paths = {p.stem: p for p in vv_dir.glob("*.npy")}
        assert keys == set(vh_paths) == set(shapes)
        assert set(vv_paths) <= keys and len(vv_paths) == retained.get(day, 0)
        assert len(keys) == historical[day]["charts"]
        source = []
        for key in sorted(keys, key=int):
            head = ET.parse(signal / "native" / f"DB_OPENSAR_VD_{key}.xml").getroot()
            assert head.findtext("SARData/SARProduct") == selection["product"]
            a = np.load(vh_paths[key], mmap_mode="r", allow_pickle=False)
            assert a.shape == tuple(shapes[key]) and a.shape[1] == 512 and a.dtype == np.complex64
            if key in vv_paths:
                b = np.load(vv_paths[key], mmap_mode="r", allow_pickle=False)
                assert b.shape == a.shape and b.dtype == a.dtype
            source.append((head, a.shape[0], key in vv_paths))
        summary = read(geom / "reference.json")
        sea = shape(read(geom / "private/water_ne.geojson")["features"][0]["geometry"])
        roles, (lon, lat) = roles_at_sea(geom / "private/source.csv", sea, collapse)
        assert Counter(roles) == summary["sea"]["ne"]["roles"]
        early_footprint = safe_coverage(selection["product"])
        cross_area = {
            west: round(transform(projected_area, ocean.intersection(early_footprint)).area / 1e6, 6)
            for west, ocean in west_water.items()
        }
        output["dates"][day] = dict(
            published_matching_raw_pairs=len(keys),
            ordinary_complex64_vh_headers=len(vh_paths),
            recognized_ordinary_complex64_vv_headers=len(vv_paths),
            previous_audit_both_channels_all_zero=historical[day]["both_original_power_arrays_zero_among_these"],
            native_rows_min_max=summary["native_vh_height_range"],
            eligible_references_in_prior_physical_sea={m: summary["sea"][m]["roles"] for m in masks},
            prior_natural_earth_reference_only_geometry_256=reference_geometry(
                roles, lon, lat, source, radar, np.asarray([(c, r) for r, c in CORE + RING])),
            west_natural_earth_water_overlapping_early_full_safe_km2=cross_area,
        )
    output["signal_tracks_and_blind_candidate_scores_executed"] = False
    output["independent_final_test_scored"] = False
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.project.resolve())
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
