"""Join two independent focused-image pilot reads and fixed native RD outputs."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image
from pyproj import Transformer
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LOCATION = ROOT / "baltic_44a7_two_group_native_location"
CORPUS = ROOT / "baltic_44a7_focused_blind_corpus"
SOURCE_FILES = {"103D": "coverage.json", "E717": "e717_coverage.json"}
SOURCE_DIR = {"103D": "baltic_44a7_focused_grd_local_only", "E717": "baltic_44a7_focused_e717_grd_local_only"}
TILE_NUMBERS = (4, 10, 11, 18, 19, 21, 26, 36, 44, 45, 60, 61, 64, 66, 67, 75, 96, 106, 110, 113)
CATEGORIES = {"vessel_like", "unclassified", "likely_infrastructure_or_artifact"}
RADII = (120, 200, 240)
PANELS = ((8, 24), (328, 24), (8, 363), (328, 363))
GRID = Transformer.from_crs(32633, 6933, always_xy=True)
WGS = Transformer.from_crs(4326, 6933, always_xy=True)
TO_UTM = Transformer.from_crs(6933, 32633, always_xy=True)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    with path.open("xb") as out:
        out.write((json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf8"))
    return digest(path)


def pixel_position(tile, x, y):
    return tile["grid_x"] * 4000 + (x + .5) * 12.5, (tile["grid_y"] + 1) * 4000 - (y + .5) * 12.5


def assignments(distance, limit):
    if min(distance.shape) == 0:
        return {}
    feasible = distance <= limit
    missing_cost = (min(distance.shape) + 1) * (limit + 1)
    a, b = linear_sum_assignment(np.where(feasible, distance, missing_cost))
    return {int(i): int(j) for i, j in zip(a, b, strict=True) if feasible[i, j]}


def normalized_key(source, name):
    return source.strip().upper(), "tile-" + str(int(name.strip().rsplit("-", 1)[-1])).zfill(3)


def input_masks(geometry, local_root):
    names = [f"tile-{n:03d}" for n in TILE_NUMBERS]
    tiles = {tile["key"]: tile for tile in geometry["lattice_tiles"] if tile["key"] in names}
    if set(tiles) != set(names):
        raise ValueError("A predefined tile is missing")
    masks = {}
    for source, name in SOURCE_FILES.items():
        coverage = {v["key"]: v for v in read(CORPUS / name)["preview_panel_metadata"]}
        for tile in tiles:
            image_path = local_root / SOURCE_DIR[source] / (tile + ".png")
            if digest(image_path) != coverage[tile]["display_sha256"]:
                raise ValueError("The reviewed display image differs from the fixed input")
            with Image.open(image_path) as image:
                a = np.asarray(image.convert("L"))
            mask = np.logical_or.reduce([a[y:y+320, x:x+320] != 26 for x, y in PANELS])
            if int(mask.sum()) != coverage[tile]["joint_valid_pixels"]:
                raise ValueError("Inferred visible mask differs from the measured dual-pol pixel count")
            masks[source, tile] = mask
    return tiles, masks


def records(reader, tiles, masks):
    status = {}
    with (reader / "tile_status.csv").open(newline="", encoding="utf-8-sig") as table:
        for row in csv.DictReader(table):
            key = normalized_key(row["source"], row["tile_id"])
            if key not in masks or key in status:
                raise ValueError("Unexpected or repeated reviewed tile")
            text = row["status"].strip().lower()
            if text not in {"complete", "no_data"} or (text == "no_data") != (not masks[key].any()):
                raise ValueError("The reader status differs from the measured support")
            status[key] = text
    marks = []
    with (reader / "marks.csv").open(newline="", encoding="utf-8-sig") as table:
        for row in csv.DictReader(table):
            key = normalized_key(row["source"], row["tile_id"])
            label = row["classification"].strip().lower()
            confidence = row["confidence"].strip().lower()
            x, y = int(row["column_x_px"]), int(row["row_y_px"])
            if label not in CATEGORIES or confidence not in {"high", "medium", "low"}:
                raise ValueError("Reader category lies outside the registered vocabulary")
            if not (0 <= x < 320 and 0 <= y < 320) or status.get(key) != "complete":
                raise ValueError("Marker does not belong to a completed review panel")
            mark = (key, x, y, label, confidence, pixel_position(tiles[key[1]], x, y))
            marks.append(mark)
    return status, marks


def utm_positions(points):
    xy = np.asarray(points, float).reshape(-1, 2)
    return np.column_stack(TO_UTM.transform(*xy.T))


def common_points(first, second, masks, limit):
    observed = {"one": [], "two": []}
    completed = {key for key, m in masks.items() if m.any() and first[0].get(key) == second[0].get(key) == "complete"}
    for name, rows in zip(observed, (first[1], second[1]), strict=True):
        observed[name] = [m for m in rows if m[0] in completed and masks[m[0]][m[2], m[1]]]
    matches = []
    totals = {}
    for source in SOURCE_FILES:
        a, b = ([m for m in observed[k] if m[0][0] == source] for k in observed)
        values = cdist(utm_positions([m[-1] for m in a]), utm_positions([m[-1] for m in b]))
        index = assignments(values, limit)
        similar = Counter((a[i][3], b[j][3]) for i, j in index.items())
        totals[source] = dict(reader_one=len(a), reader_two=len(b), one_to_one=len(index),
                             same_label=sum(v for (i, j), v in similar.items() if i == j),
                             both_vessel_like=similar["vessel_like", "vessel_like"],
                             median_distance_m=float(np.median([values[i, j] for i, j in index.items()])) if index else None)
        for i, j in index.items():
            matches.append((source, (np.asarray(a[i][-1]) + b[j][-1]) / 2., a[i][3] == b[j][3] == "vessel_like"))
    excluded = {}
    for name, (_, rows) in zip(observed, (first, second), strict=True):
        excluded[name] = dict(on_outside_mask=sum(not masks[m[0]][m[2], m[1]] for m in rows),
                              not_in_dual_completed_scope=sum(m[0] not in completed for m in rows))
    return matches, totals, completed, excluded


def staged_inputs(geometry, local_root, one_path, two_path):
    tiles, masks = input_masks(geometry, local_root)
    one, two = (records(path, tiles, masks) for path in (one_path, two_path))
    pairs, strict, completed, excluded = common_points(one, two, masks, 50)
    _, broad, _, _ = common_points(one, two, masks, 100)
    sources = {
        source: dict(reviewed_one=sum(key[0] == source and val == "complete" for key, val in one[0].items()),
                     reviewed_two=sum(key[0] == source and val == "complete" for key, val in two[0].items()),
                     common_active_tiles=sum(key[0] == source for key in completed),
                     common_reviewed_pixels=sum(int(masks[key].sum()) for key in completed if key[0] == source))
        for source in SOURCE_FILES
    }
    area = sum(v["common_reviewed_pixels"] for v in sources.values()) * 12.5**2 / 1e6
    report = dict(source_review_scope=sources, conditional_focused_review_km2=area,
                  visual_pairs_50_m=strict, visual_pairs_100_m=broad, excluded=excluded,
                  reader_one_role="independent_visual_model_pass", reader_two_role="independent_visual_model_pass",
                  formal_confirmation_scored=False)
    return pairs, completed, tiles, masks, report


def alarm_projection(alarm):
    return GRID.transform(*alarm[-2:])


def support_at(point, masks, completed, lookup):
    east, north = point
    key = lookup.get((int(np.floor(east / 4000)), int(np.floor(north / 4000))))
    if key is None:
        return False
    x, y = int((east % 4000) / 12.5), int((4000 - north % 4000) / 12.5)
    return 0 <= y < 320 and any((source, key) in completed and masks[source, key][y, x] for source in SOURCE_FILES)


def compare(point_list, references):
    pts = utm_positions(point_list)
    ref = utm_positions(references)
    common = cdist(pts, ref)
    return {r: len(assignments(common, r)) for r in RADII}


def reopen_fixed_rd(chart, archive):
    engine = runpy.run_path(str(LOCATION / "study.py"))
    original_run = runpy.run_path

    snapshot = {}

    def adapt(path, *args, **kwargs):
        if Path(path) != ROOT / "baltic_44a7_cross_group_alarm_union" / "study.py":
            return original_run(path, *args, **kwargs)
        parent = original_run(path, *args, **kwargs)
        original_official = parent["official"]
        def observe(source, geo, views, prior, search, paired, archive):
            if not snapshot:
                snapshot["alarms"] = list(views["matched_gate"]["native_rectangle_midpoint"])
                extractor = prior["refs"]
                def references(*refs_args):
                    value = extractor(*refs_args)
                    snapshot["refs"] = value[0]
                    return value
                with patch.dict(prior, {"refs": references}):
                    return original_official(source, geo, views, prior, search, paired, archive)
            return original_official(source, geo, views, prior, search, paired, archive)
        return dict(parent, official=observe)

    with TemporaryDirectory(prefix="rd_location_recheck_", dir=HERE) as folder:
        scratch = Path(folder)
        with patch.object(runpy, "run_path", adapt):
            engine["run"](chart, archive, scratch)
        for name in engine["FILES"]:
            if (scratch / name).read_bytes() != (LOCATION / name).read_bytes():
                raise ValueError("Fixed localization and sparse-match receipts must reproduce exactly")
    return snapshot


def aggregate(snapshot, points, masks, completed, tiles):
    xy_alarms = [alarm_projection(row) for row in snapshot["alarms"]]
    lookup = {(v["grid_x"], v["grid_y"]): k for k, v in tiles.items()}
    visible_alarms = sum(support_at(p, masks, completed, lookup) for p in xy_alarms)
    refs_keys = {}
    for rows in snapshot["refs"].values():
        for key, _, t, bracket, _ in rows:
            a, b, lo, hi = bracket
            lon, lat = lo + (hi - lo) * (t - a) / (b - a)
            refs_keys[key] = WGS.transform(lon, lat)
    refs = list(refs_keys.values())
    all_points = [xy for _, xy, _ in points]
    vessel_points = [xy for _, xy, boat in points if boat]
    return dict(frozen_rd_alarms=len(xy_alarms), rd_alarm_centers_in_common_focused_support=visible_alarms,
                strict_official_ais_references=len(refs),
                strict_ais_centers_in_common_focused_support=sum(support_at(p, masks, completed, lookup) for p in refs),
                whole_alarm_pool_to_all_pairs=compare(all_points, xy_alarms),
                whole_alarm_pool_to_both_vessel_like_pairs=compare(vessel_points, xy_alarms),
                strict_ais_to_all_pairs=compare(all_points, refs),
                strict_ais_to_both_vessel_like_pairs=compare(vessel_points, refs),
                formal_confirmation_scored=False)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("geometry", type=Path)
    cli.add_argument("local_preview_root", type=Path)
    cli.add_argument("reader_a", type=Path)
    cli.add_argument("reader_b", type=Path)
    cli.add_argument("ocean", type=Path)
    cli.add_argument("ordinary_ais", type=Path)
    args = cli.parse_args()
    geometry = read(args.geometry)
    points, completed, tiles, masks, report = staged_inputs(
        geometry, args.local_preview_root, args.reader_a, args.reader_b)
    report["protocol_sha256"] = digest(HERE / "PROTOCOL_ZH.md")
    report["fixed_native_locations_sha256"] = digest(LOCATION / "locations.json")
    report["registered_tiles_per_source"] = len(TILE_NUMBERS)
    saved = save(HERE / "reader_lock.json", report)
    print("Reader totals saved before any RD or AIS read", report, flush=True)
    engine = reopen_fixed_rd(args.ocean, args.ordinary_ais)
    table = aggregate(engine, points, masks, completed, tiles)
    save(HERE / "results.json", dict(reader_lock_sha256=saved, **table))
    print(table, flush=True)


if __name__ == "__main__":
    main()

