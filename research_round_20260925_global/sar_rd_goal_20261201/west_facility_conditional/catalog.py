"""Align anonymous dated catalogue features to ordinary frozen-proposal geometry."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timezone
from functools import lru_cache
from hashlib import blake2b, sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path[:0] = [str(PUBLIC / p) for p in ("west_dated_fixed_catalog", "west_native_window_transfer",
                                        "west_seed_consensus", "range_band_randomized_control")]
from catalog_audit import catalogue, provenance
from early_reference import SCENE_FILES, ZONES, chart_corners, range_column, recover_grid
from extract import july_origin, ordinary
from audit import origin as previous_late_origin


EARLY = ("20200719", "20200724")
DAYS = (*EARLY, "20200824", "20200910")
CONTROL_NAMES = ("east", "west", "north", "south")
SHIFT = 600. * np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
DENSITY_RADIUS_M = 1200.
CELL, BLOCK, GUARD = 20, 512, 32
NEIGHBORS = np.stack(np.meshgrid(np.arange(-2, 3), np.arange(-2, 3), indexing="ij"), axis=-1).reshape(25, 2)


def read(path):
    return json.loads(ordinary(path).read_bytes())


def read_calls(data, day):
    scopes = ("train", "full") if day in EARLY else ("full", "sub")
    cache = ordinary(data / "rd_masked_patch_rank" / f"{day}_patches.npz")
    with np.load(cache, allow_pickle=False) as store:
        calls = {scope: store[f"{scope}_calls"] for scope in scopes}
        for scope, rows in calls.items():
            if not np.isfinite(rows).all() or np.any(np.diff(rows[:, 0]) > 0):
                raise ValueError("Expected complete archived score/row/column order")
            np.testing.assert_array_equal(rows[:, 1:], rows[:, 1:].astype(int))
            if not store[f"{scope}_mask"][:, 2, 2].all():
                raise ValueError("Original proposal centers must be measured")
    for scope, rows in calls.items():
        if scope == "train":
            archive = ordinary(data / "peak_aligned_identity" / f"{day}_blind.npz")
            field = "calls"
        else:
            suffix = "_sub" if scope == "sub" else ""
            archive = ordinary(data / "paired_dense_teacher" / f"{day}{suffix}_calls.npz")
            field = "ordinary"
        with np.load(archive, allow_pickle=False) as prior:
            np.testing.assert_array_equal(rows, prior[field])
    return calls


class Support:
    def __init__(self, data, day, origin):
        self.day = day
        self.origin = origin
        archive = "dense_polar_channels" if day in EARLY else "dense_later_replay"
        self.tiles = data / archive / day
        self.names = set(read(self.tiles / "grid.json")["files"])
        self.external = None
        if day not in EARLY:
            source = ordinary(data / "multidate_dense_control" / f"{day}_domain.npz")
            with np.load(source, allow_pickle=False) as bundle:
                self.external = {name: bundle[name] for name in bundle.files}

    @lru_cache(None)
    def bitmap(self, name):
        with np.load(ordinary(self.tiles / name), allow_pickle=False) as bundle:
            offset, observed = bundle["offset"], bundle["domain"]
        return offset, observed

    def cells(self, xy):
        return np.floor((xy - self.origin)[..., ::-1] / [-CELL, CELL]).astype(int)

    def contains(self, locations, scope=None):
        coords = locations.reshape(-1, 2)
        blocks, inverse = np.unique(coords // BLOCK, axis=0, return_inverse=True)
        inside = np.zeros(len(coords), bool)
        for k, (br, bc) in enumerate(blocks):
            prefix = f"{br * BLOCK}_{bc * BLOCK}"
            name = prefix + ".npz"
            if name not in self.names:
                continue
            if scope in ("full", "train") and self.day in EARLY:
                token = f"{self.day}/{br}/{bc}".encode()
                cal = int.from_bytes(sha256(token).digest()[:4], "big") % 3 == 0
                if cal != (scope == "full"):
                    continue
            rows = np.flatnonzero(inverse == k)
            offset, mask = self.bitmap(name)
            relative = coords[rows] - offset
            admitted = ((relative >= 0) & (relative < mask.shape)).all(axis=1)
            if scope in ("full", "train") and self.day in EARLY:
                local = coords[rows] % BLOCK
                admitted &= ((GUARD <= local) & (local < BLOCK - GUARD)).all(axis=1)
            if scope == "sub":
                if prefix not in self.external:
                    continue
                external = self.external[prefix]
                core = coords[rows] % BLOCK
                bounded = (core < external.shape).all(axis=1)
                positions = core[bounded]
                bounded[bounded] = external[positions[:, 0], positions[:, 1]]
                admitted &= bounded
            lookup = relative[admitted]
            inside[rows[admitted]] = mask[lookup[:, 0], lookup[:, 1]]
        return inside.reshape(locations.shape[:-1])


def station_id(value):
    token = blake2b(str(value).encode(), digest_size=8, person=b"SAR-GFW-sites").digest()
    return int.from_bytes(token, "little") & ((1 << 63) - 1)


class Facilities:
    def __init__(self, coordinates, groups):
        self.coordinates = coordinates
        self.groups = groups
        self.tree = cKDTree(coordinates)

    def nearest(self, xy, admissible):
        size = xy.shape[:-1]
        distances = np.full(size, np.inf)
        offsets = np.zeros((*size, 2), np.float64)
        groups = np.full(size, -1, dtype=np.int64)
        if self.tree.n:
            distance, nearby = self.tree.query(xy[admissible])
            distances[admissible] = distance
            offsets[admissible] = self.coordinates[nearby] - xy[admissible]
            groups[admissible] = self.groups[nearby]
        return distances, offsets, groups

    def count(self, xy):
        return self.tree.query_ball_point(xy, DENSITY_RADIUS_M, return_length=True)


def assemble(data, project, day, dated_catalogue, transformer):
    calls = read_calls(data, day)
    if day in EARLY:
        product = read(project / SCENE_FILES[day])["product"]
        zone = 32600 + ZONES[day]
        inverse = transformer.from_crs(zone, 4326, always_xy=True).transform
        lookup = (None, None, chart_corners, range_column, None, recover_grid)
        grid = july_origin(data, project, day, product, inverse, lookup)
    else:
        zone = 32631
        grid = previous_late_origin(data, day, calls["full"])
    forward = transformer.from_crs(4326, zone, always_xy=True)
    support = Support(data, day, grid)
    box_rows, listed = dated_catalogue
    precise = [(record, lon, lat) for record, lon, lat in listed
               if record["label"] == "oil" and record["label_confidence"] == "high"]
    epoch = datetime.combine(civil_date(day), time.min, tzinfo=timezone.utc).timestamp() * 1000.
    margin = 90 * 86400 * 1000.
    coords = np.asarray([(lon, lat) for _, lon, lat in precise], dtype=float).reshape(-1, 2)
    projected = np.column_stack(forward.transform(*coords.T))
    masked = support.contains(support.cells(projected))
    groups = np.array([station_id(item["structure_id"]) for item, _, _ in precise], dtype=np.int64)
    if len(np.unique(groups)) != len(groups):
        raise ValueError("Nonunique provider site grouping")
    stable = np.asarray([item["structure_start_date"] <= epoch - margin
                         and item["structure_end_date"] >= epoch + margin for item, _, _ in precise], bool)
    point_sets = {
        "": Facilities(projected[masked], groups[masked]),
        "stable_": Facilities(projected[masked & stable], groups[masked & stable]),
    }
    arrays = {}
    scope_counts = {}
    for scope, rows in calls.items():
        cells = rows[:, 1:].astype(int)
        xy = grid + CELL * (cells[:, ::-1] + .5) * [1., -1.]
        np.testing.assert_array_equal(support.cells(xy), cells)
        active = support.contains(cells, scope)
        if not active.all():
            raise ValueError(f"{day} {scope} has {int((~active).sum())} original centers outside its measured scope")
        shifted = xy[:, None, :] + SHIFT
        shifted_cells = support.cells(shifted)
        shifted_ok = support.contains(shifted_cells, scope)
        real_mask = support.contains(cells[:, None, :] + NEIGHBORS)
        shifted_mask = support.contains(shifted_cells[:, :, None, :] + NEIGHBORS)
        mask_equal = shifted_ok & np.all(shifted_mask == real_mask[:, None, :], axis=2)

        prefix = scope + "_"
        arrays[prefix + "calls"] = rows
        arrays[prefix + "control_observed"] = shifted_ok
        arrays[prefix + "control_mask_match"] = mask_equal
        summary = {"rows": len(rows), "all_candidate_centers_observed": True,
                   "control_observed": shifted_ok.sum(0).tolist(),
                   "control_matching_5x5_masks": mask_equal.sum(0).tolist()}
        for name, points in point_sets.items():
            d, offset, assigned = points.nearest(xy, active)
            cd, coff, _ = points.nearest(shifted, shifted_ok)
            equal_density = points.count(shifted) == points.count(xy)[:, None]
            valid = mask_equal & equal_density
            arrays[prefix + name + "distance_m"] = d
            arrays[prefix + name + "offset_en"] = offset
            arrays[prefix + name + "station_group"] = assigned
            arrays[prefix + "control_" + name + "distance_m"] = cd
            arrays[prefix + "control_" + name + "offset_en"] = coff
            arrays[prefix + "control_" + name + "valid"] = valid
            summary[name + "unique_near_200m_station_groups"] = int(np.unique(assigned[d <= 200.]).size)
            summary[name + "offers_within_m"] = {str(r): int((d <= r).sum()) for r in (20, 50, 120, 200)}
            summary[name + "control_same_mask_and_density"] = valid.sum(0).tolist()
            summary[name + "control_both_within_120m_and_comparable"] = (
                valid & (d[:, None] <= 120.) & (cd <= 120.)).sum(0).tolist()
            np.testing.assert_allclose(np.linalg.norm(offset[np.isfinite(d)], axis=1), d[np.isfinite(d)],
                                       atol=1.e-9, rtol=1.e-12)
            assert (offset[~np.isfinite(d)] == 0.).all() and (assigned[~np.isfinite(d)] == -1).all()
            assert (coff[~np.isfinite(cd)] == 0.).all() and np.isinf(cd[~shifted_ok]).all()
        scope_counts[scope] = summary
    return arrays, {
        "EPSG": zone,
        "date_spanning_bbox_rows": box_rows,
        "exact_product_footprint_rows": len(listed),
        "exact_product_footprint_high_oil": len(precise),
        "high_oil_within_actual_observed_water": int(masked.sum()),
        "high_oil_within_observed_water_spanning_90_days_both_ways": int((masked & stable).sum()),
        "scopes": scope_counts,
    }


def civil_date(day):
    return date(int(day[:4]), int(day[4:6]), int(day[6:8]))


def run(data, project):
    sys.path[:0] = [str(ordinary(project / "tools_local")), str(ordinary(project))]
    from pyproj import Transformer

    def fetch(day):
        path = SCENE_FILES[day] if day in EARLY else f"later_acquisitions/{day}/reference.json"
        return catalogue(read(project / path)["product"], civil_date(day))

    meta = provenance()
    folder = ordinary(data) / HERE.name
    folder.mkdir(exist_ok=True)
    ordinary(folder)
    summaries = {}
    nearby = {}
    with ThreadPoolExecutor(len(DAYS)) as pool:
        futures = {day: pool.submit(fetch, day) for day in DAYS}
        for day in DAYS:
            values, summary = assemble(data, project, day, futures[day].result(), Transformer)
            target = folder / f"{day}_catalog.npz"
            pending = target.with_suffix(".part")
            with pending.open("xb") as stream:
                np.savez_compressed(stream, **values)
            with np.load(ordinary(pending), allow_pickle=False) as check:
                for field, array in values.items():
                    np.testing.assert_array_equal(check[field], array)
            if target.exists():
                ordinary(target)
            pending.replace(target)
            summaries[day] = summary
            focus = "train" if day in EARLY else "full"
            nearby[day] = set(values[focus + "_station_group"][values[focus + "_distance_m"] <= 200.])
            print(day, summary["high_oil_within_actual_observed_water"],
                  {k: v["rows"] for k, v in summary["scopes"].items()}, flush=True)

    return {
        "catalogue": meta,
        "catalogue_date_rule": "Start <= acquisition UTC date <= end, retrospective date-specific snapshot",
        "same_20m_observed_water_for_station_donors": True,
        "input_archives_equal_historical_candidate_rows": True,
        "late_object_truth_read_by_feature_stage": False,
        "source_catalogue_available_at_historical_observation_date": "unverified",
        "stable_sensitivity_uses_following_90_days": True,
        "late_scope_station_group_overlap_with_july_training_within_200m": {
            day: len(nearby[day] & (nearby[EARLY[0]] | nearby[EARLY[1]])) for day in DAYS[2:]},
        "control": {"names": CONTROL_NAMES, "shift_m": 600, "density_radius_m": DENSITY_RADIUS_M,
                    "strict": "Observed in same scope with same 5x5 physical support and equal donor count"},
        "days": summaries,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("project", type=Path)
    args = cli.parse_args()
    note = run(args.data.absolute(), args.project.absolute())
    (HERE / "catalog.json").write_text(json.dumps(note, indent=2, allow_nan=False) + "\n", encoding="utf-8")
