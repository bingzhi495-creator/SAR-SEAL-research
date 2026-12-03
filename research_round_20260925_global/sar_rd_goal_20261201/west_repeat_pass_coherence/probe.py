"""Measure causal repeat-pass coherence on the ordinary fixed West candidate pool."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image
import requests
from scipy.spatial import cKDTree
import shapely

ROOT = Path(__file__).resolve().parent
PUBLIC = ROOT.parent
sys.path[:0] = [
    str(PUBLIC / "west_grd_tile_recovery"),
    str(PUBLIC / "west_seed_consensus"),
    str(PUBLIC / "west_background_feature_audit"),
]
from early_reference import inverse_utm, utm
from shore_shape import clipped_land, coast_distance
from study_edge import LATE, ORIGINAL_HIGH, SCOPES, audit, read_calls, scene_for, two_dates

URL = "https://sentinel-1-global-coherence-earthbigdata.s3.us-west-2.amazonaws.com/data/tiles"
CAP_PER_TILE = 1 << 20
CAP_TILES = 8
RANGE_M = 1000
MIN_COH = 60
MAX_SCORE_GAP = 0.15
SHORE_BANDS_M = (-1000, 0, 1000, 5000, 10000, 20000, 40000, 80000)
OFFSET_M = RANGE_M * np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1]])
KINDS = ("tp", "explicit_nonship", "unmatched", "duplicate", "ignored")
EXTRA = KINDS[1:4]


def tile_labels(latlon):
    north = np.floor(latlon[:, 0]).astype(int) + 1
    west = np.floor(latlon[:, 1]).astype(int)
    return [
        f"{'N' if y >= 0 else 'S'}{abs(y):02d}{'E' if x >= 0 else 'W'}{abs(x):03d}"
        for y, x in zip(north, west, strict=True)
    ]


def read_tile(tile):
    url = f"{URL}/{tile}/{tile}_spring_vv_COH12.tif"
    with requests.get(url, stream=True, timeout=(8, 16)) as response:
        if response.status_code == 404:
            return None, {"status": 404, "bytes": 0}
        response.raise_for_status()
        nbytes = int(response.headers["Content-Length"])
        if not 0 < nbytes <= CAP_PER_TILE:
            raise ValueError("Published coherence tile exceeds the input cap")
        raw = response.raw.read(nbytes)
    if len(raw) != nbytes:
        raise ValueError("Truncated public coherence tile")
    with Image.open(BytesIO(raw)) as image:
        matrix = np.array(image)
        scale = image.tag_v2.get(33550)
        tie = image.tag_v2.get(33922)
    north, west = int(tile[1:3]), int(tile[4:])
    north = north if tile[0] == "N" else -north
    west = west if tile[3] == "E" else -west
    if matrix.shape != (1200, 1200) or matrix.dtype != "uint8":
        raise ValueError("Unexpected coherence raster dimensions or sample type")
    if not np.allclose(scale[:2], [1 / 1200, 1 / 1200]) or tie[:5] != (0., 0., 0., west, north):
        raise ValueError("Raster origin/grid does not match the documented tile scheme")
    if matrix.max() > 100:
        raise ValueError("Coherence code outside the documented 0-100 range")
    return matrix, {"status": 200, "bytes": nbytes}


def center_xy(active, origin):
    return origin + 20 * np.column_stack((active[:, 2] + 0.5, -active[:, 1] - 0.5))


def sample(data, project, days=LATE, *, reader=read_tile, dtype=np.uint8, cap_tiles=CAP_TILES):
    backgrounds, shots = {}, {}
    needed = set()
    for day in days:
        for scope in SCOPES if day in LATE else ("full",):
            calls, zone, origin = read_calls(data, project, day, scope)
            active = calls[calls[:, 0] >= ORIGINAL_HIGH]
            center = center_xy(active, origin)
            latlon = inverse_utm((center[:, None] + OFFSET_M).reshape(-1, 2), zone)
            tiles = tile_labels(latlon)
            needed.update(tiles)
            backgrounds[day, scope] = (calls, origin, active, latlon, tiles)
    if len(needed) > cap_tiles:
        raise ValueError(f"Need {len(needed)} tiles, above the {cap_tiles} tile budget")
    with ThreadPoolExecutor(max_workers=6) as pool:
        ordered = sorted(needed)
        common = dict(zip(ordered, pool.map(reader, ordered), strict=True))
    for key, (calls, origin, active, latlon, tiles) in backgrounds.items():
        values = np.zeros(len(tiles), dtype=dtype)
        for i, ((lat, lon), tile) in enumerate(zip(latlon, tiles, strict=True)):
            matrix = common[tile][0]
            if matrix is not None:
                row = int((np.floor(lat) + 1 - lat) * 1200)
                column = int((lon - np.floor(lon)) * 1200)
                values[i] = matrix[row, column]
        shots[key] = calls, origin, active, values.reshape(-1, len(OFFSET_M))
    return shots, {tile: item[1] for tile, item in common.items()}


def paired(rows, roles, values, ready, shore_band=None):
    ships = np.flatnonzero(ready & (roles == "tp"))
    negatives = np.flatnonzero(ready & (roles == "explicit_nonship"))
    edges = sorted(
        (abs(float(rows[ship, 0]) - float(rows[negative, 0])), int(ship), int(negative))
        for ship in ships for negative in negatives
        if abs(float(rows[ship, 0]) - float(rows[negative, 0])) <= MAX_SCORE_GAP
        and (shore_band is None or shore_band[ship] == shore_band[negative])
    )
    used, contrasts = set(), []
    # Track each object once. Greedy ties resolve by frozen candidate order.
    for _, ship, negative in edges:
        if ship in used or negative in used:
            continue
        used.update((ship, negative))
        contrasts.append(values[negative].astype(int) - values[ship])
    if not contrasts:
        return {
            "pairs": 0, "nonship_gt_ship_by_arm": [0] * values.shape[1],
            "ties_by_arm": [0] * values.shape[1],
        }
    diff = np.stack(contrasts)
    return {
        "pairs": len(diff),
        "nonship_gt_ship_by_arm": (diff > 0).sum(axis=0).tolist(),
        "ties_by_arm": (diff == 0).sum(axis=0).tolist(),
        "median_nonship_minus_ship_by_arm": np.median(diff, axis=0).tolist(),
    }


def shore_bands(project, shots):
    xyz = {
        key: center_xy(active, origin)
        for key, (_, origin, active, _) in shots.items()
    }
    local = inverse_utm(np.concatenate(list(xyz.values())), 31)[:, ::-1]
    extent = shapely.box(*(local.min(axis=0) - 1.), *(local.max(axis=0) + 1.))
    path = audit.ordinary(project / "engineering_local/gshhg-shp-2.3.7.zip")
    with ZipFile(path) as z:
        polygons, _ = clipped_land(z, extent)
    land = shapely.make_valid(
        shapely.transform(polygons, lambda xy: utm(xy[:, 0], xy[:, 1], 31))
    )
    return {key: np.digitize(coast_distance(land, value), SHORE_BANDS_M) for key, value in xyz.items()}


def unique_nonships(scene, refs, cursor, roles):
    indexes = np.array([i for i, (role, _) in enumerate(refs) if role == "nonship"])
    active = [(i, j) for i, j in cursor.items() if roles[j] == "explicit_nonship"]
    centers = np.stack([point for role, point in refs if role == "nonship"])
    matches = cKDTree(centers).query_ball_point([scene.positions[i] for i, _ in active], 200.)
    eligible = np.ones(len(roles), bool)
    used = set()
    for (_, j), linked in zip(active, matches, strict=True):
        if len(linked) != 1 or indexes[linked[0]] in used:
            eligible[j] = False
        else:
            used.add(indexes[linked[0]])
    return eligible


def coverage(data, project, shots, *, controls=None):
    def by_role(roles, masks):
        count = {kind: {} for kind in KINDS}
        for kind in KINDS:
            has_role = roles == kind
            count[kind] = {name: int((mask & has_role).sum()) for name, mask in masks.items()}
        return count

    output = {}
    bands = shore_bands(project, shots)
    for (day, scope), (calls, origin, active, values) in shots.items():
        refs = audit.references(project, data, day, origin)[scope]
        scene = scene_for(calls, refs, origin)
        at = {tuple(row[1:]): i for i, row in enumerate(active)}
        keep_catalogue = ~two_dates(project, scene.positions)[calls[:, 0] >= ORIGINAL_HIGH]
        result = output.setdefault(scope, {}).setdefault(day, {})
        for method, selected in {
            "raw": np.ones(len(active), dtype=bool), "catalogue": keep_catalogue
        }.items():
            marks = scene.mark(active[selected])
            ids = {int(index): role for _, role, _, index in marks}
            current = calls[:, 0] >= ORIGINAL_HIGH
            cursor = {i: at[tuple(calls[i, 1:])] for i in np.flatnonzero(current)}
            roles = np.full(len(active), "", dtype="<U20")
            for i, role in ids.items():
                roles[cursor[i]] = role
            if not np.array_equal(roles != "", selected):
                raise ValueError("Existing matching returned a different candidate population")
            center = values[:, 0] > 0
            common = (values > 0).all(axis=1)
            masks = {
                "total": selected,
                "center_valid": selected & center,
                "all_arms_common": selected & common,
                "center_coherence_ge_0_60": selected & center & (values[:, 0] >= MIN_COH),
            }
            for j in range(len(OFFSET_M)):
                masks[f"same_support_arm_{j}_ge_0_60"] = selected & common & (values[:, j] >= MIN_COH)
            baseline_ships = {reference for _, role, reference, _ in marks if role == "tp"}
            exact_hard_replay = []
            for j in range(len(OFFSET_M)):
                final = scene.mark(active[selected & ~(common & (values[:, j] >= MIN_COH))])
                replay_ships = {reference for _, role, reference, _ in final if role == "tp"}
                counts = Counter(role for _, role, _, _ in final)
                exact_hard_replay.append({
                    "tp": len(replay_ships), "extra": sum(counts[k] for k in EXTRA),
                    "retained_ships": len(baseline_ships & replay_ships),
                    "known_roles": dict(counts),
                })
            unique = unique_nonships(scene, refs, cursor, roles)
            result[method] = {
                "roles": by_role(roles, masks),
                "comparison": paired(active, roles, values, common & unique),
                "same_shore_band_comparison": paired(
                    active, roles, values, common & unique, bands[day, scope]
                ),
                "explicit_nonship_excluded_by_unique_reference_control": int((~unique).sum()),
                "exact_hard_replay": exact_hard_replay,
            }
            if controls is not None:
                _, _, control_active, control_values = controls[day, scope]
                np.testing.assert_array_equal(active, control_active)
                measured = common & unique & (control_values > 0).all(axis=1)
                merged = np.column_stack((values, control_values))
                result[method]["coherence_and_amplitude_on_common_pairs"] = paired(
                    active, roles, merged, measured
                )
                result[method]["coherence_and_amplitude_on_same_shore_pairs"] = paired(
                    active, roles, merged, measured, bands[day, scope]
                )
    return output


def aggregate(output):
    summary = {}
    for scope, days in output.items():
        area, ship_count = SCOPES[scope]
        summary[scope] = {}
        for method in ("raw", "catalogue"):
            counts = {kind: Counter() for kind in KINDS}
            for results in days.values():
                for kind, values in results[method]["roles"].items():
                    counts[kind].update(values)
            extra = sum((counts[kind] for kind in EXTRA), Counter())
            total_ships = counts["tp"]["total"]
            total_extra = extra["total"]
            summary[scope][method] = {
                "reference_ships": ship_count,
                "area_km2": area,
                "ship_hit_total": total_ships,
                "budget": int(area // 1000),
                "extra_total": total_extra,
                "known_role_counts": dict(counts),
                "unsupported_extra_floor_even_if_no_true_hits_lost": total_extra - extra["center_valid"],
                "below_strong_coherence_or_missing_extra_floor": total_extra - extra["center_coherence_ge_0_60"],
            }
    assert summary["full"]["raw"]["ship_hit_total"] == 136
    assert summary["full"]["raw"]["extra_total"] == 631
    assert summary["full"]["catalogue"]["ship_hit_total"] == 135
    assert summary["full"]["catalogue"]["extra_total"] == 479
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    shots, tiles = sample(args.data, args.project)
    output = coverage(args.data, args.project, shots)
    result = {
        "data_season": "2020-03 through 2020-05",
        "metric": "spring VV COH12",
        "spatial_resolution_arcsec": 3,
        "control_offsets_meter": OFFSET_M.tolist(),
        "strong_coherence_threshold": MIN_COH / 100,
        "pair_max_score_gap": MAX_SCORE_GAP,
        "signed_shore_bands_edges_m": SHORE_BANDS_M,
        "included_development_days": LATE,
        "formal_confirmation_scored": False,
        "tile_count": len(tiles),
        "tile_status_counts": dict(Counter(r["status"] for r in tiles.values())),
        "public_processed_bytes_in_memory": sum(t["bytes"] for t in tiles.values()),
        "days": output,
        "combined": aggregate(output),
    }
    (ROOT / "results.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
