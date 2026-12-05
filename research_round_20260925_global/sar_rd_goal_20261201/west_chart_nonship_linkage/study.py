"""Match independently charted fixed surface objects to historical West RD roles."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
for part in ("west_dated_fixed_catalog", "west_common_water_nonship_recurrence"):
    sys.path.insert(0, str(PUBLIC / part))
import catalog_audit as archive
from recurrence import projected_reference

DATES = ("20200824", "20200910")
RADII = (50, 120, 200)
PRIMARY = ("notice26", "notice27", "platform_ukho")
ALTERNATE = ("platform_operator",)
POSTDATE = ("ruin_west", "ruin_east", "lit_south", "lit_north")
PURPOSES = (("main", PRIMARY), ("same_site_coordinate", ALTERNATE), ("postdated_only", POSTDATE))
SOURCES = (
    "https://nha.gov.ng/wp-content/uploads/2024/12/NOTICE_2019.pdf#page=12",
    "https://msi.admiralty.co.uk/nms/annual/Amends_to_SDs_2022.pdf#page=14",
    "https://msi.admiralty.co.uk/nms/annual/Amends_to_SDs_2022.pdf#page=15",
    "https://doczz.net/doc/6174309/escravos-terminal",
)
# Published degrees and decimal minutes, longitude first. All positions are N/E.
CHARTS = {
    "notice26": (4, 54.592, 5, 44.563),
    "notice27": (5, 5.356, 5, 32.88),
    "platform_ukho": (5, .27, 5, 30.58),
    "platform_operator": (5, .3, 5, 30.5),
    "ruin_west": (5, .08, 5, 27.38),
    "ruin_east": (5, .81, 5, 27.34),
    "lit_south": (5, 5.53, 5, 29.14),
    "lit_north": (5, 4.89, 5, 30.55),
}
ROLES = ("tp", "explicit_nonship", "unmatched", "duplicate", "ignored")
POINTS = ("cal_recall80", "cal_strict")
GRID = 20
MIN_SUPPORT = 0.90


def serialize(record):
    return (json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf8")


def sha(payload):
    return sha256(payload).hexdigest()


def role_counts(roles):
    out = Counter(roles)
    if out.keys() - set(ROLES):
        raise ValueError("Unrecognized original alarm role")
    return {r: out[r] for r in ROLES}


def projection():
    forward = Transformer.from_crs(4326, 32631, always_xy=True)
    return {key: np.asarray(forward.transform(ld + lm/60, ad + am/60))
            for key, (ld, lm, ad, am) in CHARTS.items()}


def offsets():
    compass = ("east", "northeast", "north", "northwest", "west", "southwest", "south", "southeast")
    angles = np.arange(len(compass)) * np.pi / 4
    step = GRID * np.rint(600/GRID * np.column_stack((np.cos(angles), np.sin(angles))))
    return dict(zip(compass, step, strict=True))


def grid_offsets(point, origin):
    col, row = np.floor((point-origin) / [GRID, -GRID]).astype(int)
    d = np.arange(-11, 12)
    col, row = np.meshgrid(col+d, row+d)
    xy = origin + GRID*np.column_stack((col.ravel()+.5, -row.ravel()-.5))
    distance = np.linalg.norm(xy-point, axis=1)
    return xy[distance <= max(RADII)], distance[distance <= max(RADII)]


def measure_geometry(point, origin, mask):
    xy, distances = grid_offsets(point, origin)
    sites = {"true": point, **{direction: point+change for direction, change in offsets().items()}}
    xy_by_arm = {name: xy + (loc-point) for name, loc in sites.items()}
    supported = {name: mask(coords) for name, coords in xy_by_arm.items()}
    center = {name: bool(mask(loc[None, :])[0]) for name, loc in sites.items()}
    return sites, distances, xy_by_arm, supported, center


def groups_on_disk(geometry, radius):
    _, distances, xy, supported, center = geometry
    disk = distances <= radius
    n_geometric = int(disk.sum())
    n_true = int(np.count_nonzero(disk & supported["true"]))
    enough = center["true"] and n_true >= MIN_SUPPORT*n_geometric
    pairs = {}
    for arm in offsets():
        common = disk & supported["true"] & supported[arm]
        n_shared = int(common.sum())
        pairs[arm] = (n_shared, enough and center[arm] and n_shared >= MIN_SUPPORT*n_geometric,
                      xy["true"][common], xy[arm][common])
    return n_geometric, n_true, enough, pairs


def nearest_excluding_empty(tree, coords):
    if len(coords) == 0:
        return np.zeros(0), np.zeros(0, dtype=int)
    return tree.query(coords)


def counts_on_grid(tree, high_roles, coords):
    dist, index = nearest_excluding_empty(tree, coords)
    return role_counts(high_roles[index[dist < .001]])


def replay(calls, xy, truth, drop, thresholds, mark_scene):
    xyz = archive.inverse_utm(xy)
    output = {}
    for mode in POINTS:
        selected = (calls[:, 0] >= thresholds[mode]) & ~drop
        rows, merged = mark_scene(truth, [(float(s), p, 0) for s, p in zip(calls[selected,0],
                                                                           xyz[selected], strict=True)])
        if merged or len(rows) != int(selected.sum()):
            raise ValueError("Replay no longer preserves one alert per original NMS candidate")
        out = role_counts([role for _, role in rows])
        output[mode] = dict(roles=out, matched=out["tp"],
                            charged_extras=sum(out[key] for key in ("explicit_nonship", "unmatched", "duplicate")))
    return output


def run(data, project, out_path):
    sys.path.insert(0, str(project))
    from score_ground import mark_scene
    sites = projection()
    early = archive.read(PUBLIC / "paired_dense_teacher" / "thresholds.json")["locks"]["ordinary"]
    thresholds = {m: early[m] for m in POINTS}
    if thresholds != {"cal_recall80": -2.3752784729003906, "cal_strict": -0.6399296522140503}:
        raise ValueError("Original locked scores changed")
    lock = {
        "source_urls": SOURCES, "protocol_sha256": sha((HERE/"PROTOCOL_ZH.md").read_bytes()),
        "source_fields_sha256": sha(serialize(CHARTS)), "original_thresholds": thresholds,
        "historical_dates": DATES, "radius_m": RADII, "minimum_common_support": MIN_SUPPORT,
        "offset_unit_m": 600, "directions": tuple(offsets()),
        "source_groups": dict(PURPOSES), "formal_confirmation_scored": False,
        "late_labels_accessed_during_lock": False,
    }
    payload = serialize(lock)
    (out_path/"lock.json").write_bytes(payload)
    results = {}
    for day in DATES:
        with np.load(archive.ordinary(data/"paired_dense_teacher"/f"{day}_calls.npz"), allow_pickle=False) as stored:
            all_calls = stored["ordinary"]
        expected_n = {"20200824": 7591, "20200910": 23015}[day]
        if len(all_calls) != expected_n:
            raise ValueError("Original candidate universe changed")
        origin = archive.origin(data, day, all_calls)
        xy = archive.points(all_calls, origin)
        mask = archive.mask_query(data, day, origin)
        geometry = {name: measure_geometry(point, origin, mask) for name, point in sites.items()}
        calls, high_xy, roles, _, grid_check = archive.current_calls(data, project, day, early, mark_scene)
        np.testing.assert_array_equal(origin, grid_check)
        np.testing.assert_array_equal(high_xy, xy[all_calls[:, 0] >= thresholds["cal_recall80"]])
        truth = archive.references(project, data, day, origin)["full"]
        refxy, refroles = projected_reference(truth)
        reftree = cKDTree(refxy)
        order = cKDTree(high_xy)
        high_refs = reftree.query_ball_point(high_xy, 200.)
        one_nonship = np.array([site[0] if len(site) == 1 and refroles[site[0]] == "nonship" else -1
                                for site in high_refs])
        for row, identity in enumerate(one_nonship):
            if identity >= 0 and roles[row] != "explicit_nonship":
                raise ValueError("Projected single reference conflicts with original nonship role")
        reports = {}
        drop_true = {radius: np.zeros(len(all_calls), bool) for radius in RADII}
        for name, point in sites.items():
            query = geometry[name]
            center = query[-1]["true"]
            call_dist = np.linalg.norm(xy-point, axis=1)
            alert_dist = np.linalg.norm(high_xy-point, axis=1)
            ref_dist = np.linalg.norm(refxy-point, axis=1)
            by_radius = {}
            for radius in RADII:
                n, measured, admitted, pairs = groups_on_disk(query, radius)
                selected = alert_dist <= radius
                if selected.any() and not mask(high_xy[selected]).all():
                    raise ValueError("A neighboring original alarm has invalid support")
                nearby_unambiguous = selected & (one_nonship >= 0)
                near_ref = one_nonship[nearby_unambiguous]
                by_radius[radius] = dict(
                    geometric_cells=n, measured_cells=measured, eligible_primary_replay=admitted,
                    original_candidate_neighbors=int(np.count_nonzero(call_dist <= radius)),
                    original_roles={mode: role_counts(roles[selected & (calls[:,0] >= cut)])
                                    for mode, cut in thresholds.items()},
                    original_reference_neighbors=dict(Counter(refroles[ref_dist <= radius])),
                    high_explicit_nonship_with_unique_reference=int(nearby_unambiguous.sum()),
                    high_unique_nonship_ref_also_close_to_chart=int(np.count_nonzero(ref_dist[near_ref] <= radius)),
                    controls={key: dict(common_cells=cnt, admitted=use,
                                        real_roles=counts_on_grid(order, roles, left) if use else None,
                                        shifted_roles=counts_on_grid(order, roles, right) if use else None)
                              for key, (cnt, use, left, right) in pairs.items()},
                )
                if admitted and name in PRIMARY:
                    drop_true[radius] |= call_dist <= radius
            reports[name] = dict(measured_center=center, by_radius_m=by_radius)
        base = replay(all_calls, xy, truth, np.zeros(len(all_calls), bool), thresholds, mark_scene)
        variants = {radius: replay(all_calls, xy, truth, drop, thresholds, mark_scene)
                    for radius, drop in drop_true.items()}
        for mode, detail in base.items():
            assert detail["roles"] == role_counts(roles[calls[:, 0] >= thresholds[mode]])
        results[day] = dict(eligible_candidates=len(all_calls), source_points=reports, original=base,
                            removing_union_of_admitted_primary_site_disks=variants)
        print(day, "high", base["cal_recall80"], "roles_at_50m",
              {p: reports[p]["by_radius_m"][50]["original_roles"]["cal_recall80"] for p in sites}, flush=True)
    if sum(results[d]["original"]["cal_recall80"]["matched"] for d in DATES) != 136:
        raise ValueError("Baseline ship count changed")
    if sum(results[d]["original"]["cal_recall80"]["charged_extras"] for d in DATES) != 631:
        raise ValueError("Baseline extras changed")
    return dict(days=results, lock_sha256=sha(payload), formal_confirmation_scored=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    retained = ("lock.json", "results.json")
    if not args.verify and any((HERE / name).exists() for name in retained):
        raise FileExistsError("Preserve the original evaluation")
    with TemporaryDirectory(prefix="chart_neighborhood_", dir=HERE) as tmp:
        scratch = Path(tmp)
        (scratch/"results.json").write_bytes(serialize(run(args.data, args.project, scratch)))
        if args.verify:
            receipt = {}
            for name in retained:
                data = (scratch/name).read_bytes()
                if (HERE/name).read_bytes() != data:
                    raise ValueError(f"Independent replay differs for {name}")
                receipt[name] = sha(data)
            (HERE/"verification.json").write_bytes(serialize(dict(byte_exact=receipt)))
        else:
            for name in retained:
                (scratch/name).replace(HERE/name)


if __name__ == "__main__":
    main()
