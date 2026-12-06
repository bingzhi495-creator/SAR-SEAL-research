"""Rebuild locked pure-RD alerts and compare earlier-date recurrence."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

import numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
STACK = PUBLIC / "west_existing_gate_stack"
FILES = ("lock.json", "results.json")
EARLY = ("20200719", "20200724")
LATE = ("20200824", "20200910")
SHIFTS = {"center": (0., 0.), "east": (600., 0.), "west": (-600., 0.)}
DAY_PREVIOUS = {"20200724": "20200719", "20200824": "20200724", "20200910": "20200824"}
ARMS = ("frozen", "center", "east", "west", "center_intersection_only")
GRID = 20.
RADIUS = 50.
ROW_STRIDE = 1_000_000
LATE_CELL_COUNTS = dict(zip(LATE, (1_920_971, 6_098_768), strict=True))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def unique_pairs(current, earlier):
    """Both candidate vertices have degree one at the fixed distance."""
    edges = cKDTree(earlier).query_ball_point(current, RADIUS)
    degrees = Counter(j for selected in edges for j in selected)
    return [(i, cols[0]) for i, cols in enumerate(edges)
            if len(cols) == 1 and degrees[cols[0]] == 1]


def convert(points, source, target):
    if source == target:
        return points
    to_target = Transformer.from_crs(32600 + source, 32600 + target, always_xy=True)
    return np.column_stack(to_target.transform(*points.T))


class Water:
    def __init__(self, data, day, zone, origin, ordinary):
        self.zone = zone
        self.origin = origin
        if day in EARLY:
            folder = data / "dense_polar_channels" / day
        else:
            folder = data / "dense_later_replay" / day
        used = []
        for name in read(ordinary(folder / "grid.json"))["files"]:
            with np.load(ordinary(folder / name), allow_pickle=False) as tile:
                off = tile["offset"].astype(np.int64)
                if day in EARLY:
                    sr, sc, height, width = map(int, tile["core"])
                    top, left = off + [sr, sc]
                    assert (top % 512, left % 512) == (0, 0)
                    group = f"{day}/{top//512}/{left//512}".encode()
                    if int.from_bytes(sha256(group).digest()[:4], "big") % 3:
                        continue
                    hh, ww = min(480, height), min(480, width)
                    row, col = np.nonzero(tile["domain"][sr + 32:sr + hh, sc + 32:sc + ww])
                    row, col = row + top + 32, col + left + 32
                else:
                    row, col = np.nonzero(tile["domain"])
                    row, col = row + off[0], col + off[1]
            assert np.all((0 <= row) & (row < ROW_STRIDE)) and np.all(col >= 0)
            used.append(self.encode(col, row))
        self.cells = np.unique(np.concatenate(used))
        if day in LATE_CELL_COUNTS:
            assert len(self.cells) == LATE_CELL_COUNTS[day]

    @staticmethod
    def encode(col, row):
        return col.astype(np.int64) * ROW_STRIDE + row

    def contains(self, points):
        col, row = np.floor((points - self.origin) / [GRID, -GRID]).astype(np.int64).T
        query = self.encode(col, row)
        ix = self.cells.searchsorted(query)
        in_range = (ix < len(self.cells)) & (row >= 0) & (row < ROW_STRIDE) & (col >= 0)
        in_range[in_range] &= self.cells[ix[in_range]] == query[in_range]
        return in_range


def overlap(current, prior):
    displacement = (current.origin - prior.origin) / [GRID, -GRID]
    rounded = np.rint(displacement).astype(np.int64)
    if current.zone == prior.zone and np.allclose(displacement, rounded, atol=1e-8, rtol=0):
        base = Water.encode(*rounded)
        count = len(np.intersect1d(current.cells + base, prior.cells, assume_unique=True))
        return dict(common_water_exact_km2=count * .0004)

    def supported(inward, outward):
        count = 0
        for start in range(0, len(inward.cells), 200_000):
            col, row = np.divmod(inward.cells[start:start + 200_000], ROW_STRIDE)
            xy = inward.origin + (np.column_stack((col, row)) + .5) * [GRID, -GRID]
            count += outward.contains(convert(xy, inward.zone, outward.zone)).sum()
        return round(float(count) * .0004, 4)

    return dict(common_water_current_cell_centers_km2=supported(current, prior),
                common_water_previous_cell_centers_km2=supported(prior, current))


def stage(r, frames, cut, data, project, geo):
    context, baseline, ordinary = {}, {}, {}
    for day, (graph, values, flags) in frames.items():
        strong = values["stacked"]
        ids = np.flatnonzero((strong[:, 0] >= cut) & ~flags["either"])
        rows = strong[ids]
        baseline[day] = graph.mark(rows)
        role = {i: label for _, label, _, i in baseline[day]}
        assert all(graph.order[tuple(call[1:])] == i for i, call in zip(ids, rows, strict=True))
        _, zone, origin = geo(data, project, day, "full")
        xy = origin + GRID * (rows[:, 1:][:, ::-1] + .5) * [1., -1.]
        water = Water(data, day, zone, origin, r.engine.audit.ordinary)
        if not water.contains(xy).all():
            raise ValueError("Frozen alarm falls outside the verified grid support")
        kinds = np.array([role[i] for i in ids])
        context[day] = (graph, rows, ids, xy, water, kinds)
        original = values["original"]
        ordinary[day] = graph.mark(original[original[:, 0] >= r.CUT])
    return context, baseline, ordinary


def tally(values, mask=None):
    return dict(sorted(Counter(values if mask is None else values[mask]).items()))


def compare_earlier(current, earlier):
    _, _, _, positions, water, labels = current
    _, _, _, previous, previous_water, previous_labels = earlier
    projected = convert(previous, previous_water.zone, water.zone)
    previous_at_shared = water.contains(projected) & previous_water.contains(previous)
    history_rows = projected[previous_at_shared]
    conditions = {}
    for name, shift in SHIFTS.items():
        moved = positions + shift
        earlier_xy = convert(moved, water.zone, previous_water.zone)
        conditions[name] = water.contains(moved) & previous_water.contains(earlier_xy)
    common = np.logical_and.reduce(list(conditions.values()))
    assessments = {}
    rejected = {}
    for arm in ARMS[1:]:
        place = "center" if arm == "center_intersection_only" else arm
        shift = SHIFTS[place]
        eligible = conditions["center"] if arm == "center_intersection_only" else common
        indices = np.flatnonzero(eligible)
        matches = unique_pairs(positions[eligible] + shift, history_rows)
        reject = np.zeros(len(positions), bool)
        reject[indices[[i for i, _ in matches]]] = True
        rejected[arm] = reject
        labels_then = previous_labels[previous_at_shared]
        paired_roles = [f"{labels[indices[i]]}_to_{labels_then[j]}" for i, j in matches]
        assessments[arm] = dict(common_support=tally(labels, eligible),
                                paired_roles=tally(paired_roles), rejected_roles=tally(labels, reject))
    return dict(source_earlier_only=True,
                current_area_km2=len(water.cells) * .0004,
                previous_area_km2=len(previous_water.cells) * .0004,
                **overlap(water, previous_water),
                current_eligible_by_position={name: tally(labels, mask) for name, mask in conditions.items()},
                earlier_alarm_roles=tally(previous_labels, previous_at_shared),
                same_eligible_source_for_all_branches=True, branches=assessments), rejected


def project_nonship(graph, water):
    records = [position for label, position in graph.events if label == "nonship"]
    if not records:
        return np.empty((0, 2))
    x, y, z = np.asarray(records).T
    lon = np.rad2deg(np.arctan2(y, x))
    lat = np.rad2deg(np.arctan2(z, np.hypot(x, y)))
    transform = Transformer.from_crs(4326, 32600 + water.zone, always_xy=True)
    return np.column_stack(transform.transform(lon, lat))


def retrospective(a, b):
    """Known late identities are used only to attribute earlier computed pairings."""
    ga, _, sa, xa, wa, la = a
    gb, _, sb, xb, wb, lb = b
    assert wa.zone == wb.zone
    combinations = []
    for g, selected, xy, own, other, roles in ((ga, sa, xa, wa, wb, la), (gb, sb, xb, wb, wa, lb)):
        within = own.contains(xy) & other.contains(xy)
        refs = project_nonship(g, own)
        indices = np.flatnonzero(within & (roles == "explicit_nonship"))
        neighbors = cKDTree(refs).query_ball_point(xy[indices], 200.)
        sole = np.array([pool[0] if len(pool) == 1 and not g.neighbors[ix][0] else -1
                         for pool, ix in zip(neighbors, selected[indices], strict=True)])
        ref_shared = own.contains(refs) & other.contains(refs)
        combinations.append((xy, roles, np.flatnonzero(within), indices, refs, sole, ref_shared))
    _, _, ai, ap, ar, al, ar_support = combinations[0]
    _, _, bi, bp, br, bl, br_support = combinations[1]
    all_pairs = unique_pairs(xa[ai], xb[bi])
    alone = unique_pairs(xa[ap], xb[bp])
    known = {(i, j) for i, j in unique_pairs(ar, br) if ar_support[i] and br_support[j]}
    verified = [(ap[i], bp[j]) for i, j in alone if (al[i], bl[j]) in known]
    masks = [np.isin(np.arange(len(xy)), [v[column] for v in verified])
             for column, xy in enumerate((xa, xb))]
    return dict(common_true_alarm_pairs=len(all_pairs),
                common_alarm_pair_roles=tally([f"{la[ai[i]]}_to_{lb[bi[j]]}" for i, j in all_pairs]),
                both_known_nonship_50m_pairs=len(alone),
                same_day_single_and_cross_date_mutual_nonship_refs=len(verified),
                frames_rejected=[int(mask.sum()) for mask in masks]), masks


def ship_keys(rows):
    return {key for _, label, key, _ in rows if label == "tp"}


def reference_changes(before, after):
    source, result = ship_keys(before), ship_keys(after)
    return dict(lost=len(source - result), gained=len(result - source))


def summarize(rank, baseline, ordinary, routes, cut, n, area, early, upstream):
    api = rank.engine.earlier_score
    point = lambda marks, threshold: api.snapshot(rank.engine.rank_inputs(marks), threshold, n, area)
    points = {arm: point(marks, cut) for arm, marks in routes.items()}
    older = point(ordinary, rank.CUT)
    original = upstream["bases" if early else "views"]["original"]["variants"]["baseline"]["point"]
    actual = upstream["bases" if early else "views"]["stacked"]["variants"]["either"]["point"]
    assert older == original and points["frozen"] == actual
    changes = {arm: {day: reference_changes(baseline[day], rows)
                     for day, rows in days.items()} for arm, days in routes.items()}
    return points, changes


def run(project, data, out):
    stack = runpy.run_path(str(STACK / "study.py"))
    earlier_context = {}
    old_reference_comparisons = {}

    def observer(phase, rank, cfar, frames, cuts, n, area):
        early = phase == "calibration"
        source = STACK / FILES[not early]
        if early:
            geo = runpy.run_path(str(PUBLIC / "west_grd_novelty/source_candidates.py"))["candidates"]
            earlier_context["geometry"] = geo
        else:
            geo = earlier_context["geometry"]
        cut = cuts["stacked"]
        current, baseline, ordinary = stage(rank, frames, cut, data, project, geo)
        assert abs(sum(len(row[4].cells) for row in current.values()) * .0004 - area) < 1e-6
        for day, rows in baseline.items():
            old_reference_comparisons[day] = dict(original=len(ship_keys(ordinary[day])),
                stacked=len(ship_keys(rows)), **reference_changes(ordinary[day], rows))
        prior = {**earlier_context.get("frames", {}), **current}
        routes = {arm: {} for arm in ARMS}
        checks = {}
        for day in sorted(current):
            graph, rows, *_ = current[day]
            routes["frozen"][day] = baseline[day]
            if day in DAY_PREVIOUS:
                old_day = DAY_PREVIOUS[day]
                assert old_day < day
                checks[day], masks = compare_earlier(current[day], prior[old_day])
                checks[day]["earlier_date"] = old_day
                for arm, reject in masks.items():
                    routes[arm][day] = graph.mark(rows[~reject])
            else:
                for arm in ARMS[1:]:
                    routes[arm][day] = baseline[day]
        points, changes = summarize(rank, baseline, ordinary, routes, cut, n, area, early, read(source))
        locked = out / FILES[0]
        info = dict(points=points, ship_identity_change=changes, earlier_date_replay=checks,
                    area_km2=area, reference_ships=n, upstream_sha256=digest(source),
                    protocol_sha256=digest(HERE / "PROTOCOL_ZH.md"), formal_confirmation_scored=False)
        if early:
            loss = any(v["lost"] for v in changes["center"].values())
            info["selected"] = "center" if not loss and points["center"]["fp"] < points["frozen"]["fp"] else "frozen"
            earlier_context["frames"] = current
        else:
            assert locked.is_file()
            assert abs(checks[LATE[1]]['common_water_exact_km2'] - 328.9196) < 1e-6
            info.update(selected=read(locked)["selected"], lock_sha256=digest(locked))
            historical, masks = retrospective(*(current[day] for day in LATE))
            marks = {day: current[day][0].mark(current[day][1][~mask])
                     for day, mask in zip(LATE, masks, strict=True)}
            best = rank.engine.earlier_score.snapshot(rank.engine.rank_inputs(marks), cut, n, area)
            assert best["tp"] == points["frozen"]["tp"]
            assert all(ship_keys(rows) == ship_keys(baseline[day]) for day, rows in marks.items())
            assert best["fp"] == points["frozen"]["fp"] - sum(historical["frames_rejected"])
            info["retrospective_only"] = {**historical, "ideal_delete": best}
        rank.engine.save(out / FILES[not early], info)
        print(phase, info["selected"], {k: (x["tp"], x["fp"]) for k, x in points.items()}, flush=True)

    with TemporaryDirectory(prefix="west_locked_revisit_parent_", dir=data) as scratch:
        stage_path = Path(scratch)
        stack["run"](project, data, stage_path, observer=observer)
        for name in FILES:
            assert (stage_path / name).read_bytes() == (STACK / name).read_bytes(), name
    return old_reference_comparisons


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if any((HERE / name).exists() != args.verify for name in FILES):
        raise ValueError("Check whether original receipts already exist")
    with TemporaryDirectory(prefix="west_locked_revisit_", dir=args.data) as scratch:
        out = Path(scratch)
        reference_comparisons = run(args.project, args.data, out)
        for name in FILES:
            if args.verify:
                assert (HERE / name).read_bytes() == (out / name).read_bytes(), name
            else:
                (out / name).replace(HERE / name)
    if args.verify:
        receipt = dict(byte_exact={name: digest(HERE / name) for name in FILES},
                       original_to_stacked_ship_reference_changes=reference_comparisons,
                       formal_confirmation_scored=False)
        (HERE / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
