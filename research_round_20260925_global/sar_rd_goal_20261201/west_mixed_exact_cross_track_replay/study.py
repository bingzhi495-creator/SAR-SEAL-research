"""Rejoin the West Africa development operating point and audit measured VH support."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
RELEASE = PUBLIC / "west_coherence_support_release"
COHERENCE = PUBLIC / "west_residual_coherence"
ROLES = ("tp", "explicit_nonship", "unmatched", "duplicate", "ignored")


def load_json(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    path.write_bytes((json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))


def join_keys(old, new):
    """Return a source row index for each target (row, column), or -1 if absent."""
    if any(x.ndim != 2 or x.shape[1] != 2 or not np.isfinite(x).all() or
           not np.equal(np.round(x), x).all() for x in (old, new)):
        raise ValueError("Ground grid keys must have two finite integer coordinates")
    locations = {tuple(key): idx for idx, key in enumerate(old)}
    if len(locations) != len(old) or len({tuple(key) for key in new}) != len(new):
        raise ValueError("Ground grid keys must be unique per acquisition")
    return np.asarray([locations.get(tuple(key), -1) for key in new], dtype=int)


def role_counts(role, selected):
    count = Counter(role[selected])
    return {key: count[key] for key in ROLES}


def old_key_receipt(diagnose, data, project, day, zone, origin, keys, role, old_scratch):
    groups, old, old_points, old_zone = diagnose["rows_for"](data, project, day)
    if zone != old_zone or not np.array_equal(origin, groups["full"][2]):
        raise ValueError("Historical proposal grid and exact replay grid disagree")
    matches = join_keys(old, keys)
    historical = matches >= 0
    result = dict(historical_unique_grid_keys=len(old),
                  overlap_by_role=role_counts(role, historical),
                  absent_by_role=role_counts(role, ~historical),
                  reused_profiles=0)
    base = old_scratch / f"{day}_base.npz"
    opposite = old_scratch / f"{day}_opposite.npz"
    if base.exists() != opposite.exists():
        raise ValueError("Historical profiles present only for one part of the same measurement")
    values = None
    if base.exists():
        # The allowlisted old scratch must be ordinary and must contain the exact old key table.
        from raster import ordinary_file
        parts = []
        for file, views in ((base, 3), (opposite, 2)):
            with np.load(ordinary_file(file), allow_pickle=False) as bank:
                np.testing.assert_array_equal(bank["keys"], old)
                profiles = bank["profiles"]
                if profiles.shape != (views, len(old), old_points.shape[1]):
                    raise ValueError("Historical profiles have unexpected axes")
                parts.append(profiles[:, matches[historical]])
        values = np.full((5, len(keys), old_points.shape[1]), np.nan, dtype=np.float32)
        values[:, historical] = np.concatenate(parts)
        ready, _ = diagnose["measure"](values)
        result["reused_profiles"] = int(historical.sum())
        result["reused_common_support_by_role"] = role_counts(role, ready)
    return result, values


def replay(project, data, old_scratch):
    """Replay ordinary development data once, collecting coordinates only in process memory."""
    inherited_path = runpy.run_path
    original = inherited_path(str(COHERENCE / "study.py"))
    released = inherited_path(str(RELEASE / "study.py"))
    phases = {}
    inherited = {}
    scenes = {}

    def collect(phase, rank, frames, cut, n, area, receipt):
        path = RELEASE / ("lock.json" if phase == "calibration" else "results.json")
        expected = load_json(path)["points"]["released_true"]
        marks = {}
        by_day = {}
        scenes[phase] = {}
        for day, graph, calls, kept, ids, curve, east_inside, reject in frames:
            _, extension = released["extended_masks"](curve, east_inside)
            excluded = np.zeros(len(calls), dtype=bool)
            excluded[ids] = reject["long_coh"] | extension["released_true"]
            selected = np.flatnonzero(kept & ~excluded)
            current = calls[selected]
            keys = current[:, 1:]
            marks[day] = graph.mark(current)
            by_index = {int(mark[3]): mark[1] for mark in marks[day]}
            role = np.array([by_index[i] for i in selected])
            _, zone, origin = inherited["geometry"](data, project, day, "full")
            centers = origin + 20 * (keys[:, ::-1] + .5) * [1., -1.]
            by_day[day] = dict(counts=original["roles"](marks[day]), northern_utm_zone=zone,
                               unique_alerts=len(keys))
            scenes[phase][day] = dict(graph=graph, calls=current, marks=marks[day], role=role,
                                      zone=zone, origin=origin, centers=centers)
        api = rank.engine.earlier_score
        point = api.snapshot(rank.engine.rank_inputs(marks), cut, n, area)
        if point != expected:
            raise ValueError("Rebuilt point differs from published original-coherence release")
        phases[phase] = dict(baseline=point, by_day=by_day, locked_cut=cut, reference_ships=n,
                             area_km2=area, coherence_public_bytes=receipt["atlas"]["accepted_public_payload_bytes"])
        scenes[phase]["scoring"] = (rank, cut, n, area)
        print(phase, point["tp"], point["fp"], by_day, flush=True)

    def load(path):
        item = inherited_path(path)
        if Path(path) == PUBLIC / "west_grd_novelty/source_candidates.py":
            inherited["geometry"] = item["candidates"]
        if Path(path) != COHERENCE / "study.py":
            return item
        parent_run = item["run"]

        def run(project, data, folder, downstream=None):
            def observe(*args):
                downstream(*args)
                collect(*args)
            parent_run(project, data, folder, downstream=observe)

        # The inherited release wraps the original function and adjusts its globals.
        # Copy those adjustments into the underlying function before invocation.
        from types import FunctionType
        wrapper = FunctionType(run.__code__, parent_run.__globals__, closure=run.__closure__)
        return {**item, "run": wrapper}

    with TemporaryDirectory(prefix="west_mixed_exact_replay_", dir=data) as tmp:
        with patch.object(runpy, "run_path", load):
            released["run"](project, data, Path(tmp))
        for name in ("lock.json", "results.json"):
            if (Path(tmp) / name).read_bytes() != (RELEASE / name).read_bytes():
                raise ValueError("Original release receipt did not reproduce: " + name)
    diagnose = inherited_path(str(PUBLIC / "west_opposite_track_measured/diagnose.py"))
    for phase, frames in scenes.items():
        for day in phases[phase]["by_day"]:
            frame = frames[day]
            frame["points"] = frame["centers"][:, None] + diagnose["sampling_offsets"]()
            frame["old_values"] = None
            phases[phase]["by_day"][day]["old_scope"] = None
            if day in diagnose["LATE"]:
                coverage, values = old_key_receipt(diagnose, data, project, day, frame["zone"],
                    frame["origin"], frame["calls"][:, 1:], frame["role"], old_scratch)
                frame["old_values"] = values
                phases[phase]["by_day"][day]["old_scope"] = coverage
    return phases, scenes, diagnose


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--ordinary-vh-archive", type=Path)
    options = parser.parse_args()
    old_scratch = options.data / "west_opposite_track_measure_tmp"
    phases, scenes, diagnose = replay(options.project, options.data, old_scratch)
    save(HERE / "baseline.json", dict(phases=phases, formal_confirmation_scored=False,
                                      historical_only=True, source="west_coherence_support_release"))
    if options.measure:
        from measure_replay import BoundedRead, acquire, audit, import_sampler
        if options.ordinary_vh_archive is None:
            parser.error("--measure requires --ordinary-vh-archive")
        if not options.ordinary_vh_archive.is_dir():
            parser.error("--ordinary-vh-archive must be an existing ordinary public reference cache")
        reader = BoundedRead(import_sampler(), options.ordinary_vh_archive,
                             phases["historical"]["coherence_public_bytes"])
        profiles, coverage = acquire(scenes["historical"], diagnose, reader)
        result = audit(scenes["historical"], diagnose, profiles)
        save(HERE / "results.json", dict(baseline=phases["historical"]["baseline"],
                                         measured_pair_coverage=coverage, **result))


if __name__ == "__main__":
    main()
