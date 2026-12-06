"""Verify nested real range-compressed window support on the frozen West alarm queue."""
from argparse import ArgumentParser
from pathlib import Path
import runpy
from unittest.mock import patch

import numpy as np


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DAYS = ("20200824", "20200910")
SIZES = ((32, 17), (32, 9), (16, 17), (16, 9), (8, 17), (8, 9))
STRICT = {f"strict_{t}x{x}": (t, x, 0, True) for t, x in ((64, 33), *SIZES)}
PARENT = {f"parent_{t}x{x}": (t, x, 0, False) for t, x in (*SIZES, (8, 1))}
SHIFTS = {"parent_8x9_earlier": (8, 9, -1, False),
          "parent_8x9_later": (8, 9, 1, False)}
WINDOWS = {**STRICT, **PARENT, **SHIFTS}
EXTRAS = ("explicit_nonship", "unmatched", "duplicate")


def measured(raw, geo, parent, row, col, pulse, distance, size):
    pulses, columns, shift, strict = size
    times = pulse[:, None] + shift + np.arange(-pulses // 2, pulses // 2)
    tracks = distance[:, None] + np.arange(-(columns // 2), columns // 2 + 1)
    in_file = (times[:, 0] >= 0) & (times[:, -1] < raw.shape[0])
    in_file &= (tracks[:, 0] >= 0) & (tracks[:, -1] < raw.shape[1])
    rows = np.flatnonzero(in_file)
    if not len(rows):
        return rows
    time, track = times[rows, :, None], tracks[rows, None, :]
    valid = geo.valid(time, track) if strict else parent(geo, time, track)
    if strict:
        # The nominal candidate center and the actual window must use the same chip.
        assert np.all((row[rows] >= 0) & (row[rows] <= 511)
                      & (col[rows] >= 0) & (col[rows] <= 511))
    within = np.flatnonzero(valid.all(axis=(1, 2)))
    vals = raw[time[within], track[within]]
    nonzero = vals != 0
    usable = np.isfinite(vals).all(axis=(1, 2)) & nonzero.any(axis=1).all(axis=1)
    usable &= nonzero.any(axis=2).all(axis=1)
    return rows[within[usable]]


def processor(parent):
    def process(project, native, api, frame, raw, chart, swath):
        inverse, _, sensor = api[6:9]
        metadata = native["source_header"](project, chart, frame["product"], str(swath))
        annotations = project / "engineering_local" / "safe_annotations"
        native["ordinary"](annotations / frame["product"] / f"IW{swath}.xml")
        geo = sensor(metadata, annotations, len(raw))[0]
        corners = np.column_stack(frame["forward"](geo.longitudes, geo.latitudes))
        center = corners.mean(axis=0)
        radius = np.linalg.norm(corners - center, axis=1).max() + 100.0
        indices = np.asarray(frame["tree"].query_ball_point(center, radius), dtype=int)
        if not len(indices):
            return False
        row, col = inverse(geo, frame["lat"][indices], frame["lon"][indices])
        contains = (row >= 0) & (row <= 511) & (col >= 0) & (col <= 511)
        indices, row, col = indices[contains], row[contains], col[contains]
        pulse, distance = np.floor(np.column_stack((geo.pulse(row), col)) + .5).astype(int).T
        useful = False
        for name, size in WINDOWS.items():
            mask = frame["observed"][name]
            missing = np.flatnonzero(~mask[indices])
            if len(missing):
                selected = measured(raw, geo, parent, row[missing], col[missing],
                                    pulse[missing], distance[missing], size)
                mask[indices[missing[selected]]] = True
                useful |= bool(len(selected))
        return useful
    return process


def scopes(frame):
    base = frame["observed"]
    all_short = base["parent_8x9"] | base["parent_8x9_earlier"] | base["parent_8x9_later"]
    single = base["parent_8x1"]
    near = frame["facility"]
    return {**base, "parent_8x9_pm1_union": all_short,
            "parent_8x9_pm1_or_center_track": all_short | single,
            "parent_8x9_pm1_facility": all_short & near,
            "parent_8x9_pm1_outside_facility": all_short & ~near,
            "parent_8x9_pm1_new_vs_strict_32x17": all_short & ~base["strict_32x17"]}


def audit(scene, history, receipt, support_facts, prior, compare):
    rank, cut, references, area = scene["scoring"]
    assert references == 165 and area == 3207.8956
    assert (history["baseline"]["tp"], history["baseline"]["fp"]) == (133, 207)
    recorded, observed = {}, {}
    for day in DAYS:
        frame = scene[day]
        masks = observed[day] = scopes(frame)
        center = frame["observed"]
        roles, facility = frame["role"], frame["facility"]
        for t, x in SIZES:
            key = f"{t}x{x}"
            assert not np.any(center[f"strict_{key}"] & ~center[f"parent_{key}"])
        groups = {"all": np.ones(len(roles), dtype=bool),
                  "facility_inside_50m": facility, "facility_outside_50m": ~facility}
        recorded[day] = {
            group: {name: prior["count"](roles, mask & domain) for name, mask in masks.items()}
            for group, domain in groups.items()}
        recorded[day]["population"] = prior["count"](roles, groups["all"])
        for group in groups:
            for key in ("64x33", "32x17"):
                reference = support_facts["by_day"][day][group]["windows"][key]["stage_pass"]["accepted"]
                assert recorded[day][group]["strict_" + key] == reference, (day, group, key)
        print(day, "parent 8×9 with ±1", recorded[day]["all"]["parent_8x9_pm1_union"], flush=True)

    outcome = {}
    for name in next(iter(observed.values())):
        records = {}
        for oracle, removable in (("known_nonships_only", ("explicit_nonship",)),
                                  ("all_billed_roles", EXTRAS)):
            marks, rows, lost_gained = {}, {}, {}
            for day, mask in observed.items():
                frame = scene[day]
                removed = mask[name] & np.isin(frame["role"], removable)
                rows[day] = prior["count"](frame["role"], removed)
                marks[day] = frame["graph"].mark(frame["calls"][~removed])
                lost_gained[day] = compare(frame["marks"], marks[day])
                assert not any(lost_gained[day].values())
            point = rank.engine.earlier_score.snapshot(rank.engine.rank_inputs(marks), cut, references, area)
            denominator = area / 1000
            assert point["tp"] == 133
            assert point["fp"] == 207 - sum(v[k] for v in rows.values() for k in EXTRAS)
            unavoidable = sum(point["breakdown"].get(k, 0) for k in ("explicit_nonship", "duplicate"))
            records[oracle] = dict(removed_by_original_role=rows, ship_identities=lost_gained,
                                   point=point, known_nonship_plus_duplicate=unavoidable,
                                   known_per_1000_km2=unavoidable / denominator)
        outcome[name] = records
    return dict(baseline=history["baseline"], observed_by_day=recorded, retrospective_oracles=outcome,
                public_waveform_read=receipt, mixed_inputs=True, historical_only=True,
                oracle_uses_evaluation_roles=True, formal_confirmation_scored=False)


def main(project, data, destination):
    relative = runpy.run_path(str(PUBLIC / "west_mixed_relative_doppler/study.py"))
    prior = runpy.run_path(str(PUBLIC / "west_mixed_spectral_frozen/study.py"))
    parent = runpy.run_path(str(PUBLIC / "west_short_vh_parent_support/study.py"))["parent_sample"]
    compare = runpy.run_path(str(PUBLIC / "west_residual_coherence/study.py"))["compare"]
    support = prior["read"](PUBLIC / "west_mixed_spectral_support_causes/results.json")
    project, data = project.resolve(), data.resolve()
    history, scene, native, api = relative["prepare"](project, data)
    for day in DAYS:
        frame = scene[day]
        frame["observed"] = {name: np.zeros(len(frame["calls"]), dtype=bool) for name in WINDOWS}
    with patch.dict(relative["stream"].__globals__, {"process_chip": processor(parent)}):
        receipt = relative["stream"](project, data, scene, native, api)
    prior["save"](destination, audit(scene, history, receipt, support, prior, compare))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for item in ("project", "data", "destination"):
        parser.add_argument(item, type=Path)
    args = parser.parse_args()
    main(args.project, args.data, args.destination)
