"""Diagnosis of corroborated residual alarms at the ordinary strong+history cutoff."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
STACK = PUBLIC / "west_existing_gate_stack"
FIXED = PUBLIC / "west_fixed_history_at_strong_point"
CHART = PUBLIC / "west_chart_nonship_linkage"
REPEAT = PUBLIC / "west_recurring_nonship_removal"
DATES = ("20200719", "20200724", "20200824", "20200910")
ROLES = ("tp", "explicit_nonship", "unmatched", "duplicate", "ignored")


def read(path):
    return json.loads(path.read_bytes())


def count(marked, mask):
    counts = Counter(role for _, role, _, row in marked if mask[row])
    return {k: counts[k] for k in ROLES}


def repeat_positions(data, project):
    recurrence = runpy.run_path(str(REPEAT / "removal.py"))
    frames, _ = recurrence["original_inputs"](data, project)
    rows = recurrence["paired_nonship_rows"](frames)["unique_refs"]
    return {day: {tuple(row[1:]) for row in frames[day].candidates[mask]} for day, mask in rows.items()}


def geographic_masks(graph, api):
    projector = api["projection"]()
    site = np.stack([projector["notice26"], projector["notice27"]])
    archive = api["archive"]
    distance = lambda points: cKDTree(archive.inverse_utm(points)).query(graph.positions)[0]
    return dict(notices_2019=distance(site) <= 50., notice_shift_east_600m=distance(site + (600., 0.)) <= 50.,
                later_ukho=distance(np.stack([projector["platform_ukho"]])) <= 50.)


def summarize(r, frames, cut, n, area, inherited, api, neighbors=None):
    history_api, historic, variants, match_history = inherited
    cohorts = {name: {} for name in ("pure", "history", "notices_2019", "notice_shift_east_600m", "later_ukho")}
    counts = {}
    for day, frame in frames.items():
        graph, score, rejected = frame
        calls, kept = score["stacked"], ~rejected["either"]
        assert all(graph.order[tuple(row[1:])] == i for i, row in enumerate(calls))
        flags, _ = history_api["history_masks"](historic[0], historic[2], variants, graph.positions)
        assert np.array_equal(flags["real"][2], match_history(historic, graph.positions))
        high = calls[:, 0] >= cut
        base, residual = high & kept, high & kept & ~flags["real"][1]
        original, current = graph.mark(calls[base]), graph.mark(calls[residual])
        cohorts["pure"][day], cohorts["history"][day] = original, current
        masks = geographic_masks(graph, api)
        for name, mask in masks.items():
            cohorts[name][day] = graph.mark(calls[residual & ~mask])
        scopes = dict(masks)
        if neighbors is not None:
            recurrence = np.array([tuple(row[1:]) in neighbors[day] for row in calls])
            for ix in np.flatnonzero(recurrence):
                ship, role = graph.neighbors[ix]
                if ship or role != "explicit_nonship":
                    raise ValueError("previous recurrence does not map to a known nonship")
            scopes.update(recurrence=recurrence, union=(masks["notices_2019"] | masks["later_ukho"] | recurrence),
                          chart_and_recurrence=(masks["notices_2019"] | masks["later_ukho"]) & recurrence)
        else:
            scopes.pop("later_ukho")
        counts[day] = dict(pure={k: count(original, v) for k, v in scopes.items()},
                           history_residual={k: count(current, v) for k, v in scopes.items()})
    sets = lambda rows: {item[2] for item in rows if item[1] == "tp"}
    scored = {}
    for name, values in cohorts.items():
        if name == "later_ukho" and neighbors is None:
            continue
        rows = r.engine.rank_inputs(values)
        report = r.engine.earlier_score.snapshot(rows, cut, n, area)
        scored[name] = dict(point=report,
                            lost_from_history={day: len(sets(cohorts["history"][day]) - sets(keep))
                                               for day, keep in values.items()})
    return dict(operating=scored, corroboration=counts)


def run(project, data, folder):
    stack = runpy.run_path(str(STACK / "study.py"))
    history = runpy.run_path(str(FIXED / "study.py"))
    historic_api = runpy.run_path(str(history["CATALOGUE"]))
    historic = historic_api["catalogue"](project.resolve())
    inherited = (history, historic, {"real": historic[1]}, historic_api["veto"])
    # Chart source only imports established ordinary helpers and fixed public chart locations.
    api = None
    selected = None
    lock, results = folder / "lock.json", folder / "results.json"
    protocol = sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest()

    def observe(phase, r, cfar, frames, cuts, n, area):
        nonlocal api, selected
        late = phase == "historical"
        if tuple(frames) != (DATES[2:] if late else DATES[:2]):
            raise ValueError("ordinary date scope changed")
        if api is None:
            api = runpy.run_path(str(CHART / "study.py"))
        repeats = repeat_positions(data, project) if late else None
        receipt = summarize(r, frames, cuts["stacked"], n, area, inherited, api, repeats)
        prior = read(FIXED / ("results.json" if late else "lock.json"))["options"]
        for short, published in (("pure", "baseline"), ("history", "real1")):
            if receipt["operating"][short]["point"] != prior[published]["frozen"]:
                raise ValueError("inherited cutoff and roles changed")
        observed = receipt["operating"]
        if not late:
            gate = observed["notices_2019"]
            valid = max(gate["lost_from_history"].values()) == 0 and gate["point"]["fp"] < observed["history"]["point"]["fp"]
            selected = "notices_2019" if valid else "history"
        elif selected is None or not lock.is_file():
            raise ValueError("July operating selection absent")
        receipt.update(protocol_sha256=protocol, selected=selected, formal_confirmation_scored=False,
                       late_opened_before_lock=False, rows_persisted=False)
        r.engine.save(results if late else lock, receipt)
        print(phase, selected, {k: (x["point"]["tp"], x["point"]["fp"]) for k, x in observed.items()}, flush=True)

    with TemporaryDirectory(prefix="west_residual_subtypes_upstream_", dir=data) as temp:
        upstream = Path(temp)
        stack["run"](project, data, upstream, observer=observe)
        assert all((upstream / name).read_bytes() == (STACK / name).read_bytes() for name in ("lock.json", "results.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    outputs = ("lock.json", "results.json")
    if any((HERE / name).exists() != args.verify for name in outputs):
        raise FileExistsError("Check ordinary result file state")
    with TemporaryDirectory(prefix="west_residual_subtypes_", dir=args.data) as temp:
        folder = Path(temp)
        run(args.project, args.data, folder)
        for name in outputs:
            source, destination = folder / name, HERE / name
            if args.verify:
                assert source.read_bytes() == destination.read_bytes()
            else:
                source.replace(destination)


if __name__ == "__main__":
    main()
