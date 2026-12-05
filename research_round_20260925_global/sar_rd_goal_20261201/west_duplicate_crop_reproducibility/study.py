"""Check repeated readout of the same RD candidate from two source crops."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import os
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
ARMS = ("first", "repeat", "wrong_repeat")
DIRECTIONS = ("first", "second", "same_minimum", "wrong_minimum")


def keep_two(margin, values, ids, room, reads):
    """Stable top-two ranking. Ties retain input file order."""
    first = room > margin[ids, 0]
    above, other = ids[first], ids[~first]
    margin[above, 1] = margin[above, 0]
    values[above, 1] = values[above, 0]
    margin[above, 0] = room[first]
    values[above, 0] = reads[first]
    second = room[~first] > margin[other, 1]
    margin[other[second], 1] = room[~first][second]
    values[other[second], 1] = reads[~first][second]


def design(scores, values, cutoff):
    first, second = values[:, 0, 2], values[:, 1, 2]
    return np.column_stack((scores - cutoff, values[:, 0, 0], first,
                            np.minimum(first, second), np.minimum(first, values[:, 1, 3])))


def measure(r, half, guard, project, data, day, calls):
    positions = calls[:, 1:].astype(int)
    unique, inverse = np.unique(positions, axis=0, return_inverse=True)
    np.testing.assert_array_equal(unique[inverse], calls[:, 1:])
    xy, lon, lat, zone = guard["ground_positions"](r, project, data, day, unique)
    margin = np.full((len(unique), 2), -np.inf)
    values = np.full((len(unique), 2, 4), np.nan, dtype=np.float32)
    path = guard["BASE"].source_dir(project, day)
    for raw, geo, ids, row, center, x in guard["chip_centers"](r, path, day, xy, lon, lat, zone):
        supported = geo.valid(center, x)
        ids, row, center, x = ids[supported], row[supported], center[supported], x[supported]
        t, z, _, _, present = guard["window_parts"](geo, center, x, 64, 17)
        room = np.minimum.reduce((row, 511-row, center-32, len(raw)-center-32, x-8, 503-x))
        measured = np.flatnonzero(present & (room > margin[ids, 1]))
        for start in range(0, len(measured), 48):
            selected = measured[start:start+48]
            samples = raw[t[selected, :, None], z[selected, None, :]]
            db, valid = half.reader.rd_window(samples)
            use = selected[valid]
            if len(use):
                whole = half.previous.local_scores(db[valid])[:, -1]
                cross = half.half_scores(samples[valid])
                actual = np.column_stack((whole, cross[:, (0, 4, 5)])).astype(np.float32)
                keep_two(margin, values, ids[use], room[use], actual)
    # All training and original-threshold points must reproduce the canonical reader.
    check = (np.arange(len(unique)) if len(unique) < 500
             else np.unique(inverse[calls[:, 0] >= r.CUT]))
    original = half.scope_readout(r, project, data, day, unique[check])
    np.testing.assert_array_equal(values[check, 0], original[:, (1, 2, 6, 7)])
    return values[inverse], margin[inverse], len(check)


def designs(x, center, scale):
    shared = np.column_stack((np.tanh(x[:, 0]/2.), np.tanh((x[:, 1]-center[0])/scale[0])))
    tail = np.tanh((x[:, 2:]-center[1:])/scale[1:])
    return {name: np.column_stack((shared, z)).astype(np.float32)
            for name, z in zip(ARMS, tail.T, strict=True)}


def show(data):
    return dict(first=int(np.isfinite(data[:, 0]).all(axis=1).sum()),
                repeat=int(np.isfinite(data[:, 1]).all(axis=1).sum()))


def facts(graph, calls, values, margin, cutoff):
    valid = np.isfinite(values[:, 1]).all(axis=1)
    x = design(calls[:, 0], values, cutoff)
    count, health = {}, {}
    for scope, use in (("all", np.ones(len(calls), bool)), ("high", calls[:, 0] >= cutoff)):
        eligible = use & valid
        count[scope] = dict(candidates=int(use.sum()), **show(values[use]))
        if eligible.any():
            largest = np.abs(values[eligible, 0, 2]-values[eligible, 1, 2])
            health[scope] = dict(crop_db_abs_gap_quantiles=np.quantile(largest, [.25, .5, .9]).tolist(),
                                 crop_db_near_equal=int((largest <= .1).sum()),
                                 margin_gap_median_native=float(np.median(margin[eligible, 0]-margin[eligible, 1])))
    marks = graph.mark(calls[calls[:, 0] >= cutoff])
    by_role = Counter((m[1], bool(valid[m[3]])) for m in marks)
    known = np.array([(m[1] == "tp", *row[2:], v[1, 2])
                      for m in marks if m[1] in ("tp", "explicit_nonship") and valid[m[3]]
                      for row, v in [(x[m[3]], values[m[3]])]], dtype=float).reshape(-1, 5)
    return dict(count=count, consistency=health,
                high_roles={role: {"eligible": by_role[role, True], "all": by_role[role, True]+by_role[role, False]}
                            for role, _ in sorted(by_role)}), known


def known_summary(values):
    y = values[:, 0]
    auc = {name: float(roc_auc_score(y, values[:, j])) for name, j in
           zip(DIRECTIONS, (1, 4, 2, 3), strict=True)} if len(np.unique(y)) == 2 else {}
    return dict(ship=int(y.sum()), explicit_nonship=int((y == 0).sum()), descriptive_auc=auc)


def run(project, data, output):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / name) for name in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    core = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_original_halfwindow_rerank/study.py")))
    half = core.load_script("west_july_half_window_confirmation/study.py", "dual_crop_half")
    learner = core.load_script("west_rd_signed_union/study.py", "dual_crop_head")
    learner.configure_cpu()
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter/rd_filter.py")))
    cfar = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_joshi_rd_cfar_baseline/cfar.py")))
    guard = runpy.run_path(str(PUBLIC / "west_short_vh_guard_iq_prediction/guard_iq.py"))
    prior = json.loads((PUBLIC / "west_original_halfwindow_rerank/lock.json").read_bytes())
    anchors = prior["anchors"]
    cutoff = anchors["high"]
    train, labels, records = [], [], {}
    for day in r.wind["EARLY"]:
        bank = r.engine.open_bank(data, project, day, "train")
        cal = r.engine.original(data, day, "full")
        assert not (set(map(tuple, bank.calls[:, 1:])) & set(map(tuple, cal[:, 1:])))
        ids, roles, _ = r.engine.labelled(data, project, day, bank.calls)
        known = roles > 0
        inputs, target = bank.calls[ids[known]], roles[known] == 2
        values, _, checks = measure(r, half, guard, project, data, day, inputs)
        ready = np.isfinite(values[:, 1]).all(axis=1)
        train.append(design(inputs[:, 0], values, cutoff)[ready])
        labels.append(target[ready])
        records[day] = dict(known=len(inputs), checks=checks, **show(values),
                            ship=int(target[ready].sum()), explicit_nonship=int((~target[ready]).sum()))
    y = np.concatenate(labels)
    fit = None
    print("July training duplicate support", records, flush=True)
    if y.sum() >= 20 and (~y).sum() >= 20 and all(len(values) > 0 for values in labels):
        inputs = np.vstack(train)
        q1, center, q3 = np.quantile(inputs[:, 1:], [.25, .5, .75], axis=0)
        spread = (q3-q1).clip(min=.125)
        fitted, fit = learner.fit(designs(inputs, center, spread), inputs[:, 0], y)
        fit.update(center=center.tolist(), spread=spread.tolist(), seeds=[11, 29, 47])

    def collect(days):
        frames, receipts, people = {}, {}, {}
        for day in days:
            calls = r.engine.original(data, day, "full")
            values, margin, checks = measure(r, half, guard, project, data, day, calls)
            ready = np.isfinite(values[:, 1]).all(axis=1)
            x = design(calls[:, 0], values, cutoff)
            delta = {name: np.zeros(len(calls)) for name in ARMS}
            if fit is not None:
                for name, all_x in designs(x[ready], center, spread).items():
                    delta[name][ready] = learner.predicted(fitted[name], all_x, np.ones(len(all_x), bool))[0]
            graph, _, _ = cfar.attach(r, data, project, day, "full", (calls, calls, None), day in r.wind["EARLY"])
            frames[day] = graph, calls, delta
            receipts[day], people[day] = facts(graph, calls, values, margin, cutoff)
            receipts[day]["canonical_matches"] = checks
            receipts[day]["known_high"] = known_summary(people[day])
            print(day, receipts[day]["count"], flush=True)
        return frames, receipts, known_summary(np.vstack(list(people.values())))

    scorer = r.engine.earlier_score
    early, e_facts, e_known = collect(r.wind["EARLY"])
    n, area = r.engine.EXPECTED_TRAIN_AND_LOCK
    with patch.dict(core.select.__globals__, {"ARMS": ARMS if fit is not None else ()}):
        fixed, options = core.select(scorer, r, early, n, area, anchors)
    lock = output / "lock.json"
    r.engine.save(lock, dict(train=records, fit=fit, early=e_facts, early_known=e_known, anchors=anchors,
                            frozen=options, raw_baseline=fixed, protocol_sha256=digest(HERE/"PROTOCOL_ZH.md"),
                            late_read_before_lock=False, formal_confirmation_scored=False))
    late, l_facts, l_known = collect(r.wind["LATE"])
    area, n = r.engine.SCOPES["full"]
    results = core.late_report(r, scorer, cfar, late, n, area, anchors, options)
    r.engine.save(output / "results.json", dict(days=l_facts, jointly_observed_known=l_known, replay=results,
                  weights_written=False, late_area_km2=area, late_reference_ships=n,
                  lock_sha256=digest(lock), formal_confirmation_scored=False))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    names = ("lock.json", "results.json")
    if not all((HERE / name).exists() == args.verify for name in names):
        raise ValueError("Use --verify with an intact earlier run")
    with TemporaryDirectory(prefix="west_repeat_crop_", dir=args.data) as tmp:
        destination = Path(tmp)
        run(args.project, args.data, destination)
        if args.verify:
            for name in names:
                assert (HERE/name).read_bytes() == (destination/name).read_bytes(), name
            proof = dict(byte_exact_sha256={name: digest(HERE/name) for name in names},
                         formal_confirmation_scored=False)
            (HERE/"verification.json").write_text(json.dumps(proof, indent=2)+"\n", encoding="utf8")
        else:
            for name in names:
                (destination/name).replace(HERE/name)


if __name__ == "__main__":
    main()
