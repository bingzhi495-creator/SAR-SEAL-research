"""Replay fixed quarter-block and staggered flank rules on older registered windows."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import beta


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FILES = ("lock.json", "results.json")
PREVIOUS = ROOT / "west_quarter_splitguard_consensus"
ROSTER = ROOT / "west_early_shared_guard"
ARMS = ("original_six_db", "right_earlier", "simultaneous", "left_earlier",
        "right_earlier_without_wrap", "right_later")
GATE = 6.


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")


def evidence(mass):
    guard = np.concatenate((mass[..., :5], mass[..., 12:]), axis=-1)
    relative = guard / np.maximum(np.median(guard, axis=1, keepdims=True), 1e-300)
    selected = np.median(relative, axis=2).argmax(axis=1)
    left, right = (np.median(side, axis=2) for side in np.split(relative, 2, axis=2))
    row = np.arange(len(selected))
    a, b = left[row, selected], right[row, selected]
    pre = (selected - 1) % 4
    prior_right = np.minimum(a, right[row, pre])
    return np.column_stack((prior_right, np.minimum(a, b),
                            np.minimum(left[row, pre], b),
                            np.where(selected > 0, prior_right, 0.),
                            np.minimum(a, right[row, (selected + 1) % 4])))


def compare_rules(loss, mass):
    risk = (loss > GATE)[:, None]
    return risk & np.column_stack((np.ones(len(loss), bool), evidence(mass) > 1.))


def measure(quarter, flank, wave):
    primary = quarter.measure(wave)[:, 0]
    reference_mass = np.square(np.abs(wave.astype(np.complex128))).reshape(-1, 4, 16, 17).sum(axis=2)
    extra = evidence(reference_mass)
    registered = flank.flank_support(reference_mass)
    np.testing.assert_array_equal(extra[:, [0, 1, 4]], registered[:, [2, 0, 3]])
    joined = np.column_stack((primary, extra))
    joined[~np.isfinite(primary)] = np.nan
    return np.where(np.isfinite(joined), joined, np.finfo(float).max)


def label_counts(y):
    return dict(ship=int(y.sum()), explicit_nonship=int((~y).sum()))


def bounds(events, total, upper):
    if not total:
        return None
    if upper:
        return float(beta.ppf(.95, events + 1, total - events)) if events < total else 1.
    return float(beta.ppf(.05, events, total - events + 1)) if events else 0.


def cohort_report(values, labels, eligible):
    risk = values[:, 0] > GATE
    drops = risk[:, None] & np.column_stack((np.ones(len(labels), bool), values[:, 1:] > 1.))
    statistics = {}
    for index, arm in enumerate(ARMS):
        y = labels[drops[:, index]]
        removed = label_counts(y)
        total = label_counts(labels[eligible])
        statistics[arm] = dict(removed=removed, retained=label_counts(labels[~drops[:, index]]),
                               one_sided_binomial95_within_measured=dict(
                                   ship_loss_upper=bounds(removed["ship"], total["ship"], True),
                                   nonship_removal_lower=bounds(removed["explicit_nonship"], total["explicit_nonship"], False)))
    return dict(registered=label_counts(labels), jointly_measured=label_counts(labels[eligible]),
                missing=label_counts(labels[~eligible]), risk_count=label_counts(labels[risk]),
                arms=statistics)


def at_equal_count(values, labels):
    risk = values[:, 0] > GATE
    quota = int((risk & (values[:, 1] > 1.)).sum())
    result = {}
    for column, arm in enumerate(ARMS):
        available = np.flatnonzero(risk)
        if arm == "right_earlier_without_wrap":
            available = available[values[available, column] > 0.]
        if len(available) < quota:
            result[arm] = None
        else:
            order = available[np.argsort(-values[available, column], kind="stable")]
            result[arm] = label_counts(labels[order[:quota]])
    return dict(quota=quota, removals=result)


def replay(project, data, output):
    def module(path):
        return SimpleNamespace(**runpy.run_path(str(path)))
    quarter = module(ROOT / "west_quarter_guard_exchange" / "study.py")
    flank = module(PREVIOUS / "study.py")
    base = module(quarter.BASE / "study.py")
    side = base.load("west_static_sideband_handedness/study.py")
    ext = base.load("west_native_window_transfer/extract.py")
    api, reader = side.bind_reader(ext, project)
    sys.path.insert(0, str(ROOT / "west_short_vh_guard_iq_prediction"))
    import guard_iq
    roster = module(ROSTER / "guard_admission.py")
    visits = {}

    def view_measure(context, source, day, xy, lon, lat, zone, *, expected_product):
        ids = np.iinfo(np.int64).max
        view = SimpleNamespace(product=expected_product, mapper=lambda x, y: guard_iq.utm(x, y, zone).T,
                               tree=cKDTree(xy), lat=lat, lon=lon, swath=np.zeros(len(xy), int),
                               values=np.full((len(xy), len(ARMS)), np.nan), room=np.full(len(xy), -np.inf),
                               owner=np.full(len(xy), ids, dtype=np.int64), observed=np.zeros(len(xy), bool))
        entries = 0
        with patch.dict(side.retain.__globals__, {"measure": lambda wave: measure(quarter, flank, wave)}):
            for path in sorted(source.glob("*-vh-*-VD_*_rescaled.npy")):
                swath, chart = re.search(r"-IW([123])-VD_(\d+)_rescaled\.npy$", path.name).groups()
                raw = np.load(path, allow_pickle=False, mmap_mode="r")
                if raw.ndim != 2 or raw.shape[1] != 512 or raw.dtype != np.complex64:
                    raise ValueError("Unexpected ordinary source waveform")
                side.retain(reader, ext, project, view, int(chart), swath, raw, api)
                entries += 1
        visits[day] = dict(ordinary_chips_examined=entries, geometry=int(view.observed.sum()))
        view.values[view.values == np.finfo(float).max] = np.nan
        return view.values

    source_lock = read(PREVIOUS / "lock.json")["selected"]
    if source_lock["right_earlier"] != "1.0" or flank.GATE_DB != GATE:
        raise ValueError("Previously published rule has changed")
    days = tuple(roster.DAYS)
    lock = output / FILES[0]
    save(lock, dict(
        days=days, arms=ARMS, quarter_loss_db_strict=GATE, flank_ratio_strict=1.,
        original_rule_selected=source_lock["right_earlier"],
        protocol_sha256=digest(HERE / "PROTOCOL_ZH.md"),
        upstream_lock_sha256=digest(PREVIOUS / "lock.json"),
        fixed_roster_receipts={d: digest(ROOT / roster.ROSTERS / f"admission_{d}.json") for d in days},
        optimization_updates=0, formal_confirmation_scored=False))
    with patch.object(guard_iq, "measure_at", view_measure):
        report, cohort = roster.admit(project, data)
    values, labels, dates = (cohort[k] for k in ("features", "labels", "days"))
    eligible = np.isfinite(values).all(axis=1)
    if not np.array_equal(np.isfinite(values).any(axis=1), eligible):
        raise ValueError("Incomplete observed score vectors")
    if label_counts(labels) != dict(ship=142, explicit_nonship=54):
        raise ValueError("Previously admitted roster has changed")
    summaries = {day: cohort_report(values[dates == day], labels[dates == day], eligible[dates == day]) for day in days}
    equal = {day: at_equal_count(values[dates == day], labels[dates == day]) for day in days}
    save(output / FILES[1], dict(
        lock_sha256=digest(lock), by_day=summaries, coverage=visits,
        combined=cohort_report(values, labels, eligible), equal_daily_removed=equal,
        roster_product={day: report["dates"][day]["acquisition_product"] for day in days},
        scoring_scope="previously registered candidates with known identities",
        optimization_updates=0, formal_confirmation_scored=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if any((HERE / f).exists() != args.verify for f in FILES):
        parser.error("Check that saved receipts match the requested execution mode")
    with TemporaryDirectory(prefix="rd_early_quarter_", dir=args.data) as temp:
        output = Path(temp)
        replay(args.project, args.data, output)
        for name in FILES:
            if args.verify:
                if (HERE / name).read_bytes() != (output / name).read_bytes():
                    raise ValueError(f"Independent reads changed {name}")
            else:
                (output / name).replace(HERE / name)
    if args.verify:
        save(HERE / "verification.json", dict(
            byte_exact={name: digest(HERE / name) for name in FILES}, formal_confirmation_scored=False))


if __name__ == "__main__":
    main()
