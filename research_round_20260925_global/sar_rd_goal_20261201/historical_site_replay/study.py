"""Replay a five-acquisition historical catalogue on a frozen public civil benchmark."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from io import StringIO
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("SAR_RD_RESEARCH_ROOT", HERE.parent))
sys.path.insert(0, str(HERE.parent / "focused_identity_full_sea"))
from assessment import EARLY, LATER, POLAR, adapt, get, mark, perf, put, reference_sets, retained, scan, split
from assess import summaries
from evaluate import xyz
from build_source_event_map import collapse

HISTORY = ("20200407", "20200421", "20200511", "20200514", "20200630")
ARMS = ("original", "two_dates", "one_date", "shuffled_two_dates")


def catalogue():
    roster = get(ROOT / "intake_local/full_labels/train/patch_to_acquisition.json")["id_to_sar_product"]
    products = sorted({p for p in roster.values() if p.split("_")[5][:8] in HISTORY})
    assert len(products) == 5 and all(d < min(EARLY) for d in HISTORY)
    file = ROOT / "engineering_local/SLCvalidation.csv"
    query = ["rg", "--no-heading", "--no-filename", "-F"]
    for product in products:
        query.extend(["-e", "," + product + ","])
    with file.open(encoding="utf-8-sig") as f:
        header = f.readline()
    matches = subprocess.run(query + [str(file)], capture_output=True, check=True, encoding="utf-8")
    sources = defaultdict(list)
    for row in csv.DictReader(StringIO(header + matches.stdout)):
        prod = row["SLC_product_identifier"]
        assert prod in products
        sources[prod, row["detect_id"]].append(row)
    coords, labels, days, strata = [], [], [], defaultdict(list)
    from score_ground import xyz as point
    for (prod, _), rows in sorted(sources.items()):
        positions = {(float(r["detect_lat"]), float(r["detect_lon"])) for r in rows}
        assert len(positions) == 1
        lat, lon = positions.pop()
        obj, _ = collapse(rows)
        role = "unknown"
        if obj["confidence"] in ("HIGH", "MEDIUM") and obj["is_vessel"] is not None:
            role = "ship" if obj["is_vessel"] else "nonship"
        day = prod.split("_")[5][:8]
        if role != "unknown":
            strata[day, int(np.floor(lat * 10)), int(np.floor(lon * 10))].append(len(coords))
        coords.append(point(lat, lon))
        days.append(day)
        labels.append(role)
    labels, days = np.array(labels), np.array(days)
    shuffled = labels.copy()
    rng = np.random.default_rng(1729)
    for k in sorted(strata):
        idx = strata[k]
        shuffled[idx] = rng.permutation(labels[idx])
        assert Counter(labels[idx]) == Counter(shuffled[idx])
    return (cKDTree(coords), labels, days, shuffled), dict(events=len(coords), by_day={
        d: dict(Counter(labels[days == d])) for d in HISTORY}, changed_in_shuffle=int((labels != shuffled).sum()))


def veto(history, locations):
    tree, labels, days, shuffled = history
    rejected = {arm: np.zeros(len(locations), dtype=bool) for arm in ARMS}
    for i, neighbors in enumerate(tree.query_ball_point(locations, 200)):
        if not neighbors:
            continue
        unique = len(np.unique(days[neighbors]))
        for roles, first, second in ((labels, "one_date", "two_dates"), (shuffled, None, "shuffled_two_dates")):
            if np.all(roles[neighbors] == "nonship"):
                if first:
                    rejected[first][i] = True
                rejected[second][i] = unique >= 2
    assert np.all(~rejected["two_dates"] | rejected["one_date"])
    return rejected


def calls(data, day, bank, aff, inverse):
    suffix = "_sub" if bank == "external" else ""
    with np.load(data / "dense_identity_heads" / f"{day}{suffix}_calls.npz") as file:
        raw = file["ordinary"]
    assert np.all(np.diff(raw[:, 0]) <= 0)
    return raw, np.asarray([pos for _, pos, _ in xyz(raw, inverse, aff)])


def classify(raw, flags, refs, aff, inv):
    return {name: mark(raw[~flags[name]], refs, aff, inv) for name in ARMS}


def calibrate(data, history, inventory):
    allrows = defaultdict(list)
    n, area = 0, 0.
    for day in EARLY:
        _, entries, aff, inv = adapt.read_truth(day, data)
        covered = retained(entries, data / "dense_polar_channels" / day)
        refs = [(r, p) for r, p, y, x in covered if split(day, y, x) == "cal" and adapt.inside(y, x)]
        n += sum(k == "ship" for k, _ in refs)
        area += get(POLAR / f"scan_{day}.json")["area_km2"]
        raw, coords = calls(data, day, "full", aff, inv)
        for name, rows in classify(raw, veto(history, coords), refs, aff, inv).items():
            allrows[name].extend(rows)
    locks = {k: perf(sorted(v, key=lambda row: -row[0]), n, area)[0] for k, v in allrows.items()}
    assert n == 88 and locks["original"] == get(POLAR / "thresholds.json")["locks"]["aligned"]
    put(HERE / "calibration.json", dict(ships=n, area_km2=area, inventory=inventory, locks=locks))


def score(rows, n, area, lock, original_cut):
    return summaries(sorted(rows, key=lambda row: -row[0]), n, area, dict(**lock, original_recall80=original_cut))


def counts(data, history, inventory):
    path = HERE / "calibration.json"
    cfg = get(path)
    assert cfg["inventory"] == inventory
    locked = cfg["locks"]
    oldcut = locked["original"]["cal_recall80"]
    sums, unions, daily = defaultdict(lambda: [0, 0.]), defaultdict(lambda: defaultdict(list)), {}
    prior = get(HERE.parent / "paired_semantic_space/sea_results.json")
    for day in LATER:
        scopes, aff, inv = reference_sets(day, data)
        banks = {}
        daily[day] = {}
        for scope, (refs, area) in scopes.items():
            bank = "external" if scope.startswith("external") else "full"
            if bank not in banks:
                raw, coords = calls(data, day, bank, aff, inv)
                banks[bank] = raw, veto(history, coords)
            raw, flags = banks[bank]
            n = sum(k == "ship" for k, _ in refs)
            runs = classify(raw, flags, refs, aff, inv)
            tables = {k: score(v, n, area, locked[k], oldcut) for k, v in runs.items()}
            base = prior["by_date"][day][scope]["models"]["baseline"]
            assert tables["original"]["ranking"] == base["ranking"]
            assert all(tables["original"]["locked"][k] == v for k, v in base["locked"].items())
            daily[day][scope] = dict(ships=n, area_km2=area, models=tables)
            sums[scope][0] += n
            sums[scope][1] += area
            for k, rows in runs.items():
                unions[scope][k].extend(rows)
    pooled = {}
    for scope, (n, area) in sums.items():
        models = {k: score(v, n, area, locked[k], oldcut) for k, v in unions[scope].items()}
        assert models["original"]["ranking"] == prior["pooled"][scope]["models"]["baseline"]["ranking"]
        pooled[scope] = dict(ships=n, area_km2=area, models=models)
    put(HERE / "replay.json", dict(calibration_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        formal_confirmation_scored=False, by_date=daily, pooled=pooled))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "evaluate"))
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    scan.geolibs()
    hist, inventory = catalogue()
    (calibrate if args.stage == "calibrate" else counts)(args.data, hist, inventory)
