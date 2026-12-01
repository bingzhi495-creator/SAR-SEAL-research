"""Train the same model with different amounts of paired power supervision, then lock and replay cuts."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import tifffile

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
MODES = ("slc", "paired24", "paired328")
sys.path.insert(0, str(ROOT))
from equal_budget_flights.draw import choose


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def fit(mode):
    from focused_adapt.train_focused import run as train
    source = ROOT / "rolling_origin/private"
    images = source / "train_vh"
    paired = {p.stem for p in images.glob("*.npy")}
    rows = sorted((r for r in read(source / "base_records.json") if r["id"] in paired),
                  key=lambda r: Path(r["path"]).name)
    if len(rows) != 328 or len({r["id"] for r in rows}) != 328:
        raise ValueError("Changes in the registered paired cohort")
    subset = []
    for tag, number, seed in (("ship", 16, 71), ("nonship", 8, 72)):
        subset.extend(choose([r for r in rows if r["group"] == tag], number, seed))
    replace = {"slc": set(), "paired24": {r["id"] for r in subset}, "paired328": paired}[mode]
    local = OUT / "private" / mode
    local.mkdir(parents=True, exist_ok=True)
    training = {"ship": [], "nonship": []}
    composition = {}
    for r in rows:
        f = Path(r["path"])
        domain = "rd" if r["id"] in replace else "slc"
        if domain == "rd":
            # Keeping the original basename preserves sample ordering and flip draw for draw.
            amplitude = np.load(images / (r["id"] + ".npy"), allow_pickle=False)
            if amplitude.shape != (512, 512) or amplitude.dtype != np.float32 or not np.isfinite(amplitude).all() or amplitude.min() < 0:
                raise ValueError("Unexpected projected amplitude")
            target = OUT / "private/amplitude" / f.name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                tifffile.imwrite(target, amplitude)
            if not np.array_equal(tifffile.imread(target), amplitude):
                raise ValueError("Amplitude changed during transport")
            f = target
        training[r["group"]].append((f, r["positive"], r["ignore"]))
        counts = composition.setdefault(r["scene"], {})
        k = domain + "_" + r["group"]
        counts[k] = counts.get(k, 0) + 1
    teacher = ROOT.parent / "sar_rd_cv_training_20261201/runs_local/faster_320_s43_dedup/detector.pt"
    prior = dict(source="SSDD initialization, no local adaptation", mode=mode, training_charts=len(rows),
                 charts_with_rd_input=len(replace), per_training_scene=composition,
                 labels="same focused-coordinate ship boxes and uncertain ignore regions")
    train(SimpleNamespace(teacher=teacher, weights=local/"last.pt", summary=OUT/(mode+"_fit.json")),
          (training["ship"], training["nonship"], prior))


def scan_date(split):
    from focused_reference import main as scan
    date = {"calibration":"20200706", "holdout":"20200719"}[split]
    for mode in MODES:
        local = OUT / "private" / mode
        scan(SimpleNamespace(teacher=local/"last.pt", focused=None,
                             projection=ROOT/"third_development_signal/additional"/date/"private/images",
                             projection_roster=ROOT/"third_development_footprint/additional"/date/"private/selection.json",
                             out=local/(date+".json")))


def measure(split):
    from equal_budget_flights.score import geometry, mark, fixed, curve
    date = {"calibration":"20200706", "holdout":"20200719"}[split]
    lock_file = OUT / "thresholds.json"
    locked = {} if split == "calibration" else read(lock_file)
    result = {}
    for mode in MODES:
        local = OUT / "private" / mode
        prediction = local / (date + ".json")
        result[mode] = {}
        for mask in ("ne", "gshhg"):
            marks, n, area = mark(date, prediction, geometry(date, mask))
            if split == "calibration" and mask == "ne":
                points = curve(marks, n, area)
                loose = next((p for p in points if p["recall"] >= .8), None)
                feasible = [p for p in points if p["precision"] is not None and p["precision"] >= .9 and p["fp_per_1000_km2"] <= 1]
                tight = max(feasible, key=lambda p:(p["recall"], p["threshold"]), default=None)
                locked[mode] = {name: p["threshold"] if p else None for name, p in (("coverage",loose), ("strict",tight))}
            result[mode][mask] = dict(reference_ships=n, area_km2=area,
                                      all_candidate_tp=sum(k == "tp" for _, k in marks),
                                      workpoints={key:fixed(marks,n,area,t) for key,t in locked[mode].items()})
    if split == "calibration":
        save(lock_file, locked)
    save(OUT/(split+".json"), result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=(*MODES, "scan-calibration", "scan-holdout", "calibration", "holdout"))
    stage = cli.parse_args().stage
    if stage in MODES:
        fit(stage)
    elif stage.startswith("scan-"):
        scan_date(stage[5:])
    else:
        measure(stage)
