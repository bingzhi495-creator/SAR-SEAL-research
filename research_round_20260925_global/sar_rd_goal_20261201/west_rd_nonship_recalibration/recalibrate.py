"""Recalibrate the verified-nonship score at the July combined-recall target."""
import argparse
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "west_rd_verified_nonship_neighbors"))
import neighbors
from neighbors import confirm


def study(r, cfar, early, late_frames, fixed_cut, support, training, output, *,
          methods=neighbors.METHODS, widths=neighbors.WIDTHS, protocol=HERE / "PROTOCOL_ZH.md"):
    api = r.engine.earlier_score
    n, area = r.engine.EXPECTED_TRAIN_AND_LOCK
    locks = {}
    for method in ("baseline", *methods):
        trials = []
        for width in ((0.,) if method == "baseline" else widths):
            ranking, _ = confirm.ranked(r, early, "stacked", method, width, fixed_cut)
            cuts = api.summarize(ranking, n, area)
            trial = dict(width=width)
            for target in ("cal_recall80", "cal_strict"):
                trial[target] = api.snapshot(ranking, cuts[target], n, area)
            trials.append(trial)
        recall = min((q for q in trials if q["cal_recall80"] is not None),
                     key=lambda q: (q["cal_recall80"]["fp"],
                                    q["cal_recall80"]["breakdown"].get("explicit_nonship", 0), q["width"]))
        strict = min((q for q in trials if q["cal_strict"] is not None),
                     key=lambda q: (-q["cal_strict"]["tp"], q["cal_strict"]["fp"], q["width"]),
                     default=None)
        locks[method] = dict(trials=trials, selected_recall=recall, selected_strict=strict)

    lock = output / "lock.json"
    r.engine.save(lock, dict(
        methods=locks, early_groups=support.copy(), training=training,
        early_reference_ships=n, early_area_km2=area, previous_workpoint=fixed_cut,
        protocol_sha256=sha256(protocol.read_bytes()).hexdigest(),
        late_references_used_to_lock=False, formal_confirmation_scored=False,
    ))
    print("July-only combined calibration locked.", flush=True)

    test = late_frames()
    area, n = r.engine.SCOPES["full"]
    report = {}
    for method, options in locks.items():
        out = {}
        for name, item, key in (("recall", options["selected_recall"], "cal_recall80"),
                                ("strict", options["selected_strict"], "cal_strict")):
            if item is None:
                out[name] = None
                continue
            cut = item[key]["threshold"]
            ranking, _ = confirm.ranked(r, test, "stacked", method, item["width"], cut)
            target = cfar.prefix_metrics(ranking, ceil(.8 * n))[1]
            limit = api.summarize(ranking, n, area)
            out[name] = dict(
                width=item["width"], frozen=api.snapshot(ranking, cut, n, area),
                same132=api.snapshot(ranking, target, n, area),
                area_budget_precision90=api.snapshot(ranking, limit["area_precision90"], n, area),
            )
        report[method] = out
    original = confirm.ranked(r, test, "stacked", "baseline", 0., fixed_cut)[0]
    previous_point = api.snapshot(original, fixed_cut, n, area)
    if (previous_point["tp"], previous_point["fp"]) != (136, 538):
        raise ValueError("Existing unmodified workpoint changed")
    r.engine.save(output / "results.json", dict(
        report=report, total_ships=n, area_km2=area, previous_point=previous_point,
        lock_sha256=sha256(lock.read_bytes()).hexdigest(), coverage=support,
        formal_confirmation_scored=False,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    names = ("lock.json", "results.json")
    if not args.verify and any((HERE / name).exists() for name in names):
        raise FileExistsError("Existing recalibration receipt")
    with TemporaryDirectory(prefix="west_nonship_recalibration_", dir=args.data) as scratch:
        directory = Path(scratch)
        neighbors.run(args.project, args.data, directory, calibrate_followup=study)
        if args.verify:
            digests = {}
            for name in names:
                b = (directory / name).read_bytes()
                if b != (HERE / name).read_bytes():
                    raise ValueError(f"Independent replay differed for {name}")
                digests[name] = sha256(b).hexdigest()
            (HERE / "verification.json").write_text(json.dumps(dict(byte_exact=digests, formal_confirmation_scored=False),
                                                               indent=2) + "\n", encoding="utf8")
        else:
            for name in names:
                (directory / name).replace(HERE / name)


if __name__ == "__main__":
    main()
