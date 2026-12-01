"""Pair alarms by identical peak and ship events by reference at the locked thresholds."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "focused_rd_agreement"))
from agree import evaluate, external_refs, locate, reference


def main(data):
    scores = json.loads((HERE / "sea_results.json").read_bytes())
    locks = json.loads((HERE / "thresholds.json").read_bytes())["locks"]
    summary = {}
    for day in ("20200824", "20200910"):
        original, aff, inv = reference.reference(day, data)
        all_events = [r for r in original if r[-1]]
        summary[day] = {}
        for scope, events in (("full", all_events), ("external", external_refs(day, data, all_events, aff))):
            rec = scores["by_date"][day][scope+"_supported"]["models"]
            with np.load(data / HERE.name / f"{day}_{scope}.npz") as z:
                compare = {}
                keep, hits = {}, {}
                for arm in ("baseline", "paired"):
                    vals = z[arm]
                    keep[arm] = vals >= locks[arm]["cal_recall80"]
                    ix = np.flatnonzero(keep[arm])
                    ix = ix[np.argsort(-vals[ix], kind="stable")]
                    rows = np.column_stack([vals[ix], z["coords"][ix]])
                    assignment = evaluate(locate(rows, aff, inv), events)
                    hits[arm] = assignment["ship_hits"]
                    assert Counter(rec[arm]["locked"]["cal_recall80"]["breakdown"]) == assignment["ledger"]
                base, paired = keep["baseline"], keep["paired"]
                for name, mask in (("complete", z["complete"]), ("fallback", ~z["complete"])):
                    compare[name] = dict(both=int(np.sum(mask & base & paired)),
                        baseline_only=int(np.sum(mask & base & ~paired)), paired_only=int(np.sum(mask & paired & ~base)))
                a, b = hits["baseline"], hits["paired"]
                compare["ship_events"] = dict(both=len(a & b), baseline_only=len(a-b), paired_only=len(b-a))
                summary[day][scope] = compare
    (HERE / "change_results.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    main(p.parse_args().data)
