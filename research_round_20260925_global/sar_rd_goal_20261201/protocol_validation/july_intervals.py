"""Conditional intervals from the published event counts at the two locked working points."""
import json
from pathlib import Path
from check_metrics import binomial_limits, density_limits

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent


def main():
    counts = json.loads((ROOT/"rolling_proposals/expanded/20200719/scores.json").read_text(encoding="utf8"))
    actual = counts["cases"]["ne"]
    output = {}
    for name, entry in actual["models"]["zero100"].items():
        row = entry["pooled"]
        tp, fp, fn = [row[k] for k in ("tp", "fp", "fn")]
        output[name] = dict(event_counts=dict(tp=tp, fp=fp, fn=fn),
                            precision=binomial_limits(tp, tp+fp), recall=binomial_limits(tp, tp+fn),
                            false_alerts_per_1000_km2=density_limits(fp, actual["area_km2"]))
    (OUT/"july_intervals.json").write_text(json.dumps(output, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
