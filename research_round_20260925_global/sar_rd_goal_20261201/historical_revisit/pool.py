"""Pool independent acquisition exposures while retaining event-level counts and matched-identity churn."""
from collections import Counter
from evaluate import DAYS, MODES, OUT, read, save, metrics


def main():
    locks = read(OUT/"calibration.json")
    assert all(locks[mode]==locks["baseline"] for mode in MODES)
    out = {}
    for mask in ("ne","gshhg"):
        dates = [read(OUT/(day+".json"))[mask] for day in DAYS[2:]]
        refs = sum((Counter(v["reference_counts"]) for v in dates),Counter())
        area = sum(v["area_km2"] for v in dates)
        hist = sum((Counter(v["footprint_km2"]) for v in dates), Counter())
        result = dict(exposure_km2=area,reference_counts=refs,footprint_km2=hist,models={})
        for mode in MODES:
            result["models"][mode] = {}
            for name,t in locks[mode].items():
                rows = [r["models"][mode]["own"][name] for r in dates]
                ct = sum((Counter(r["score"]["breakdown"]) for r in rows),Counter())
                scores = metrics(ct, refs["ship"],area,t)
                assert all(scores[k]==sum(r["score"][k] for r in rows) for k in ("tp","fp","fn"))
                result["models"][mode][name] = dict(score=scores,
                    original_tp_lost=sum(r["original_tp_lost"] for r in rows),
                    new_tp_gained=sum(r["new_tp_gained"] for r in rows))
        out[mask] = result
    save("pooled",out)


if __name__=="__main__":
    main()
