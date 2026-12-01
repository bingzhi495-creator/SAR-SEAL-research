"""Summarize only aggregate primary-validation results sharing one maritime denominator."""
import argparse
import json
from pathlib import Path


def main(a):
    rows=[]
    for f in a.scores:
        j=json.loads(f.read_text(encoding="utf-8"))
        if (j["split"]!="validation" or j["reference_roles"]["ship"]!=87 or
            abs(j["area_km2"]-2636.1919840062437)>1e-3 or
            j["association_m"]!=200 or j["cross_patch_dedup_m"]!=75):
            raise ValueError("Incompatible aggregate "+str(f))
        def compact(p):
            return None if p is None else {k:p[k] for k in ("threshold","tp","fp","fn","precision","recall","fp_per_1000_km2")}
        rows.append(dict(file=f.as_posix(),model=j["model"],at_recall80=compact(j["first80"]),
                         at_precision90_and_area_budget=compact(j["best_budget"]),
                         all_three=bool(j["benchmark_pass"])))
    best80=min((r for r in rows if r["at_recall80"]),key=lambda r:r["at_recall80"]["fp"],default=None)
    beststrict=max((r for r in rows if r["at_precision90_and_area_budget"]),
                   key=lambda r:r["at_precision90_and_area_budget"]["tp"],default=None)
    out=dict(validation_ships=87,area_km2=2636.1919840062437,minimum_ship_hits=70,
             maximum_false_alerts=2,rows=rows,lowest_false_count_at_recall80=best80,
             most_reference_ships_with_both_budgets=beststrict,
             independent_test_status="unscored",confirmed_operational_false_alert_density=None)
    a.out.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    print("Models",len(rows),"Passed",sum(r["all_three"] for r in rows))
    print("Best coverage under both budgets",beststrict)
    print("Fewest public-benchmark false alerts at 80% recall",best80)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("scores",nargs="+",type=Path)
    main(p.parse_args())
