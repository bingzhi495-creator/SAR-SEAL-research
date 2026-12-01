"""Pool the four fixed-threshold development acquisitions by summing event counts and exposure."""
import argparse
from collections import Counter
import json
from pathlib import Path


def pool(folder, coast):
    days = ("20200511","20200514","20200706","20200719")
    rows = [json.loads((folder/f"{d}_{coast}.json").read_text(encoding="utf8")) for d in days]
    scenes = [r["product"] for r in rows]
    if any(s.split("_")[5][:8]!=d for d,s in zip(days,scenes)) or sum(r["charts"] for r in rows)!=991:
        raise ValueError("Incomplete or unexpected four-flight roster")
    area = sum(r["area_km2"] for r in rows)
    roles = sum((Counter(r["reference_roles"]) for r in rows), Counter())
    result={}
    for model, thresholds in (("early94",("first80","best_budget")),("ssdd",("best_budget",))):
        result[model]={}
        for name in thresholds:
            pts = [r["models"][model]["locked_on_previous_two"][name] for r in rows]
            if len({p["threshold"] for p in pts})!=1:
                raise ValueError("Nonidentical threshold across acquisitions")
            tp,fp,fn = [sum(p[k] for p in pts) for k in ("tp","fp","fn")]
            assert tp+fn==roles["ship"]
            parts=sum((Counter(p["breakdown"]) for p in pts),Counter())
            assert sum(parts[t] for t in ("duplicate","explicit_nonship","unmatched"))==fp
            precision=tp/(tp+fp) if tp+fp else None
            recall=tp/(tp+fn) if tp+fn else None
            density=1000*fp/area if area else None
            result[model][name] = dict(threshold=pts[0]["threshold"],tp=tp,fp=fp,fn=fn,
                      precision=precision,recall=recall,fp_per_1000_km2=density,breakdown=dict(parts),
                      same_acquisition_counts=[{"date":d,"tp":p["tp"],"fp":p["fp"],"fn":p["fn"]} for d,p in zip(days,pts)],
                      pass_joint=bool(precision is not None and recall is not None and density is not None and
                                      precision>=.9 and recall>=.8 and density<=1))
    return dict(dates=days,charts=991,area_km2=area,ship_references=roles["ship"],source_roles=dict(roles),
                fixed_models=result,final_confirmation_test="unscored",operational_false_alert_density=None)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    args=parser.parse_args()
    result={k:pool(args.folder,k) for k in ("ne","gshhg")}
    (args.folder/"all_four.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
