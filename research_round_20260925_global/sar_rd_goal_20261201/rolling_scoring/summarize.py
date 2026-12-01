"""Validate the threshold transfer and reduce the two families to comparable rows."""
from collections import Counter
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def main():
    report={}
    n_charts={"calibrate":68,"holdout":364}
    for family in ("early","expanded"):
        folder=HERE/family
        training=read(folder/"training.json")
        candidate_counts=[v["candidate_roles"].get("nonship",0) for v in training["by_acquisition"].values()]
        unique_counts=[v["unique_source_object_roles"].get("nonship",0) for v in training["by_acquisition"].values()]
        assert sum(candidate_counts)==training["roles"]["nonship"]
        summary=dict(training_charts=training["charts"],n_training_acquisitions=len(candidate_counts),
            training_candidates=training["candidate_count"],explicit_nonship_training_candidates=sum(candidate_counts),
            largest_acquisition_fraction_of_explicit_nonship_candidates=max(candidate_counts)/sum(candidate_counts),
            distinct_nonship_events_counted_within_acquisitions=sum(unique_counts),
            largest_acquisition_fraction_of_distinct_nonship_events=max(unique_counts)/sum(unique_counts),scored={})
        thresholds=read(folder/"july06_locked_thresholds.json")["models"]
        for phase,date in (("calibrate","20200706"),("holdout","20200719")):
            scores=read(folder/(date+".json"))
            assert scores["roster"]["charts"]==n_charts[phase]
            sections={}
            for coast,v in scores["coasts"].items():
                ships=v["references"]["ship"]
                area=v["area_km2"]
                models={}
                for model,work in v["models"].items():
                    points={}
                    for name,item in work.items():
                        t=thresholds[model][name]
                        if item is None:
                            assert t is None
                            points[name]=None
                            continue
                        pooled=item["pooled"]
                        counts=Counter(pooled["breakdown"])
                        assert pooled["threshold"]==t
                        assert pooled["tp"]==counts["tp"] and pooled["fn"]==ships-counts["tp"]
                        assert pooled["fp"]==sum(counts[k] for k in ("unmatched","duplicate","explicit_nonship"))
                        assert abs(pooled["fp_per_1000_km2"]-1000*pooled["fp"]/area)<1e-9
                        p,r=pooled["precision"],pooled["recall"]
                        points[name]=dict(tp=pooled["tp"],fp=pooled["fp"],fn=pooled["fn"],
                            precision=p,recall=r,fp_per_1000_km2=pooled["fp_per_1000_km2"],
                            pass_joint=bool(p is not None and p>=.9 and r>=.8 and pooled["fp_per_1000_km2"]<=1))
                    models[model]=points
                sections[coast]=dict(area_km2=area,ship_references=ships,models=models)
            summary["scored"][phase]=dict(date=date,charts=scores["roster"]["charts"],
                    same_proposals_per_head=scores["roster"]["candidate_count"],coasts=sections)
        report[family]=summary
    for phase in n_charts:
        for coast in ("ne","gshhg"):
            a,b=(report[k]["scored"][phase]["coasts"][coast] for k in ("early","expanded"))
            assert a["area_km2"]==b["area_km2"] and a["ship_references"]==b["ship_references"]
    (HERE/"comparison.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
