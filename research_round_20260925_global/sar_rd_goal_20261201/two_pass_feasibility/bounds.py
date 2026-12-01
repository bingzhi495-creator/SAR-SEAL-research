"""Exact necessary engineering conditions from incomplete, one-to-one historical references."""
from fractions import Fraction
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def read(path):
    return json.loads((ROOT/path).read_text(encoding="utf8"))


def bounds(alarms, references, hits, area):
    misses=references-hits
    assert 0<=hits<=min(alarms,references) and area>0 and misses>0
    # Precision, area limit, and recall are all imposed on the same true count.
    required=max(math.ceil(Fraction(9*alarms,10)), alarms-math.floor(area/1000), 4*misses, hits)
    possible=[t for t in range(hits,alarms+1) if 10*t>=9*alarms and
              alarms-t<=math.floor(area/1000) and 5*t>=4*(t+misses)]
    assert (min(possible) if possible else None)==(required if required<=alarms else None)
    upper=Fraction(alarms,alarms+misses)
    return dict(alarms=alarms, known_eligible=references, known_hits=hits, known_misses=misses,
                upper_bound_on_recall=float(upper), upper_fraction=str(upper),
                max_false_alarms_allowed_by_area=math.floor(area/1000),
                possible_under_most_favourable_unknowns=bool(possible),
                minimum_distinct_true_reports_if_possible=min(possible) if possible else None,
                additional_unassociated_reports_that_must_be_true=min(possible)-hits if possible else None)


def main():
    early=read("source_sea_background/results.json")
    april_area=read("source_sea_background/blind.json")["exposure_km2"]
    late=read("october_reference_scoring/results.json")
    october_area=late["searched_union_km2"]
    april_n=early["unique_reference"]
    october_n=late["cohort"]["unique_inside_actual"]
    baseline=read("denmark_rd_blind_search/results.json")
    results={}
    for name in ("centered","sea_background","local_intensity"):
        if name=="local_intensity":
            april=baseline["outcomes"]["rd"]["one_per_100"]
            april_hits=april["within_240m"]["reference_matches"]
            october=late["methods"]["rd_capped"]
        else:
            april=early["results"][name+"_rd"]["low_cap"]
            april_hits=april["240"]["matched"]
            october=late["methods"]["cnn_"+name+"_rd_low"]
        october_hits=october["within_240m"]["reference_matches"]
        a,b=april["alarms"],october["alarms"]
        assert (a,b)==(int(april_area/100),int(october_area/100))
        results[name]=dict(april=bounds(a,april_n,april_hits,april_area),
                           october=bounds(b,october_n,october_hits,october_area),
                           two_pass_event_count=bounds(a+b,april_n+october_n,april_hits+october_hits,april_area+october_area))
    body=dict(per_pass_searched_area_km2=[april_area,october_area], per_pass_reference_counts=[april_n,october_n],
              distance_m=240, total_report_policy="floor(each pass searched area in km2 / 100)",
              results=results, true_precision=None, true_recall=None,true_false_alarm_density=None)
    (HERE/"bounds.json").write_text(json.dumps(body,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
