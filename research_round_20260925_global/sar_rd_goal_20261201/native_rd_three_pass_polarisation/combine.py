"""Summarize three verified native-RD overpasses without double counting range origins."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCES = {
    "0C85": "horten_311802_native_dualpol_blind/results.json",
    "194F": "horten_194f_vv_vh_positive_check/results.json",
    "A8BD": "horten_a8bd_092712_dualpol_blind/results.json",
}
MODES = ("vh","vv","both")


def run():
    acquisitions = {}
    for key,path in SOURCES.items():
        data = (ROOT/path).read_bytes()
        r=json.loads(data)
        if key=="0C85":
            origin_data=r["positive_only_associations"]
            origins={"pdu":"pdu","production_sensitivity":"ipf_equivalent"}
            equal_first, equal_second="top_9","top_13"
            hit=lambda cut:cut["matches_by_radius_m"]["200"]
            count=lambda cut:cut["post_nms_alerts"]
            strict="fixed_six_with_8db"
            denominator=r["reference_count"]
        elif key=="194F":
            common=r["known_positive_scope_by_domain"]["common_range"]
            origin_data=common["origins"]
            origins={k:k for k in origin_data}
            equal_first="top_at_vh_fixed_8db"
            equal_second=equal_first
            hit=lambda cut:cut["known_match"]["200"]
            count=lambda cut:cut["candidates"]
            strict="fixed_8db"
            denominator=common["known_reference_in_domain"]
        else:
            common=r["positive_only_results"]["common_range"]
            origin_data=common["origins"]
            origins={k:k for k in origin_data}
            equal_first=equal_second="top_10"
            hit=lambda cut:cut["matches_by_radius_m"]["200"]
            count=lambda cut:cut["post_nms_alerts"]
            strict="fixed_8db"
            denominator=common["known_positive_in_domain"]
        reductions={}
        for primary,identifier in origins.items():
            reductions["production_equivalent" if primary=="production_sensitivity" else "pdu"]={}
            for short in MODES:
                mode=("same_bin_min" if key=="0C85" else "synchronous") if short=="both" else short
                v=origin_data[identifier]["main"][mode]
                label="production_equivalent" if primary=="production_sensitivity" else "pdu"
                reductions[label][short]={which:{"known_matches":hit(v[c]), "candidate_count":count(v[c])}
                    for which,c in (("fixed_8db",strict),("preexisting_equal_lower",equal_first),
                                    ("preexisting_equal_upper",equal_second))}
        acquisitions[key]={"known_positive_denominator":denominator,"main_range_rows":reductions,
                           "source":path,"source_sha256":sha256(data).hexdigest()}
    return {"per_acquisition":acquisitions,
            "known_positives_counts_one_per_acquisition":sum(x["known_positive_denominator"] for x in acquisitions.values()),
            "independent_formal_scoreable_water_km2":0,
            "primary_tolerance_m":200,
            "equal_count_provenance":"Previously reported equal budgets are 9 and 13, or 10 depending on the experiment. They differ across passes.",
            "scope":"Development diagnostic only, no merged generalization or independent recall."}


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    with args.output.open("x",encoding="utf8",newline="\n") as f:
        f.write(json.dumps(run(),sort_keys=True,indent=2,allow_nan=False)+"\n")
