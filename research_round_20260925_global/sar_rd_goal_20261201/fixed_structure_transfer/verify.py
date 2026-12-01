"""Replay source-baseline agreement, event-accounting invariants, and common-candidate threshold crossings."""
from collections import Counter

import numpy as np

from evaluate import score_coast
from fit import HERE, LOCAL, ROOT, SOURCE, read, save


def main():
    output = {}
    cuts = read(HERE/"july06_thresholds.json")["models"]
    for date, stage in (("20200706","calibration"),("20200719","target")):
        result = read(HERE/(date+".json"))
        previous = read(ROOT/"rolling_scoring/expanded"/(date+".json"))
        paths = {m:LOCAL/date/(m+".json") for m in ("local","external")}
        base = read(SOURCE/(stage+"_boxes.json"))
        preds = {m:read(p) for m,p in paths.items()}
        for p in preds.values():
            assert set(p)==set(base) and all(p[k]["boxes"]==base[k]["boxes"] for k in p)
        data = {}
        for coast,row in result["coasts"].items():
            orig = row["models"]["original"]
            prior = previous["coasts"][coast]
            assert row["area_km2"]==prior["area_km2"] and row["source_events"]==prior["references"]
            assert orig["best_budget"]==prior["models"]["original"]["best_budget"]["pooled"]
            assert orig["first80"] is prior["models"]["original"]["first80"] is None
            for name, trace in row["local_to_external_ship_identities"].items():
                for arm, side in (("local","lost_ship_events"),("external","new_ship_events")):
                    assert row["models"][arm][name]["tp"]==trace["shared_ship_events"]+trace[side]
                    rec=row["models"][arm][name]
                    b=Counter(rec["breakdown"])
                    assert rec["fp"]==b["unmatched"]+b["explicit_nonship"]+b["duplicate"]
            evidence=ROOT/"third_development_footprint/additional"/date/"private"
            signals=ROOT/"third_development_signal/additional"/date/"private"
            scene,_,_,calls=score_coast(paths,evidence,signals,coast)
            a,b=calls["local"][scene],calls["external"][scene]
            assert len(a)==len(b) and all(r[2]==s[2] and np.array_equal(r[1],s[1]) for r,s in zip(a,b))
            cut=next(cuts["local"][w] for w in ("first80","first50") if cuts["local"][w] is not None)
            x=np.array([r[0] for r in a])>=cut
            y=np.array([r[0] for r in b])>=cut
            data[coast]=dict(common_spatial_candidates=len(a), common_cutoff=cut, before_cross_chart_merging=dict(
                kept_by_both=int((x&y).sum()), removed_by_external=int((x&~y).sum()), added_by_external=int((~x&y).sum())),
                independently_saved_detector_strict_point_and_reference_counts_equal=True)
        output[date]=data
    save(HERE/"recheck.json",output)


if __name__ == "__main__":
    main()
