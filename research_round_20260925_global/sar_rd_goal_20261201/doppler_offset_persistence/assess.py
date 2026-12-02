"""Apply the earlier matched-object protocol to the blinded offset-persistence maps."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

from make import HERE,DAYS,read,dump
sys.path.insert(0,str(HERE.parent/"azimuth_spectrum_observability"))
from compare_population import measure,summary,matching,differences


def conditional(records):
    # Date is already fixed by the caller. Give each same-swath pair the same weight.
    out={}
    for tag in ("real","phase"):
        victories=0.
        n=0
        for s in {a["swath"] for a in records if a["status"]=="measured"}:
            z=[a for a in records if a["role"] in ("ship","nonship") and a["status"]=="measured" and a["swath"]==s]
            ship=np.array([a["role"]=="ship" for a in z])
            if not ship.any() or ship.all():continue
            eligible=int(ship.sum())*int((~ship).sum())
            victories+=eligible*roc_auc_score(ship,[a[tag] for a in z])
            n+=eligible
        out[tag]=dict(pairs=n,auc=victories/n if n else None)
    return out


def run(data):
    assert set(read(HERE/"blind.json"))==set(DAYS)
    previous=read(HERE.parent/"azimuth_spectrum_observability/results.json")
    groups=defaultdict(list);result={}
    comparisons=(("ship_nonship_size","ship","nonship",True),("ship_nonship","ship","nonship",False),
            ("ship_water","ship","water",False),("nonship_water","nonship","water",False))
    for day in DAYS:
        records,ledger=measure(day,data,HERE.name)
        regions={}
        for scope in sorted(ledger):
            subset=[r for r in records if r["scope"]==scope]
            populated={tag:summary([r for r in subset if r["role"]==tag])
                       for tag in ("ship","nonship","uncertain","water")}
            old=previous["dates"][day][scope]
            assert all(z["total"]==old["population"][tag]["total"] and z["measured"]==old["population"][tag]["measured"]
                       for tag,z in populated.items())
            stats={}
            for k,left,right,size in comparisons:
                pairs,info=matching(subset,left,right,size)
                assert len(pairs)==old["compared"][k]["pairs"]
                stats[k]=dict(**differences(pairs),**info)
                if day!=DAYS[0]:groups[(scope,k)].extend(pairs)
            regions[scope]=dict(population=populated,water_samples=ledger[scope],comparisons=stats,
                                same_swath_all_object_pairs=conditional(subset))
        result[day]=regions
    pooled=defaultdict(dict)
    for (scope,tag),pairs in groups.items():pooled[scope][tag]=differences(pairs)
    dump(HERE/"results.json",dict(dates=result,pooled_later_same_date_pairs=pooled,
         scene_match_counts_unchanged=True,opened_formal_confirmation=False,
         channels={"real":"temporally aligned nonzero peak","phase":"nonzero offsets independently permuted per look"}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);run(p.parse_args().data)
