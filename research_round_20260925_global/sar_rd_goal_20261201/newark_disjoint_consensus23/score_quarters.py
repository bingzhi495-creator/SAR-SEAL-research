"""Keep one common archived-reference clock for all four-view comparisons."""
import json
from hashlib import sha256
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
from shapely.geometry import Point

from blind_quarters import HERE,PUB,BASE,DATA,OLD,READ,BLOCKS,MODES
from score_cpi import source_geometry,earlier

def all_fields():
    lock=READ(HERE/"lock.json")
    assert lock["positions_locked_before_reference"]
    with np.load(OLD/"64/combined_plane.npz") as g:raw=(g["xyz"],g["basis"],float(g["spacing"]))
    domain=None;fields={};summary=None
    for label in MODES:
        folder=DATA/label;digest=lock["modes"][label]["positions_sha256"]
        assert digest==sha256((folder/"water_blind.npz").read_bytes()).hexdigest()
        with patch.object(earlier.score.association,"HERE",DATA),patch.object(earlier.score.association,"DATA",DATA),patch.object(earlier.score.association,"LOCKS",{18:(label,label+"/blind_summary.json",digest)}):
            _,foot,fields[label],_,a=earlier.score.association.mesh(18,32618,raw)
        if domain is None:domain=foot;summary=a
        assert foot.equals(domain)
    return lock,domain,fields,summary

def main():
    lock,domain,fields,area=all_fields()
    geo,water,fwd,utm=source_geometry()
    doc=READ(HERE/"timing.json")
    clocks={label:tuple(pd.Timestamp(t) for t in record["first_mid_last_utc"]) for label,record in doc.items()}
    _,whole=earlier.clocks()
    source=BASE/"newark_january_complete/20250123.csv.zst"
    assert earlier.digests(source)[0]==READ(PUB/"newark_january_complete/archive.json")["whole_sha256"]
    full,info=earlier.stream(source,geo,clocks,True)
    sets={};counts={}
    for label,clock in clocks.items():
        groups,_=earlier.ROSTER.qualify(full,clock,whole,geo,lambda x,y:water.covers(Point(fwd(x,y))),
                                        lambda x,y:domain.covers(Point(utm(x,y))),label)
        sets[label]=groups
        counts[label]={rule:{s:sum(row[2][i] for row in rows.values()) for i,s in enumerate(earlier.ROSTER.SCOPES)} for rule,rows in groups.items()}
    matched={};parent=READ(PUB/"newark_longer_cpi23/results.json")
    checks=0
    for method,arms in fields.items():
        matched[method]={rule:earlier.hits(table,arms) for rule,table in sets["central64"].items()}
        if method in ("central64","parent256"):
            n="64" if method=="central64" else "256"
            for rule,row in matched[method].items():
                # The 256 historical comparison had its own clock. The two queried sets agree to these thresholds here.
                assert row==parent["windows"][n]["matched"][rule]
                checks+=len(arms)*3
    direct={}
    for label in BLOCKS:
        direct[label]=earlier.hits(sets[label]["direct_short_aperture"],fields[label])
    # The actual common mask was checked equal to that used for the prior complete GEC/CPHD boundary clip.
    assert lock["same_mask_as_earlier"] and lock["common_searchable_cells"]==parent["common_actual_cells"]
    out=dict(full_official_day_rows=info["complete_rows"],matched_reference_clock=doc["central64"]["first_mid_last_utc"][1],
       actual_references_at_each_clock=counts,matched_at_central_clock=matched,quarter_own_direct_matched=direct,
       prior_threshold_cases_reproduced=checks,full_cell_searched_area_km2=area["independent_sum_wgs84_geodesic_cells_km2"],
       prior_chart_clipped_area_km2_on_identical_mask=parent["common_chart_clipped_geodesic_km2"],unique_passes=1,
       all_vessel_recall=None,precision=None,true_false_alarm_density=None)
    (HERE/"results.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")

if __name__=="__main__":main()
