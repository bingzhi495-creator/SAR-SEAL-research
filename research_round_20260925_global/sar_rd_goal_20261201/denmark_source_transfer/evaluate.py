"""Join source-only blind positions to the same historical civilian reference, in aggregate."""
from collections import Counter
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from shapely import covers, points
from shapely.geometry import Point,shape
from shapely.ops import unary_union
from shapely.prepared import prep

from model import COMBOS, SETTINGS, HERE, ROOT, LOCAL
from search import NEW, peak_rss_mib, sha, write_json
from associate import associate, read_frozen


def run():
    start=time.perf_counter()
    inherited=ROOT/"denmark_rd_blind_search"
    blind=json.loads((HERE/"blind.json").read_text())
    assert not blind["uses_danish_references"] and blind["cohort"]==NEW
    assert blind["local_positions_sha256"]==sha(LOCAL/"blind.npy")
    assert blind["original_domain_manifest"]==sha(inherited/"blind_search.json")
    prior,domains,_=read_frozen()
    a=np.load(LOCAL/"blind.npy",allow_pickle=False)
    sys.path.extend([str(ROOT/"tools_local"),str(ROOT/"public_segment_geometry"),str(ROOT/"range_grid_validation")])
    from pyproj import Transformer
    from ais_extent import collect,seconds
    from ais_range import position

    features=json.loads((ROOT/"public_segment_geometry/private/matched_bursts.geojson").read_text())["features"]
    polygons={g:shape(features[g]["geometry"]) for g in NEW}
    records,crc=collect(ROOT/"new_public_intake/private/aisdk-2024-04-03.zip",
                        prep(unary_union(list(polygons.values())).envelope.buffer(.05)))
    project=Transformer.from_crs(4326,32633,always_xy=True)
    refs={}
    for g in NEW:
        mid=sum(seconds(features[g]["properties"][k]) for k in ("raw_start","raw_end"))/2
        area=prep(domains[g]); nominal=prep(polygons[g])
        for key,series in records.items():
            ll=position(series,mid)
            if ll is None or not nominal.covers(Point(*ll)):
                continue
            xy=np.array(project.transform(*ll))
            if area.covers(Point(*xy)):
                refs.setdefault(key,{})[g]=xy
    old=json.loads((inherited/"results.json").read_text())
    assert len(refs)==old["unique_evaluable_references"] and crc==old["historical_daily_archive_member_crc32"]
    assert sum(map(len,refs.values()))==old["evaluable_burst_pairs"]
    results={}
    for ci,combo in enumerate(COMBOS):
        results[combo]={}
        for si,setting in enumerate(SETTINGS):
            alerts=a[(a[:,0]==ci)&(a[:,1]==si),2:]
            assert len(alerts)==prior["low_medium_alarm_caps"][si]
            for g in NEW:
                p=alerts[alerts[:,0]==g,1:]
                assert covers(domains[g],points(p)).all()
            assert not cKDTree(alerts[:,1:]).query_pairs(240)
            outcome={"alarms":len(alerts)}
            for radius in (120,240):
                selected,dist=associate(alerts,refs,radius)
                groups=Counter(int(alerts[j,0]) for j in selected)
                outcome[f"within_{radius}m"]=dict(matches=len(selected),misses=len(refs)-len(selected),
                    unassociated=len(alerts)-len(selected),matches_by_burst={str(g):groups[g] for g in NEW})
            assert outcome["within_120m"]["matches"]<=outcome["within_240m"]["matches"]
            results[combo][setting]=outcome
    controls={c:{s:old["outcomes"][c][s] for s in SETTINGS} for c in ("rd","focused","permuted_rd","constant")}
    write_json(HERE/"results.json",dict(blind_source_scores_receipt=sha(HERE/"blind.json"),
        independently_reread_daily_ais_member_crc32=crc,unique_evaluable_references=len(refs),
        actual_burst_reference_pairs=sum(map(len,refs.values())),observations=results,
        previous_classical_same_geometry_and_budget=controls,whole_water_true_precision=None,
        whole_water_true_false_alarm_rate=None,elapsed_s=round(time.perf_counter()-start,2),peak_rss_mib=peak_rss_mib()))


if __name__=="__main__":
    run()
