"""Evaluate the precomputed historical alerts at fixed source thresholds and fixed caps."""
from collections import Counter
import sys
import time
import numpy as np
from scipy.spatial import cKDTree
from shapely import covers,points,prepare
from shapely.geometry import Point,shape
from shapely.ops import unary_union
from shapely.prepared import prep

from experiment import COMBOS, SETTINGS, HERE, ROOT, BASE, LOCAL, NEW, readjson
from search import sha, write_json, peak_rss_mib
from associate import associate, read_frozen


def load_references(domains):
    sys.path.extend([str(ROOT/"tools_local"),str(ROOT/"public_segment_geometry"),str(ROOT/"range_grid_validation")])
    from pyproj import Transformer
    from ais_extent import collect,seconds
    from ais_range import position
    feat=readjson(ROOT/"public_segment_geometry/private/matched_bursts.geojson")["features"]
    polys={g:shape(feat[g]["geometry"]) for g in NEW}
    rows,crc=collect(ROOT/"new_public_intake/private/aisdk-2024-04-03.zip",
                     prep(unary_union(list(polys.values())).envelope.buffer(.05)))
    projection=Transformer.from_crs(4326,32633,always_xy=True)
    ref={}
    for g in NEW:
        physical=prep(domains[g]);nominal=prep(polys[g])
        mid=sum(seconds(feat[g]["properties"][k]) for k in ("raw_start","raw_end"))/2
        for key,track in rows.items():
            ll=position(track,mid)
            if ll is None or not nominal.covers(Point(*ll)):continue
            xy=np.array(projection.transform(*ll))
            if physical.covers(Point(*xy)):ref.setdefault(key,{})[g]=xy
    return ref,crc


def run():
    start=time.perf_counter(); receipt=readjson(HERE/"blind.json")
    assert not receipt["uses_danish_references"] and receipt["groups"]==NEW
    assert sha(LOCAL/"blind.npy")==receipt["local_positions_sha256"]
    assert sha(ROOT/"denmark_rd_blind_search/blind_search.json")==receipt["original_domain_manifest"]
    _,domains,_=read_frozen()
    a=np.load(LOCAL/"blind.npy",allow_pickle=False)
    old=np.load(BASE/"private/blind.npy",allow_pickle=False)
    # Prior true-SAR RD and focused methods occupied slots 0 and 2.
    for ci in (0,2):
        for si in (0,1):
            assert np.array_equal(a[(a[:,0]==ci)&(a[:,1]==si)],old[(old[:,0]==ci)&(old[:,1]==si)])
    ref,crc=load_references(domains)
    assert len(ref)==34 and sum(map(len,ref.values()))==38
    summaries={}
    for ci,c in enumerate(COMBOS):
        summaries[c]={}
        for si,s in enumerate(SETTINGS):
            rows=a[(a[:,0]==ci)&(a[:,1]==si),2:]
            assert len(rows)==receipt["counts"][c]["counts"][s] and not cKDTree(rows[:,1:]).query_pairs(240)
            for g,dom in domains.items():
                prepare(dom)
                assert covers(dom,points(rows[rows[:,0]==g,1:])).all()
            outcome={"alarms":len(rows),"alerts_per_1000_km2":len(rows)*1000/receipt["exposure_km2"]}
            for tol in (120,240):
                selected,distance=associate(rows,ref,tol)
                by=Counter(int(rows[k,0]) for k in selected)
                outcome[str(tol)]=dict(matched=len(selected),missed=len(ref)-len(selected),
                    unassociated=len(rows)-len(selected),matches_by_burst={str(g):by[g] for g in NEW})
            summaries[c][s]=outcome
    write_json(HERE/"results.json",dict(blind_receipt_sha256=sha(HERE/"blind.json"),historical_archive_crc32=crc,
        same_earlier_centered_budget_positions_reproduced=True,unique_reference=34,reference_burst_pairs=38,
        results=summaries,true_whole_sea_precision=None,true_whole_sea_false_alarm_rate=None,
        elapsed_s=round(time.perf_counter()-start,2),peak_rss_mib=peak_rss_mib()))


if __name__=="__main__":
    run()
