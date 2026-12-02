"""Score the already committed pools against their original date-specific civilian cohorts."""
import argparse
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree
from shapely import from_wkb

from rank_pool import DATA, PROJECT, WORK, HERE, DAYS, NAMES, read, write, digest


def load_refs(day):
    if day==DAYS[0]:
        sys.path.insert(0,str(PROJECT/"source_sea_background"))
        from assess import load_references
        from associate import read_frozen
        _,dom,_=read_frozen()
        ref,crc=load_references(dom)
        old=read(PROJECT/"source_sea_background/results.json")
        assert crc==old["historical_archive_crc32"] and len(ref)==old["unique_reference"]==34
        assert sum(map(len,ref.values()))==old["reference_burst_pairs"]
        return ref
    sys.path.insert(0,str(PROJECT/"october_reference_scoring"))
    from score import collect,read_instrument,references
    from pyproj import Transformer
    frozen=read(PROJECT/"october_independent_pass/blind.json")
    dom={}
    for g in frozen["groups"]:
        key=f"domain_{g}.wkb"
        path=DATA/"october_independent_pass/private"/key
        assert digest(path)==frozen["private_file_commitments"][key]
        dom[g]=from_wkb(path.read_bytes())
    inst=read_instrument(DATA/"october_focus_reference/private/matched_bursts.geojson",frozen["groups"])
    archive=DATA/"independent_pass_inventory/catalog_cache/aisdk-2024-10-26.zip"
    tracks,crc,n=collect(archive,[k[1] for k in inst.values()])
    ref,cohort=references(tracks,inst,dom,Transformer.from_crs(4326,3035,always_xy=True).transform)
    old=read(PROJECT/"october_reference_scoring/results.json")
    assert crc==old["day_archive_crc32"] and n==old["rows_streamed"] and cohort==old["cohort"]
    return ref


def cardinality(graph):
    if not graph.size:
        return 0
    return int(np.count_nonzero(maximum_bipartite_matching(csr_matrix(graph),perm_type="column")>=0))


def evaluate(points,ref,radius):
    # Keep only columns with some possible same-burst edge. This changes no assignment.
    keys=sorted(ref)
    edges={}
    for g in np.unique(points[:,0]).astype(int):
        ix=np.flatnonzero(points[:,0]==g)
        tree=cKDTree(points[ix,1:])
        for i,key in enumerate(keys):
            if g not in ref[key]:
                continue
            p=ref[key][g]
            for j in ix[tree.query_ball_point(p,radius)]:
                edges[i,int(j)]=np.linalg.norm(points[j,1:]-p)
    n=len(keys)
    col=sorted({j for i,j in edges})
    lookup={j:k for k,j in enumerate(col)}
    m=len(col)
    cost=np.full((n,m+n),2*(n+1),float)
    cost[:,m:]=n+1
    for (i,j),distance in edges.items():
        cost[i,lookup[j]]=distance/radius
    rows,cols=linear_sum_assignment(cost)
    matched=set(rows[cols<m].tolist())
    graph=cost[:,:m]<=1
    assert len(matched)==cardinality(graph)
    # A selected identity is indispensable iff deleting its row lowers max cardinality.
    # Any different maximal matched-identity set must omit at least one selected identity.
    ambiguous=sum(cardinality(np.delete(graph,i,axis=0))==len(matched) for i in matched)
    return matched,dict(hits=len(matched),missed=n-len(matched),unassociated=len(points)-len(matched),
                        selected_references_optional_in_another_maximum=ambiguous)


def unpack_checks(day):
    checks={}
    if day==DAYS[0]:
        previous=read(PROJECT/"source_sea_background/results.json")["results"]["sea_background_rd"]
        for cap,key in (("low","low_cap"),("medium","medium_cap"),("source_count","source_threshold")):
            checks[cap]={r:previous[key][str(r)]["matched"] for r in (120,240)}
    else:
        prev=read(PROJECT/"october_reference_scoring/results.json")["methods"]
        for cap,key in (("low","low"),("source_count","threshold")):
            rec=prev["cnn_sea_background_rd_"+key]
            checks[cap]={r:rec[f"within_{r}m"]["reference_matches"] for r in (120,240)}
    return checks


def run(day):
    blind=read(HERE/"blind.json")
    for name in DAYS:
        assert digest(WORK/f"pool_{name}.npz")==blind["dates"][name]["pool_hash"]
    entry=blind["dates"][day]
    with np.load(WORK/f"pool_{day}.npz") as z:
        xy,scores=z["locations"],z["scores"]
    ref=load_refs(day)
    checks=unpack_checks(day)
    results={}
    for budget,n in entry["caps"].items():
        ranks={}
        ids={}
        for j,name in enumerate(NAMES):
            order=np.argsort(-scores[:,j],kind="stable")[:n]
            pts=xy[order]
            block={}
            for r in (120,240):
                found,metrics=evaluate(pts,ref,r)
                ids[name,r]=found
                block[str(r)]=metrics
                if name=="cnn" and budget in checks:
                    assert len(found)==checks[budget][r]
            ranks[name]=block
        paired={}
        for r in (120,240):
            a,b=ids["local_db",r],ids["local_z",r]
            paired[str(r)]=dict(retained=len(a&b),gained=len(b-a),lost=len(a-b),missed_both=len(ref)-len(a|b))
        results[budget]=dict(alarms=n,measures=ranks,local_db_to_z_same_reference=paired)
    maxpool={str(r):evaluate(xy,ref,r)[1] for r in (120,240)}
    write(HERE/f"results_{day}.json", dict(date=day,known_vessels=len(ref),vessel_burst_pairs=sum(map(len,ref.values())),
          area_km2=entry["area_km2"],original_cnn_hit_totals_exact=True,all_retained_proposals=maxpool,
          working_points=results,whole_sea_precision=None,true_false_alarm_density=None))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("day",choices=DAYS)
    run(parser.parse_args().day)
