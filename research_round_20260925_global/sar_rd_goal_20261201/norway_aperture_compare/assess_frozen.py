"""Independent same-burst historical reference association after alarm lists are sealed."""
import sys
from hashlib import sha256
import numpy as np
from scipy.spatial import cKDTree
import shapely
from shapely.ops import unary_union

from spectra import LOCAL,ROOT,DATA,HERE,read,save
sys.path.insert(0,str(HERE.parent/"norway_focused_cnn"))
from extended_reference import fetch
from assess import admitted
sys.path.insert(0,str(ROOT/"denmark_rd_blind_search"))
from associate import associate


def main():
    manifest=read(HERE/"blind.json")
    points=LOCAL/"blind.npz"
    assert manifest["read_broadcast"] is False and sha256(points.read_bytes()).hexdigest()==manifest["candidate_sha256"]
    full,domains,req=fetch(ROOT,DATA)
    initial,_,_=admitted(ROOT,DATA,domains)
    assert len(full)==4 and len(initial)==3 and set(initial)<=set(full)
    assert abs(unary_union(list(domains.values())).area/1e6-manifest["area_km2"])<1.e-8
    prev_cnn=read(HERE.parent/"coarse_sea_training/results.json")["results"]
    totals={}
    with np.load(points,allow_pickle=False) as z:
        for name in z.files:
            method,setting=name.split("__");a=z[name]
            assert len(a)==manifest["methods"][method][setting]
            assert np.all(np.diff(a[:,1])<=0) and (len(a)<2 or not cKDTree(a[:,2:]).query_pairs(240.))
            for g in domains:
                local=a[a[:,0]==g]
                assert shapely.contains_xy(domains[g],local[:,2],local[:,3]).all()
            item={"reported":len(a)}
            for label,ref in (("full",full),("initial",initial)):
                item[label]={}
                for radius in (120,200,240):
                    ids,_=associate(a[:,[0,2,3]],ref,radius);n=len(ids)
                    result=dict(hits=n,misses=len(ref)-n,unmatched=len(a)-n)
                    item[label][str(radius)]=result
                    if method in ("source_cnn_old64","source_cnn_focused"):
                        ch="rd" if method.endswith("64") else "focused"
                        tag={"low":"low","medium":"medium","threshold":"source"}[setting]
                        lkey={"full":"full_measured_query","initial":"initial_parent_query"}[label]
                        d=prev_cnn["sea_background_"+ch+"__"+tag][lkey][str(radius)]
                        assert (n,result["misses"],result["unmatched"])==(d["hits"],d["misses"],d["unmatched_alerts"])
            totals[name]=item
    save("results.json",dict(source="2024-03-11 historical retrospective",union_km2=manifest["area_km2"],
         reference_counts=dict(full=4,initial=3),group_and_240m_nms_verified=True,
         matched=totals,whole_sea_recall=None,true_precision=None,true_false_alarm_density=None))


if __name__=="__main__":
    main()
