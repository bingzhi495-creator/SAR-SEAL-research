"""Independently sample native chip values and recheck matches on two replay dates."""
import argparse
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.optimize import root
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree
from xml.etree import ElementTree as ET

from grid import HERE,ROOT,DATES,ChipGeometry,common,scan
from score import get_refs,xyz

def sample_original(day,cache):
    folder,feature,water,sea,grid,dims,forward,inverse=common(day)
    meta=scan.read(folder/"native_shapes.json")
    ids=sorted(meta,key=int)
    geos=[ChipGeometry.from_metadata(ET.parse(folder/"native"/f"DB_OPENSAR_VD_{key}.xml").getroot(),
          ROOT/"engineering_local/safe_annotations",meta[key]) for key in ids]
    @lru_cache(8)
    def source(i):
        key,geo=ids[i],geos[i]
        data=[np.load(p/(key+".npy"),mmap_mode="r") for p in (folder/"images",ROOT/"later_paired_focus/private"/day)]
        rows,cols=np.indices((512,512))
        mask=geo.valid(geo.pulse(rows),cols)&(data[0]>0)&(data[1]>0)
        return data,mask
    boxes=np.array([[min(g.longitudes),min(g.latitudes),max(g.longitudes),max(g.latitudes)] for g in geos])
    within_extent=0
    with_native_support=0
    for i,geo in enumerate(geos):
        _,mask=source(i)
        with_native_support+=int(np.any(mask))
        x,y=(~grid)*forward.transform(geo.longitudes,geo.latitudes)
        within_extent+=int(x.max()>=0 and y.max()>=0 and x.min()<dims[1] and y.min()<dims[0])
    saved=np.load(cache/"cells10.npy",mmap_mode="r",allow_pickle=False)
    manifest=scan.read(cache/"grid.json")
    checked=0
    height_errors=[]
    for name in manifest["files"][::5]:
        with np.load(cache/name,allow_pickle=False) as tile:
            sr,sc,h,w=tile["core"]
            r0,c0=tile["offset"]
            rr,cc=np.where(tile["domain"][sr:sr+h,sc:sc+w])
        mid=len(rr)//2
        r20,c20=rr[mid]+sr+r0,cc[mid]+sc+c0
        for dr,dc in [(0,0),(1,1)]:
            r,c=2*r20+dr,2*c20+dc
            lon,lat=inverse.transform(*(grid*(c+.5,r+.5)))
            poss=np.flatnonzero((boxes[:,0]<=lon)&(boxes[:,1]<=lat)&(lon<=boxes[:,2])&(lat<=boxes[:,3]))
            best=None
            for j in poss:
                geo=geos[j]
                def residual(rc):
                    a,b=geo.geo(rc[0],rc[1])
                    return [float(a)-lat,float(b)-lon]
                sol=root(residual,[255.,255.])
                y,x=sol.x
                if np.max(np.abs(residual(sol.x)))>1e-9 or not (0<=y<511 and 0<=x<511):
                    continue
                bands,mask=source(int(j))
                iy,ix=int(y),int(x)
                if not mask[iy:iy+2,ix:ix+2].all():
                    continue
                priority=1+int(64*min(y,x,511-y,511-x))
                if best is None or priority>best[0]:
                    dy,dx=y-iy,x-ix
                    weights=np.array([[(1-dy)*(1-dx),(1-dy)*dx],[dy*(1-dx),dy*dx]])
                    db=[int(np.rint(20*np.log10(np.sum(weights*b[iy:iy+2,ix:ix+2])))) for b in bands]
                    best=[priority,*db]
            assert best is not None
            height_errors.append(int(np.abs(saved[r,c].astype(int)-best).max()))
            checked+=1
    assert max(height_errors)==0
    return dict(native_10m_samples=checked,integer_disagreements=sum(v>0 for v in height_errors),
                all_registered=len(ids),chart_envelopes_intersecting_water_extent=within_extent,
                charts_with_any_native_positive_paired_support=with_native_support)

def count_qa(day,cache):
    from shapely.geometry import shape
    from shapely.ops import transform
    from pyproj import Transformer
    original,events,base,inverse,grid=get_refs(day,cache)
    n=sum(role=="ship" for role,_ in events)
    tree=cKDTree([point for role,point in events if role=="ship"])
    cell_count=0
    for name in grid["files"]:
        with np.load(cache/name) as z:
            a,b,h,w=z["core"]
            cell_count+=np.count_nonzero(z["domain"][a:a+h,b:b+w])
    assert cell_count==grid["cells"]
    qa={}
    for suff in ("","_hard"):
        report=scan.read(HERE/(day+"_scores"+suff+".json"))["models"]
        with np.load(cache/("calls"+suff+".npz")) as z:
            for k in z.files:
                ref=report[k]["searchable"]["locked"]["cal_best_f1"]
                s,rr,cc=z[k].T
                keep=s>=ref["threshold"]
                calls=xyz(z[k][keep],inverse,base)
                assert len(calls)==sum(ref["breakdown"].values())
                graph=cKDTree(np.array([v[1] for v in calls]).reshape(-1,3)).sparse_distance_matrix(tree,200.,output_type="coo_matrix")
                compat=csr_matrix((np.ones(graph.nnz),(graph.row,graph.col)),shape=graph.shape)
                maxhit=int((maximum_bipartite_matching(compat,perm_type="column")>=0).sum())
                assert maxhit>=ref["tp"]
                qa[k]=dict(reports=len(calls),original_tp=ref["tp"],maximum_matching_tp=maxhit)
    def region(p):
        feature,=scan.read(p)["features"]
        return shape(feature["geometry"])
    proj=Transformer.from_crs(4326,6933,always_xy=True)
    parent=ROOT/"later_acquisitions"
    here=transform(proj.transform,region(parent/day/"private/water_ne.geojson"))
    early=transform(proj.transform,region(ROOT/"third_development_footprint/additional/20200719/private/water_ne.geojson"))
    july24=transform(proj.transform,region(parent/"20200724"/"private/water_ne.geojson"))
    other=transform(proj.transform,region(parent/("20200910" if day=="20200824" else "20200824")/"private/water_ne.geojson"))
    return dict(cells_recounted=int(cell_count),ships=n,maximum_matching_checks=qa,
                july19_water_overlap_km2=here.intersection(early).area/1e6,
                july24_development_water_overlap_km2=here.intersection(july24).area/1e6,
                august_september_water_overlap_km2=here.intersection(other).area/1e6)

def run(data):
    scan.geolibs()
    out={}
    for day in DATES:
        cache=data/HERE.name/day
        out[day]={**sample_original(day,cache),**count_qa(day,cache)}
    assert np.isclose(out["20200824"]["august_september_water_overlap_km2"],out["20200910"]["august_september_water_overlap_km2"])
    scan.dump(HERE/"verification.json",out)
    print([(day,out[day]["native_10m_samples"],out[day]["august_september_water_overlap_km2"]) for day in DATES])

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    run(p.parse_args().data)

