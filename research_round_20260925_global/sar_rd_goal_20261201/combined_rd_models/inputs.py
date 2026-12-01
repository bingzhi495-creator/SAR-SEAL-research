"""Recover the two RD-only detection streams and independently verify sparse components against prior counts."""
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from shapely.geometry import Point,shape
from shapely.prepared import prep

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
sys.path.insert(0,str(ROOT/"teacher_direct_rd"))
from mosaic import TRAIN,TEST,load,save,sources,focused_path,Affine,Transformer
sys.path.insert(0,str(ROOT))
from score_ground import geocode,reference_by_product,xyz


def sparse_objects(c,v):
    """Equivalent to a single cross dilation, 8-connected labeling and the submission's vessel filters."""
    h,w=c.shape
    pts=[]
    for y in range(0,h,128):
        yy,xx=np.nonzero(c[y:y+128]>100)
        if len(yy):
            pts.append((yy+y)*w+xx)
    if not pts:
        return (np.empty(0,int),np.empty(0,int),np.empty(0),np.empty(0,bool))
    core=np.concatenate(pts)
    iy,ix=np.divmod(core,w)
    cells=[core]
    for dy,dx in ((0,1),(0,-1),(1,0),(-1,0)):
        selected=(ix+dx>=0)&(ix+dx<w)&(iy+dy>=0)&(iy+dy<h)
        cells.append(core[selected]+dy*w+dx)
    cells=np.unique(np.concatenate(cells))
    iy,ix=np.divmod(cells,w)
    left=[]; right=[]
    for dy,dx in ((0,1),(1,-1),(1,0),(1,1)):
        take=(ix+dx>=0)&(ix+dx<w)&(iy+dy<h)
        first=np.flatnonzero(take)
        want=cells[take]+dy*w+dx
        loc=np.searchsorted(cells,want).clip(max=len(cells)-1)
        found=cells[loc]==want
        left.append(first[found])
        right.append(loc[found])
    left,right=np.concatenate(left),np.concatenate(right)
    adj=coo_matrix((np.ones(len(left),np.uint8),(left,right)),shape=(len(cells),len(cells))).tocsr()
    _,group=connected_components(adj,directed=False)
    n=np.bincount(group)
    ys=(np.bincount(group,iy)/n).astype(int)
    xs=(np.bincount(group,ix)/n).astype(int)
    centre=np.bincount(group,c[iy,ix])/n
    vessel=(np.bincount(group,v[iy,ix]>100)>8)|(np.bincount(group,v[iy,ix])/n>90)
    return ys,xs,centre,vessel


def map_scope(day):
    coverage,_,_=sources(day)
    f,=load(coverage/"water_ne.geojson")["features"]
    region=prep(shape(f["geometry"]))
    scene=f["properties"]["product"]
    return scene,region,f["properties"]["area_km2"]


def get_truth(day):
    coverage,_,_=sources(day)
    scene,region,_=map_scope(day)
    return reference_by_product(coverage/"source.csv",{scene:region})[scene]


def streams(day):
    scene,region,area=map_scope(day)
    coverage,signals,_=sources(day)
    if day==TRAIN:
        base=OUT/"private"/day
        pred=ROOT/"rolling_proposals/expanded"/day/"private/zero100.json"
        if not (OUT/"scan_raw.json").exists():
            raise ValueError("Earlier author scan is not complete")
    elif day==TEST:
        base=ROOT/"teacher_direct_rd/private"/day
        pred=coverage/"base_zero100.json"
    else:
        raise ValueError("Unregistered time")
    folder=OUT/"private"/day
    folder.mkdir(parents=True,exist_ok=True)
    file=folder/"streams.npz"
    if file.is_file():
        with np.load(file,allow_pickle=False) as archive:
            return {k:[(float(s),p,"observed") for s,p in zip(archive[k+"_s"],archive[k+"_xyz"])] for k in ("r34","box")}
    c,v=[np.load(base/"raw"/(k+".npy"),mmap_mode="r") for k in ("center","vessel")]
    yy,xx,score,flag=sparse_objects(c,v)
    support=np.load(base/"support.npy",mmap_mode="r")
    meta=load(focused_path(day)/"image.json")
    utm=Affine(*meta["affine"])
    ll=Transformer.from_crs(meta["epsg"],4326,always_xy=True)
    lon,lat=ll.transform(*(utm*(xx+.5,yy+.5)))
    within=np.array([region.covers(Point(x,y)) for x,y in zip(lon,lat)],bool)
    keep=within&flag&(support[yy,xx]>0)
    r34=sorted([(float(score[i]),xyz(lat[i],lon[i]),"observed") for i in np.flatnonzero(keep)],key=lambda v:-v[0])
    if day==TEST:
        check=load(ROOT/"teacher_direct_rd/score_raw.json")
        if [len(flag),int(flag.sum()),len(r34)]!=[check["full_scene_objects"],check["full_scene_vessel"],check["inside_water_and_supported_vessel"]]:
            raise ValueError("Sparse connected components disagree with the complete 7/24 scorer")
    pieces={str(p["properties"]["id"]):prep(shape(p["geometry"])) for p in load(coverage/"searchable.geojson")["features"]}
    args=SimpleNamespace(validation=signals/"native",safe=ROOT/"engineering_local/safe_annotations",format="projected",predictions=pred)
    original=sorted(geocode(args,{scene:region},pieces,len(pieces))[scene],key=lambda v:-v[0])
    xyzs=np.array([item[1] for item in original])
    tree=cKDTree(xyzs)
    skip=set()
    boxes=[]
    for i,(s,pt,patch) in enumerate(original):
        if i in skip:
            continue
        for j in tree.query_ball_point(pt,75):
            if j>i and patch!=original[j][2]:
                skip.add(j)
        boxes.append((s,pt,"observed"))
    result=dict(r34=r34,box=boxes)
    arr={}
    for key,calls in result.items():
        arr[key+"_s"]=np.array([c[0] for c in calls])
        arr[key+"_xyz"]=np.array([c[1] for c in calls]).reshape(-1,3)
    np.savez(file,**arr)
    save(OUT/("streams_"+day+".json"),dict(day=day,registered_charts=len(pieces),r34_components_whole=len(score),
        r34_whole_classified_vessels=int(flag.sum()),r34_supported_search_domain=len(r34),
        box_with_cross_crop_repeats=len(original),box_after_original_75m_merging=len(boxes),area_km2=area))
    return result
