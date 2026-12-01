"""Classify the original observed 20 m cells against two coastlines without enlarging the search mask."""
from collections import Counter
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
import os
import sys
import numpy as np
import shapely
from shapely.geometry import box
from shapely.ops import transform

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("SAR_RD_RESEARCH_ROOT",HERE.parent))
sys.path.insert(0,str(ROOT/"dense_later_replay"))
from grid import common,scan
scan.geolibs()
sys.path.insert(0,str(ROOT/"tools_local"))
sys.path.insert(0,str(ROOT))
import shapefile
from make_searchable_sea import TO_DEGREES,gshhg_layer,mask_from_reader
from rasterio.features import geometry_mask
from affine import Affine

REGIONS=("offshore","nearshore","map_land")
LAYERS=("natural_earth","gshhg_full")
RADII=(1800,1980,2000,2020,2200)


def load_maps(day):
    _,_,_,sea,grid,_,forward,inverse=common(day)
    minx,miny,maxx,maxy=sea.bounds
    roi=box(minx-20000,miny-20000,maxx+20000,maxy+20000)
    ll=box(*transform(inverse.transform,shapely.segmentize(roi,1000)).bounds)
    cut_boundary=transform(forward.transform,shapely.segmentize(ll.boundary,.01))
    margin=sea.distance(cut_boundary)
    assert margin>10000
    with ZipFile(ROOT/"geometry_local/ne_10m_land.zip") as nezip:
        streams={k:BytesIO(nezip.read("ne_10m_land."+k)) for k in ("shp","shx","dbf")}
        with shapefile.Reader(**streams) as f:
            ne=mask_from_reader(f,ll)
    with ZipFile(ROOT/"engineering_local/gshhg-shp-2.3.7.zip") as z:
        gs=gshhg_layer(z,"f",1,ll)
    maps={name:transform(forward.transform,transform(TO_DEGREES,geom)) for name,geom in zip(LAYERS,(ne,gs))}
    return maps,grid*Affine.scale(2),forward,inverse,float(margin)


def point_classes(land,x,y):
    points=shapely.points(x,y)
    covered=shapely.covers(land,points)
    distances=shapely.distance(land,points)
    codes=np.where(covered,2,np.where(distances<=2000,1,0))
    return np.asarray(codes),np.asarray(distances)


def inside(geom,size,aff,bounds):
    if not geom.intersects(bounds):return np.zeros(size,bool)
    local=geom.intersection(bounds)
    if local.is_empty:return np.zeros(size,bool)
    return geometry_mask([local],size,transform=aff,invert=True)


def areas(day,data,maps,grid):
    src=data/"dense_polar_channels"/day
    state={name:{"class":Counter(),"edge20":0,"edge200":0,"verified":0,"changed":0} for name in LAYERS}
    buffers={name:{r:land.buffer(r,quad_segs=64) for r in RADII} for name,land in maps.items()}
    bounds_cross=Counter()
    centre_rows=0
    for name in scan.read(src/"grid.json")["files"]:
        with np.load(src/name) as f:
            y,x=f["offset"];sy,sx,h,w=f["core"]
            v=f["domain"][sy:sy+h,sx:sx+w]
        grid_local=grid*Affine.translation(x+sx,y+sy)
        tile=box(*(grid_local*(0,h)),*(grid_local*(w,0)))
        locations=np.where(v)
        decisions={}
        for layer,land in maps.items():
            agg=state[layer]
            onland=inside(land,v.shape,grid_local,tile)[locations]
            waves={r:inside(g,v.shape,grid_local,tile)[locations] for r,g in buffers[layer].items()}
            local_class=np.where(onland,2,np.where(waves[2000],1,0))
            # Correct every point near the finite circular-buffer approximation, also check 24 controls per tile.
            border=waves[2020]&~waves[1980]
            chosen=np.unique(np.r_[np.flatnonzero(border),
                                   np.linspace(0,len(local_class)-1,min(24,len(local_class)),dtype=int)])
            rows,cols=locations[0][chosen],locations[1][chosen]
            cx,cy=grid_local*(cols+.5,rows+.5)
            exact,dist=point_classes(land,cx,cy)
            agg["changed"]+=int((local_class[chosen]!=exact).sum())
            local_class[chosen]=exact
            agg["verified"]+=len(chosen)
            for code,label in enumerate(REGIONS):
                agg["class"][label]+=int((local_class==code).sum())
            agg["edge20"]+=int((waves[2020]&~waves[1980]).sum())
            agg["edge200"]+=int((waves[2200]&~waves[1800]).sum())
            decisions[layer]=local_class
        vcomb=3*decisions[LAYERS[0]]+decisions[LAYERS[1]]
        for i,count in enumerate(np.bincount(vcomb,minlength=9)):
            bounds_cross[REGIONS[i//3]+"/"+REGIONS[i%3]]+=int(count)
        centre_rows+=len(vcomb)
    expected=scan.read(src/"grid.json")["joint_core_cells"]
    assert centre_rows==expected==sum(bounds_cross.values())
    result={}
    for layer,agg in state.items():
        assert sum(agg["class"].values())==expected
        result[layer]=dict(cells=dict(agg["class"]),area_km2={k:n*.0004 for k,n in agg["class"].items()},
          cells_within_20m_of_2km=int(agg["edge20"]),cells_within_200m_of_2km=int(agg["edge200"]),
          raw_buffer_exact_point_checks=int(agg["verified"]),raw_buffer_labels_corrected=int(agg["changed"]))
    return dict(total_cells=expected,total_area_km2=expected*.0004,maps=result,
                by_natural_earth_and_gshhg_cell_count=dict(bounds_cross))
