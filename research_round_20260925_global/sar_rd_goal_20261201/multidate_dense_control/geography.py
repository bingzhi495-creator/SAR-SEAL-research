"""Audit the strict geographic ceiling and fix truly external evaluation cells without later labels."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import sys

import numpy as np
import shapely
from shapely.geometry import box,Point,shape
from shapely.ops import unary_union
from shapely.strtree import STRtree
from experiment import HERE,ROOT,FIRST,SECOND,LATER,adapt,scan,get,put,folder,raw_sea
sys.path.insert(0,str(ROOT/"dense_later_replay"))
from grid import common


def main(data):
    Affine,Transformer,geometry_mask,*_=scan.geolibs()
    from rasterio.features import shapes
    cache=data/HERE.name
    proj=Transformer.from_crs(4326,32631,always_xy=True)
    orig={d:raw_sea(d,proj) for d in (FIRST,SECOND,*LATER)}
    uni=unary_union([orig[d] for d in LATER])
    # Round buffers slightly outward to cover polygonal arc approximation at 2.1 km.
    invalid=unary_union([orig[FIRST],orig[SECOND]]).buffer(2100 / np.cos(np.pi/256),quad_segs=64)
    cache.mkdir(parents=True,exist_ok=True)
    later={}
    actual=[]
    for day in LATER:
        _,_,water_ll,water,grid,*_=common(day)
        base=grid*Affine.scale(2)
        sea=water.difference(invalid)
        # Metric area in the common projected system; diagnostic separately from supported cell area.
        (cache/(day+"_subdomain.wkb")).write_bytes(sea.wkb)
        src=folder(data,day)
        masks={}
        n_all=0
        for file in get(src/"grid.json")["files"]:
            with np.load(src/file) as v:
                r0,c0=v["offset"];sr,sc,h,w=v["core"]
                r,c=r0+sr,c0+sc
                core=v["domain"][sr:sr+h,sc:sc+w]
                aff=base*Affine.translation(c,r)
                sub=geometry_mask([sea],out_shape=(h,w),transform=aff,invert=True)&core if not sea.is_empty else np.zeros_like(core)
                masks[file[:-4]]=sub
                n_all+=int(core.sum())
                for poly,_ in shapes(core.astype("u1"),mask=core,transform=aff):
                    actual.append(shapely.make_valid(shape(poly)))
        np.savez_compressed(cache/(day+"_domain.npz"),**masks)
        cells=sum(int(q.sum()) for q in masks.values())
        assert n_all==get(src/"grid.json")["cells"]
        fa=ROOT/"third_development_footprint/additional"/FIRST/"private/water_ne.geojson"
        early_ll=shape(get(fa)["features"][0]["geometry"])
        gap=max(0,early_ll.bounds[1]-water_ll.bounds[3],water_ll.bounds[1]-early_ll.bounds[3])
        later[day]=dict(cells=cells,area_km2=cells*.0004,full_cells=n_all,subdomain_projected_nominal_area_km2=sea.area/1e6,
                        first_date_minimum_ground_distance_lower_bound_m_from_latitude=gap*110000,subdomain_buffer_m=2100)
    tree=STRtree(actual)
    full,entries,aff,_=adapt.read_truth(SECOND,data)
    def measure(rows):
        geoms=[]
        kinds=[]
        patches=[]
        for role,p in rows:
            a,b,c=p
            lon,lat=np.rad2deg([np.arctan2(b,a),np.arctan2(c,np.hypot(a,b))])
            x,y=proj.transform(lon,lat)
            col,row=np.floor((~aff)*(x,y)).astype(int)
            r,c=row//128*128,col//128*128
            geoms.append(Point(x,y));kinds.append(role)
            patches.append(box(*(aff*(c,r+128)),*(aff*(c+128,r))))
        out={}
        for tag,obj in (("point",geoms),("complete_128_window",patches)):
            obj=np.asarray(obj,dtype=object)
            dn=shapely.distance(obj,uni)
            loc,du=tree.query_nearest(obj,return_distance=True,all_matches=False)
            assert np.array_equal(loc[0],np.arange(len(obj)))
            for name,dist in (("nominal",dn),("actual_cells",du)):
                table={}
                for role in ("ship","nonship","uncertain"):
                    v=dist[np.asarray(kinds)==role]
                    table[role]=dict(rows=len(v),beyond_1400m=int((v>1400).sum()),max_distance_m=float(v.max()))
                out[tag+"_"+name]=table
        return out
    report=dict(later_subdomains=later,strict_feasibility_searchable_references=measure([(k,p) for k,p,_,_ in entries]),
                strict_feasibility_all_references=measure(full),later_labels_read=False,
                minimum_raw_support_gap_lower_bound_m=2100-2*18*20*np.sqrt(2)-2*10*np.sqrt(2))
    put(HERE/"geography.json",report)
    print(report,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);main(p.parse_args().data)
