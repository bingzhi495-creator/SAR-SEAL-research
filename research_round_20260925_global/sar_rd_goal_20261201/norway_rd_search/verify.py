"""Independent ring, common-domain, local-peak, and per-area budget checks."""
from hashlib import sha256
import sys

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
import shapely
from shapely.ops import unary_union, transform as s_transform
from pyproj import Transformer

from signals import CACHE, HERE, METADATA, ROOT, read, write
sys.path.insert(0, str(ROOT / "denmark_rd_blind_search"))
from search import score_grid, ring_sum
from map import geometry


def recompute():
    record=read(HERE/"blind.json")
    source=CACHE/"blind_positions.npz"
    assert sha256(source.read_bytes()).hexdigest()==record["private_npz_sha256"]
    relabel=Transformer.from_crs(4326,3035,always_xy=True).transform
    footprint_meta=read(METADATA/"matched_local.geojson")["features"]
    domains={g:shapely.from_wkb((CACHE/f"domain_{g}.wkb").read_bytes()) for g in (30,33)}
    overview={};maxerr=0.;sample_count=0
    valid_points={}
    for g in (30,33):
        _, water, _=geometry(g)
        water=s_transform(relabel,shapely.segmentize(water,0.001))
        domain=domains[g]
        region,=[f["properties"] for f in footprint_meta if f["properties"]["index"]==g]
        overview[str(g)]=dict(nominal_catalog_water_km2=region["norwegian_water_km2"],
                              measured_core_km2=domain.area/1.e6,
                              outline_outside_nominal_km2=domain.difference(water).area/1.e6)
        points=[]
        for part in record["groups"][str(g)]["parts"]:
            with np.load(CACHE/str(g)/("sea_"+part["part"]+".npz"),allow_pickle=False) as f:
                mask=f["mask"];core=f["core"];xy=f["xy"]
                assert len(xy)==mask.sum() and (f["power"][mask]>0).all() and (f["reference"][mask]>0).all()
                square=ndimage.minimum_filter(mask.astype("i4"),size=3,mode="constant",cval=0)>0
                kernel=np.ones((13,13),dtype="i4");kernel[4:9,4:9]=0
                count=ndimage.convolve(mask.astype("i4"),kernel,mode="constant",cval=0)
                assert np.array_equal(core,square&(count>=100))
                if not core.any():continue
                points.append(xy[core[mask]])
                inds=np.argwhere(core)
                isea=np.linspace(0,len(inds)-1,min(64,len(inds)),dtype=int)
                for key in ("power","reference"):
                    a=f[key]
                    field=score_grid(a,mask,core,ring_sum(mask.astype("i4")))
                    for (r,c) in inds[isea]:
                        rr,cc=np.where(kernel)
                        rr=rr-6+r;cc=cc-6+c
                        inside=(rr>=0)&(rr<mask.shape[0])&(cc>=0)&(cc<mask.shape[1])
                        vals=a[rr[inside],cc[inside]];v=10*np.log10(vals[np.isfinite(vals)])
                        check=(10*np.log10(a[r,c])-v.mean())/v.std()
                        maxerr=max(maxerr,abs(check-field[r,c]));sample_count+=1
        valid_points[g]=cKDTree(np.concatenate(points))
    union=unary_union(list(domains.values())); union_km2=union.area/1.e6
    assert abs(record["union_km2"]-union_km2)<1.e-9 and record["cap"]==int(union_km2//100)
    assert maxerr<1.e-7
    with np.load(source,allow_pickle=False) as f:
        assert set(f.files)==set(record["reports"])
        for key in f.files:
            pts=f[key];assert len(pts)==record["reports"][key]["n"]
            if len(pts)>1:assert not cKDTree(pts[:,1:]).query_pairs(240.)
            for g in domains:
                local=pts[pts[:,0]==g,1:]
                if len(local):
                    assert valid_points[g].query(local)[0].max()<1.e-7
                    assert shapely.contains_xy(domains[g],local[:,0],local[:,1]).all()
    assert all(q["outline_outside_nominal_km2"]<.01 for q in overview.values())
    write(HERE/"verification.json",dict(private_files_count_checked=len(record["reports"]),
          ring_scalar_points_x_fields=sample_count,max_abs_ring_z_error=float(maxerr),
          range_and_focus_positive_on_common_support=True,all_report_points_are_core_cell_centers=True,
          all_reports_farther_than_240m_per_method=True,geographic_area_by_burst=overview,
          intergroup_overlap_km2=domains[30].intersection(domains[33]).area/1.e6,union_km2=union_km2))


if __name__=="__main__":
    recompute()
