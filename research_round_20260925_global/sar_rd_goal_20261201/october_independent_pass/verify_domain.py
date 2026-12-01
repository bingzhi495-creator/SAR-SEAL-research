"""Reconcile independent rectangle counts, published area and sampled projected neighbour spacing."""
import numpy as np
from scipy.ndimage import convolve,minimum_filter
from shapely import from_wkb
from shapely.ops import unary_union

from blind import CACHE,GROUPS,HERE,ROOT,digest,load,save
import sys
sys.path.insert(0,str(ROOT/'tools_local'))
from pyproj import Geod,Transformer


def run():
    dom=load(HERE/'domain.json'); assert dom['groups']==GROUPS and not dom['uses_broadcast']
    ring=np.ones((13,13),np.int16);ring[4:9,4:9]=0
    back=Transformer.from_crs(3035,4326,always_xy=True);geod=Geod(ellps='WGS84')
    spacing=[];area_polys=[];parts=0;full=0
    for g,rec in zip(GROUPS,dom['parts']):
        assert rec['group']==g
        f=CACHE/f'domain_{g}.wkb'; assert digest(f)==dom['private_file_commitments'][f.name]
        a=from_wkb(f.read_bytes());assert a.is_valid and abs(a.area/1e6-rec['group_union_km2'])<1e-7;area_polys.append(a)
        for part in rec['parts']:
            with np.load(CACHE/str(g)/('sea_'+part['suffix']+'.npz'),allow_pickle=False) as ar:
                m=ar['mask'];rd=ar['power'];fo=ar['reference'];xy=np.full((*m.shape,2),np.nan);xy[m]=ar['xy']
            mask=m & (rd>0) & np.isfinite(rd) & (fo>0) & np.isfinite(fo)
            interior=(minimum_filter(mask.astype('u1'),3,mode='constant',cval=0)>0) & (convolve(mask.astype('i2'),ring,mode='constant',cval=0)>=100)
            assert int(interior.sum())==part['searched_cells'];parts+=1;full+=int(interior.sum())
            rr,cc=np.nonzero(interior)
            if not len(rr):continue
            idx=np.linspace(0,len(rr)-1,min(100,len(rr)),dtype=int);rr,cc=rr[idx],cc[idx]
            first=xy[rr,cc];ll0=back.transform(*first.T)
            for other in (xy[rr+1,cc],xy[rr,cc+1]):
                ll1=back.transform(*other.T);geodesic=geod.inv(*ll0,*ll1)[2];projected=np.linalg.norm(other-first,axis=1)
                spacing.extend((projected-geodesic).tolist())
    assert full==dom['summed_searched_native_cells']
    union=unary_union(area_polys);assert abs(union.area/1e6-dom['combined_exposure_km2'])<1e-6
    v=load(HERE/'workpoints.json');assert v['source_date']=='2020-07-19' and not v['used_new_pass_labels']
    save('verification.json',dict(total_checked_native_cells=full,checked_parts=parts,exact_count_agreement=True,
         union_sq_km=union.area/1e6,projection_vs_geodesic_adjacent_samples=len(spacing),
         adjacent_distance_difference_m_abs_p95=float(np.percentile(np.abs(spacing),95)) if spacing else None,
         adjacent_distance_difference_m_abs_max=float(np.max(np.abs(spacing))) if spacing else None))


if __name__=='__main__':run()
