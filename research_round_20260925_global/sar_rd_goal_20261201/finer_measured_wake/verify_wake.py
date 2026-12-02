"""Independent validation of all three directions/controls by exhaustive nearest-cell distances on real grids."""
from pathlib import Path
import os
import sys
import json

import numpy as np
from scipy.spatial.distance import cdist
from shapely.geometry import Point
from shapely.ops import unary_union
from shapely import contains_xy

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("SAR_RD_RESEARCH_ROOT","E:/SAR/seal/research_notes/sar_rd_goal_20261201"))
BASE=Path(os.environ.get("SAR_RD_DATA_ROOT","D:/SAR_PUBLIC_RD_CONTINUATION_20261201"))
sys.path.insert(0,str(ROOT/"ueikap_wake_visibility"))
from measure import chips_from_archive


def quantile(values,weights):
    order=np.argsort(values)
    v=values[order];w=weights[order]
    k=np.r_[0,np.cumsum(w)]
    return float(v[np.flatnonzero(k[1:]>=k[-1]/2)[0]])


def run():
    labels,get_anchor=chips_from_archive(BASE/"channel_independent_sources")
    allw=unary_union([c["wake"] for c in labels])
    report=json.loads((HERE/"results.json").read_bytes())
    checks=[];comparisons=0;max_delta=0.;rank_tests=0
    for n,entry in enumerate(report["frames"],1):
        with np.load(BASE/HERE.name/"private"/f"{n}.npz") as z:
            grid=z["xy"].astype(float); coords=grid.reshape(-1,2)
            power={k:z[k].ravel().copy() for k in ("rd","focused","halfshift","edge","nyquist")}
            slant=z["slant_range_m"].astype(float).ravel();wet=z["mask"].ravel()
        frame_center=Point(*grid.mean(axis=(0,1)))
        lab=min(labels,key=lambda item:item["frame"].centroid.distance(frame_center))
        assert lab["frame"].centroid.distance(frame_center)<4.
        pt=np.asarray(get_anchor(lab).coords)[0]
        inside=contains_xy(lab["wake"],*coords.T);anyw=contains_xy(allw,*coords.T)
        ix=np.where(wet&inside&(np.hypot(*(coords-pt).T)>=240))[0]
        assert len(ix)==entry["available_away_wake_centers"]
        south=np.gradient(grid,axis=0);east=np.gradient(grid,axis=1)
        area=np.abs(south[:,:,0]*east[:,:,1]-south[:,:,1]*east[:,:,0]).ravel()
        w=area[ix]
        diag=np.maximum(np.hypot(*(south+east).reshape(-1,2).T),np.hypot(*(south-east).reshape(-1,2).T)).ravel()
        limit=np.maximum(np.hypot(*south.reshape(-1,2).T),np.hypot(*east.reshape(-1,2).T)).max()
        x=coords[wet]-coords[wet].mean(0)
        cov=x.T@x;rhs=x.T@(slant[wet]-slant[wet].mean())
        normal=np.linalg.solve(cov,rhs);normal/=np.linalg.norm(normal)
        side=np.array([-normal[1],normal[0]])
        vol=coords[ix]
        def near(query):
            k=[];valid=[]
            for batch in np.array_split(query,np.ceil(len(query)/75).astype(int)):
                d=cdist(batch,coords,"sqeuclidean")
                j=d.argmin(1);ok=wet[j]&(d[np.arange(len(j)),j] <= (.5*diag[j]+2)**2)
                ok &= np.array([lab["frame"].covers(Point(v)) for v in batch])
                k.extend(j);valid.extend(ok)
            return np.asarray(k),np.asarray(valid)
        rev,ar=near(2*pt-vol);ar &= ~anyw[rev]
        p,ap=near(vol+320*side);m,am=near(vol-320*side)
        ds=np.column_stack([slant[p]-slant[ix],slant[m]-slant[ix]])
        ass=ap&am&~anyw[p]&~anyw[m]&(np.abs(ds).max(1)<=limit)
        both=ar&ass;checked=0
        for name,index,mask in (("reverse",rev[:,None],ar),("equal_range_sides",np.c_[p,m],ass),
                              ("common_reverse",rev[:,None],both),("common_sides",np.c_[p,m],both)):
            measured=entry["paired"][name]
            assert np.count_nonzero(mask)==measured["cells"]
            ok=mask.sum()>=20 and w[mask].sum()>=.2*w.sum()
            assert ok==measured["qualified"]
            if not ok:continue
            for ch,a in power.items():
                aa=a[ix[mask]].astype(float);bb=a[index[mask]].astype(float).mean(1)
                v=quantile(10*(np.log10(aa)-np.log10(bb)),w[mask])
                mean=10*(np.log10(np.average(aa,weights=w[mask]))-np.log10(np.average(bb,weights=w[mask])))
                signed=measured['channels'][ch]
                z=max(abs(v-signed['median_paired_db']),abs(mean-signed['mean_power_ratio_db']))
                max_delta=max(max_delta,z);checked+=2
        for field in ('direction_8','position_9'):
            value=entry[field]
            if not value['qualified']:continue
            d=[]
            for ch,c in value['channels'].items():
                scores=np.array(c['scores_relative_to_correct_db'])
                assert (scores < -1e-10).sum()+1==c['correct_minimum_rank']
                assert (scores<=1e-10).sum()==c['correct_maximum_rank']
                rank_tests+=1
        comparisons+=checked;checks.append(dict(chip_index=n,checks=checked))
    assert max_delta<1e-8 and comparisons>0
    out=dict(geometry="Exhaustive squared distances to all 16,384 measured-grid locations, independent normal equations and mask tests.",
             score="Independent decimal-log formula, cumulative-area median and paired linear means.",
             matched_statistic_values=comparisons,stored_rank_consistency_checks=rank_tests,maximum_absolute_difference_db=max_delta,frames=checks)
    (HERE/"verification.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    run()

