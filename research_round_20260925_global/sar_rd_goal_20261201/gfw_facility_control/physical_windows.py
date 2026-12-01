"""Bounded replay of observed dual-polarization power on fixed past candidate windows."""
import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import map_coordinates
from fit_source import features, HERE
from reorder import DAYS

BLOCK=64


def run(data, project, day, size):
    if day not in DAYS:
        raise ValueError("Unsupported study date")
    os.environ["SAR_RD_RESEARCH_ROOT"]=str(project)
    sys.path.insert(0,str(HERE.parent/"focused_identity_full_sea"))
    from measure_windows import Raster, inverse_bilinear, scan, common
    raw=Raster(data,day,True)
    vvdir=raw.aux if day in DAYS[:2] else project/"later_polar_transfer/private"/day/"vv"
    sea=scan.geometry(day)[6] if day in DAYS[:2] else common(day)[3]
    Affine, _, geometry_mask, box, *_=scan.geolibs()

    @lru_cache(maxsize=32)
    def pair(i):
        vh,valid=raw.native(i)
        vv=np.load(vvdir/f"{raw.ids[i]}.npy")
        assert vh.shape==vv.shape and np.isfinite(vv).all() and vv.min()>=0
        return vh,vv,valid&(vv>0)

    def sample(ys,xs):
        """Integer indices of 10 m pixels, returned as jointly supported rounded dB pairs."""
        ys=np.asarray(ys)+.5
        xs=np.asarray(xs)+.5
        bounds=raw.bounds
        nearby=np.flatnonzero((bounds[:,0]<=ys.max())&(bounds[:,1]>=ys.min())&
                              (bounds[:,2]<=xs.max())&(bounds[:,3]>=xs.min()))
        priority=np.zeros(len(xs),np.uint16)
        signals=np.full((len(xs),2),np.nan)
        lon,lat=raw.to_ll.transform(*(raw.aff*(xs,ys)))
        for i in nearby:
            yl,yh,xl,xh=bounds[i]
            ix=np.flatnonzero((ys>=yl)&(ys<=yh)&(xs>=xl)&(xs<=xh))
            if not len(ix):continue
            ry,cx=inverse_bilinear(raw.geos[i],lat[ix],lon[ix])
            within=(ry>=0)&(ry<511)&(cx>=0)&(cx<511)
            if not within.any():continue
            ry,cx,ix=ry[within],cx[within],ix[within]
            ir,ic=ry.astype(int),cx.astype(int)
            h,v,valid=pair(i)
            supported=valid[ir,ic]&valid[ir+1,ic]&valid[ir,ic+1]&valid[ir+1,ic+1]
            margin=(1+np.floor(64*np.minimum.reduce((ry,cx,511-ry,511-cx)))).astype("u2")
            accept=supported&(margin>priority[ix])
            if not accept.any():continue
            idx=ix[accept]
            priority[idx]=margin[accept]
            for k,band in enumerate((h,v)):
                amp=map_coordinates(band,(ry[accept],cx[accept]),order=1,prefilter=False)
                signals[idx,k]=np.rint(20*np.log10(amp))
        return priority,signals

    def parts(row,col):
        top,left=row-size//2,col-size//2
        for br in range(top//BLOCK,(top+size-1)//BLOCK+1):
            for bc in range(left//BLOCK,(left+size-1)//BLOCK+1):
                r=max(top,br*BLOCK); c=max(left,bc*BLOCK)
                h=min(top+size,(br+1)*BLOCK)-r; w=min(left+size,(bc+1)*BLOCK)-c
                yield ((br,bc),np.s_[r-br*BLOCK:r-br*BLOCK+h,c-bc*BLOCK:c-bc*BLOCK+w],
                       np.s_[r-top:r-top+h,c-left:c-left+w])

    with np.load(data/"dual_source_control"/f"{day}_calls.npz") as z:
        points=z["position"][:,1:].astype(int)
    requested={}
    for r,c in points:
        for key,where,_ in parts(r,c):
            if key not in requested:
                requested[key]=np.zeros((BLOCK,BLOCK),bool)
            requested[key][where]=True
    if day in DAYS[:2]:
        stage=scan.geometry(day)[0]
        existing_v=np.load(stage/"raw/VV_dB.npy",mmap_mode="r")
    else:
        codes=np.load(data/"dense_polar_channels"/day/"vv10.npy",mmap_mode="r")
    old_priority,old_h=raw.priority,raw.db
    verified=same_priority_pairs=0
    differences=[]
    pool={}
    oy=np.array([0,0,1,1]);ox=np.array([0,1,0,1])
    for num,((br,bc),need) in enumerate(sorted(requested.items())):
        yy,xx=np.where(need)
        top,left=br*BLOCK*2,bc*BLOCK*2
        ys=(2*yy[:,None]+oy+top).ravel()
        xs=(2*xx[:,None]+ox+left).ravel()
        boundary=box(*(raw.aff*(left,top+BLOCK*2)),*(raw.aff*(left+2*BLOCK,top)))
        section=sea.intersection(boundary)
        grid=np.full((len(ys),2),np.nan)
        if not section.is_empty:
            water=geometry_mask([section],(2*BLOCK,2*BLOCK),raw.aff*Affine.translation(left,top),invert=True)
            ocean=water[ys-top,xs-left]
            if ocean.any():
                y,x=ys[ocean],xs[ocean]
                level,vals=sample(y,x)
                grid[ocean]=vals
                if num%23==0:
                    inbounds=(y>=0)&(x>=0)&(y<old_h.shape[0])&(x<old_h.shape[1])
                    iy,ix,lev,db=y[inbounds],x[inbounds],level[inbounds],vals[inbounds]
                    earlier=old_priority[iy,ix]
                    if day in DAYS[:2]:
                        ov=existing_v[iy,ix];ok=(ov!=-32768)
                    else:
                        encoded=codes[iy,ix];ov=encoded.astype("f8")-2048;ok=encoded>0
                    ok&=(lev==earlier)&(lev>0)
                    if ok.any():
                        err=np.column_stack((old_h[iy,ix][ok],ov[ok]))-db[ok]
                        same_priority_pairs+=int(len(err))
                        verified+=int((err==0).all(1).sum())
                        differences.append(float(np.max(np.abs(err))))
        # Match the original contiguous 2x2 reduction and dB round-trip,
        # including ties between equal integer-dB pixel multisets.
        power=np.power(10.,grid.reshape(len(xx),4,2)/10)
        avg=10*np.log10(((power[:,0]+power[:,1])+(power[:,2]+power[:,3]))/4)
        block=np.full((BLOCK,BLOCK,2),np.nan,dtype="f8")
        block[yy,xx]=avg
        pool[(br,bc)]=block
        if num%500==0:print(day,"blocks",num,len(requested),flush=True)
    supported=np.zeros(len(points),bool)
    all_features=np.zeros((len(points),14))
    queue=[];idx=[]
    def flush():
        if queue:
            all_features[idx]=features(np.stack(queue))
            queue.clear();idx.clear()
    for i,(r,c) in enumerate(points):
        window=np.full((size,size,2),np.nan)
        for key,where,dest in parts(r,c):
            window[dest]=pool[key][where]
        if np.isfinite(window).all():
            supported[i]=True
            idx.append(i);queue.append(window.transpose(2,0,1))
            if len(queue)==128:flush()
    flush()
    cache=data/HERE.name
    tag="_physical" if size==8 else "_physical32"
    oldtag="_8" if size==8 else ""
    np.savez(cache/f"{day}_features{tag}.npz",features=all_features,supported=supported)
    with np.load(cache/f"{day}_features{oldtag}.npz") as z:
        both=z['supported']&supported
        errors=np.max(np.abs(z['features'][both]-all_features[both]),axis=1) if both.any() else []
        qa=dict(previous_eligible=int(z['supported'].sum()),previous_also_eligible=int(both.sum()),
                unchanged_feature_rows=int((np.asarray(errors)<1e-6).sum()))
    # Check a second, direct 8x8-window coordinate enumeration before any outcome labels.
    choose=np.flatnonzero(supported)
    check=choose[np.linspace(0,len(choose)-1,min(3,len(choose)),dtype=int)]
    for i in check:
        r,c=points[i]
        h=size//2
        y,x=np.mgrid[(r-h)*2:(r+h)*2,(c-h)*2:(c+h)*2]
        _,v=sample(y.ravel(),x.ravel())
        from reorder import power20
        direct=np.stack([power20(v[:,k].reshape(size*2,size*2).copy()) for k in range(2)])
        re=features(direct[None])
        assert np.allclose(re[0],all_features[i],rtol=0,atol=1e-7)
    report=dict(whole_candidate_count=len(points),supported=int(supported.sum()),
                ten_metre_pairs_at_sampled_common_priority=same_priority_pairs,
                pairs_exactly_reproduced=verified,maximum_common_absolute_db=max(differences,default=None),
                independent_full_windows_rechecked=len(check),**qa)
    (HERE/f"{tag[1:]}_{day}.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(day,report,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("project",type=Path)
    p.add_argument("days",nargs="+",choices=DAYS)
    p.add_argument("--size",type=int,choices=[8,32],default=8)
    args=p.parse_args()
    for d in args.days:
        run(args.data,args.project,d,args.size)
