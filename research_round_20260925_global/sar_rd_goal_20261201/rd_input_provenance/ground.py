"""Trace sampled admitted 20 m cells through all four ten-metre pixel winners and both polarized inputs."""
import argparse
import json
import os
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from scipy.ndimage import map_coordinates

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("SAR_RD_RESEARCH_ROOT",HERE.parent))
DAYS=("20200719","20200724","20200824","20200910")
sys.path.insert(0,str(HERE.parent/"focused_identity_full_sea"))
from measure_windows import Raster,inverse_bilinear,get,put,scan
sys.path.insert(0,str(HERE.parent/"dense_polar_channels"))
from grids import folder,bands,normalize


def vv_dir(day):
    return ROOT/("early_dual_inputs/private/extra" if day==DAYS[0] else "later_polar_transfer/private")/day/"vv"


def arrays(data,day,src):
    if day in DAYS[:2]:
        stage,_,official,_,_,_,sea,_,_=scan.geometry(day)
        vv=np.load(stage/"raw/VV_dB.npy",mmap_mode="r")
        phys=np.load(official/"VH_physical.npy",mmap_mode="r")
        focus=np.load(official/"VH_dB.npy",mmap_mode="r")
    else:
        from grid import common
        sea=common(day)[3]
        vv=np.load(data/"dense_polar_channels"/day/"vv10.npy",mmap_mode="r")
        phys=focus=None
    return vv,phys,focus,sea


def sample_ground(data,day):
    src=Raster(data,day)
    vv,phys,focus,sea=arrays(data,day,src)
    table=data/"dense_polar_channels"/day
    manifest=get(table/"grid.json")
    pts=[]
    checked=0
    numeric=np.zeros(2)
    closed_form=np.zeros(2)
    conf=[]
    Aff,_,geom_mask,box,*_=scan.geolibs()
    selected=set(np.linspace(0,len(manifest["files"])-1,5,dtype=int))
    for i,name in enumerate(manifest["files"]):
        with np.load(table/name) as z:
            r,c=z["offset"];sr,sc,h,w=z["core"]
            rr,cc=np.where(z["domain"][sr:sr+h,sc:sc+w])
            assert len(rr)
            take=np.linspace(0,len(rr)-1,min(7,len(rr)),dtype=int)
            pts.extend(zip(r+sr+rr[take],c+sc+cc[take]))
            if i not in selected:continue
            ah,aw=z["domain"].shape
            r1,c1=r+ah,c+aw
            cut=np.s_[2*r:2*r1,2*c:2*c1]
            av=src.db[cut]
            bv=vv[cut]
            if day in DAYS[:2]:
                usable=(src.priority[cut]!=0)&(phys[cut]!=0)&(av!=-32768)&(focus[cut]!=-32768)&(bv!=-32768)
            else:
                usable=(src.priority[cut]>0)&(bv>0)
                bv=bv.astype("i2")-2048
            patch=box(*(src.aff*(2*c,2*r1)),*(src.aff*(2*c1,2*r)))
            usable&=geom_mask([sea.intersection(patch)],usable.shape,src.aff*Aff.translation(2*c,2*r),invert=True)
            mask=usable.reshape(ah,2,aw,2).all(axis=(1,3))
            for k,(pol,v) in enumerate((("vh",av),("vv",bv))):
                db=bands(v,usable)
                norm,domain=normalize(db,mask)
                assert np.array_equal(domain,z["domain"])
                numeric[k]=max(numeric[k],np.max(np.abs(norm-z[pol])))
                assert numeric[k]==0
                # Segmented pixelwise calculation, independent of uniform_filter and packed array layout.
                ii,jj=np.where(domain)
                for n in np.linspace(0,len(ii)-1,min(41,len(ii)),dtype=int):
                    a,b=ii[n],jj[n]
                    around=np.s_[max(0,a-10):min(ah,a+11),max(0,b-10):min(aw,b+11)]
                    neighborhood=db[around][mask[around]]
                    y=10*np.log10(np.mean(10**(v[2*a:2*a+2,2*b:2*b+2].astype('f8')/10)))
                    assert abs(db[a,b]-y)<1e-10 and len(neighborhood)>=100
                    expected=np.clip((y-neighborhood.mean())/max(.5,neighborhood.std()),-6,6)
                    closed_form[k]=max(closed_form[k],abs(expected-z[pol][a,b]))
                if day not in DAYS[:2] and pol=="vh":
                    focus_db=np.load(folder(data,day)/"cells10.npy",mmap_mode="r")[cut][:,:,2]
                    conf.append(int((focus_db[usable]!=av[usable]).sum()))
            checked+=int(domain.sum())
    assert max(closed_form)<.01
    cells=np.asarray(pts,dtype=int)
    yy=(2*cells[:,0,None]+np.array([0,0,1,1])).ravel()
    xx=(2*cells[:,1,None]+np.array([0,1,0,1])).ravel()
    prior=src.priority[yy,xx]
    old_vh=src.db[yy,xx]
    old_vv=vv[yy,xx].astype("i2")-(2048 if day not in DAYS[:2] else 0)
    chosen=np.full(len(xx),-1,dtype=int)
    codes=np.zeros((len(xx),2),np.int16)
    lon,lat=src.to_ll.transform(*(src.aff*(xx+.5,yy+.5)))
    for no,(y0,y1,x0,x1) in enumerate(src.bounds):
        pick=np.flatnonzero((chosen<0)&(yy+.5>=y0)&(yy+.5<=y1)&(xx+.5>=x0)&(xx+.5<=x1))
        if not len(pick):continue
        y,x=inverse_bilinear(src.geos[no],lat[pick],lon[pick])
        good=(y>=0)&(y<511)&(x>=0)&(x<511)
        pick,y,x=pick[good],y[good],x[good]
        if not len(pick):continue
        vh,valid=src.native(no);iy,ix=y.astype(int),x.astype(int)
        good=valid[iy,ix]&valid[iy+1,ix]&valid[iy,ix+1]&valid[iy+1,ix+1]
        margin=(1+np.floor(64*np.minimum.reduce((y,x,511-y,511-x)))).astype("i2")
        good&=margin==prior[pick]
        pick,y,x=pick[good],y[good],x[good]
        if not len(pick):continue
        vva=np.load(vv_dir(day)/f"{src.ids[no]}.npy",allow_pickle=False)
        for k,band in enumerate((vh,vva)):
            values=map_coordinates(band,(y,x),order=1,prefilter=False)
            assert (values>0).all()
            codes[pick,k]=np.rint(20*np.log10(values)).astype("i2")
        chosen[pick]=no
    assert (chosen>=0).all() and np.array_equal(codes[:,0],old_vh) and np.array_equal(codes[:,1],old_vv)
    beams=set();keys=[]
    from xml.etree import ElementTree as ET
    for no in sorted(set(chosen)):
        key=src.ids[no]
        beam=ET.parse(src.obs/"native"/f"DB_OPENSAR_VD_{key}.xml").findtext("SARData/SLCSwath")
        if beam not in beams:
            keys.append(key);beams.add(beam)
            if len(keys)==2:break
    assert 1<=len(keys)<=2
    cache=data/HERE.name
    cache.mkdir(exist_ok=True,parents=True)
    put(cache/f"{day}_sample.json",keys)
    return dict(charts_registered=len(src.ids),both_channels_ground_shape=manifest["joint_core_cells"],
        full_read_blocks=len(selected),full_block_output_pixels_including_halo=checked,
        network_channel_order=["vh","vv"],sampled20m_ground_cells=len(cells),tested_10m_pixel_winners=len(chosen),
        distinct_contributing_native_chart_winners=len(set(chosen)),winner_10m_integer_dB_errors=[0,0],
        reconstructed20m_max_abs_error=numeric.tolist(),independent_manual_normalization_max_abs_error=closed_form.tolist(),
        sampled_later_10m_pixel_visits_whose_focused_and_rd_codes_differ=sum(conf) if conf else None,
        shortlisted_distinct_subswaths=len(beams),stored_10m_vh_dtype=str(src.db.dtype),stored_10m_vv_dtype=str(vv.dtype))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);a=p.parse_args()
    vals={}
    for d in DAYS:
        vals[d]=sample_ground(a.data,d)
        print(d,vals[d]["tested_10m_pixel_winners"],flush=True)
    put(HERE/"ground_checks.json",vals)
