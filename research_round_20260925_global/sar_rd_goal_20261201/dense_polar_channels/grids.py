"""Recover co-acquired VV at the original VH winner and build aligned 20 m power grids."""
import argparse
import os
from collections import Counter
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
from scipy.ndimage import map_coordinates

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("SAR_RD_RESEARCH_ROOT", HERE.parent)).resolve()
sys.path.insert(0,str(ROOT/"multidate_dense_control"))
from experiment import EARLY,LATER,folder,get,put,scan
sys.path.insert(0,str(ROOT/"dense_later_replay"))
from grid import common,inverse_bilinear,ChipGeometry
from dense import normalize


def build_vv(data,day):
    obs,_,_,_,grid,dims,forward,to_ll=common(day)
    old=np.load(folder(data,day)/"cells10.npy",mmap_mode="r")
    cache=data/HERE.name/day
    dest=np.lib.format.open_memmap(cache/"vv10.npy",mode="w+",shape=tuple(dims),dtype="i2")
    assert old.shape==(*dims,3)
    # 0 is untouched, -1 records the original selected chart without VV, and positive is dB+2048.
    vvfolder=ROOT/"later_polar_transfer/private"/day/"vv"
    dims_native=get(obs/"native_shapes.json")
    ids=sorted(get(obs/"selection.json")["chart_ids"],key=int)
    assert set(ids)=={f.stem for f in vvfolder.glob("*.npy")}
    visits=0
    maximum_db_error=0
    uu,ww=np.indices((512,512))
    for key in ids:
        head=ET.parse(obs/"native"/f"DB_OPENSAR_VD_{key}.xml").getroot()
        geo=ChipGeometry.from_metadata(head,ROOT/"engineering_local/safe_annotations",dims_native[key])
        vh=np.load(obs/"images"/(key+".npy"))
        vv=np.load(vvfolder/(key+".npy"))
        foc=np.abs(np.load(ROOT/"later_paired_focus/private"/day/(key+".npy")))
        assert vh.shape==vv.shape==foc.shape==(512,512) and np.isfinite(vv).all() and vv.min()>=0
        valid=geo.valid(geo.pulse(uu),ww)&(vh>0)&(foc>0)
        if not valid.any():continue
        xx,yy=(~grid)*forward.transform(geo.longitudes,geo.latitudes)
        top=max(0,int(np.floor(yy.min()))-2);bottom=min(dims[0],int(np.ceil(yy.max()))+3)
        left=max(0,int(np.floor(xx.min()))-2);right=min(dims[1],int(np.ceil(xx.max()))+3)
        if top>=bottom or left>=right:continue
        ys,xs=np.mgrid[top:bottom,left:right]
        lon,lat=to_ll.transform(*(grid*(xs+.5,ys+.5)))
        row,col=inverse_bilinear(geo,lat,lon)
        iy,ix=np.clip(row.astype(int),0,510),np.clip(col.astype(int),0,510)
        ok=(row>=0)&(row<511)&(col>=0)&(col<511)&valid[iy,ix]&valid[iy+1,ix]&valid[iy,ix+1]&valid[iy+1,ix+1]
        if not ok.any():continue
        y,x,r,c=ys[ok],xs[ok],row[ok],col[ok]
        margin=(1+np.floor(64*np.minimum.reduce((r,c,511-r,511-c)))).astype("i2")
        chosen=(old[y,x,0]==margin)&(dest[y,x]==0)
        y,x,r,c=y[chosen],x[chosen],r[chosen],c[chosen]
        if not len(r):continue
        v=map_coordinates(vh,(r,c),order=1,prefilter=False)
        expected=np.rint(20*np.log10(v)).astype("i2")
        maximum_db_error=max(maximum_db_error,int(np.max(np.abs(expected-old[y,x,1]))))
        assert maximum_db_error==0
        visits+=len(y)
        dest[y,x]=-1
        ir,ic=r.astype(int),c.astype(int)
        joint=(vv[ir,ic]>0)&(vv[ir+1,ic]>0)&(vv[ir,ic+1]>0)&(vv[ir+1,ic+1]>0)
        if joint.any():
            v=map_coordinates(vv,(r[joint],c[joint]),order=1,prefilter=False)
            codes=2048+np.rint(20*np.log10(v)).astype("i2")
            assert (codes>0).all()
            dest[y[joint],x[joint]]=codes
    dest.flush()
    missing=0
    for start in range(0,dims[0],160):
        sl=slice(start,start+160)
        assert np.array_equal(old[sl,:,0]>0,dest[sl]!=0)
        missing+=int((dest[sl]==-1).sum())
    return dict(charts=len(ids),old_selected_10m_pixels=visits,selected_without_joint_vv=missing,
                maximum_original_vh_reconstruction_error_integer_db=maximum_db_error)


def bands(db,valid):
    rr,cc=valid.shape[0]//2,valid.shape[1]//2
    power=np.power(10.,np.where(valid,db,0).astype("f8")/10)
    return 10*np.log10(np.maximum(power.reshape(rr,2,cc,2).mean((1,3)),1e-20))


def prepare(data,day):
    Affine,_,geometry_mask,box,*_=scan.geolibs()
    cache=data/HERE.name/day
    cache.mkdir(parents=True,exist_ok=True)
    base=folder(data,day)
    prior=get(base/"grid.json")
    counts=Counter()
    if day in EARLY:
        stage,_,official,_,_,grid,sea,_,_=scan.geometry(day)
        vh=np.load(stage/"raw/VH_dB.npy",mmap_mode="r")
        vv=np.load(stage/"raw/VV_dB.npy",mmap_mode="r")
        sup=np.load(stage/"support.npy",mmap_mode="r");phys=np.load(official/"VH_physical.npy",mmap_mode="r")
        focused=np.load(official/"VH_dB.npy",mmap_mode="r")
        dimensions=vh.shape
        native={"source":"paired_10m_mosaic"}
    else:
        _,_,_,sea,grid,dimensions,_,_=common(day)
        native=build_vv(data,day)
        source=np.load(base/"cells10.npy",mmap_mode="r")
        vv=np.load(cache/"vv10.npy",mmap_mode="r")
    # Global field changes only eligible core cells. NaN means the source tile's own halo value is used.
    global_shift=np.lib.format.open_memmap(cache/"shift20.npy",mode="w+",dtype="f4",shape=(dimensions[0]//2,dimensions[1]//2))
    global_shift[:]=np.nan
    moves=Counter()
    names=[]
    for name in prior["files"]:
        with np.load(base/name) as z:
            r0,c0=z["offset"];sr,sc,h,w=z["core"];rr,cc=z["domain"].shape
            r1,c1=r0+rr,c0+cc
            cut=np.s_[2*r0:2*r1,2*c0:2*c1]
            bounds=box(*(grid*(c0*2,r1*2)),*(grid*(c1*2,r0*2)))
            if day in EARLY:
                a,b=vh[cut],vv[cut]
                valid=(sup[cut]!=0)&(phys[cut]!=0)&(a!=-32768)&(focused[cut]!=-32768)
                joint=(b!=-32768)&np.isfinite(b)
            else:
                a=source[cut][:,:,1]
                b=vv[cut].astype("i2")-2048
                valid=source[cut][:,:,0]>0
                joint=vv[cut]>0
            valid&=geometry_mask([sea.intersection(bounds)],valid.shape,grid*Affine.translation(2*c0,2*r0),invert=True)
            same_coverage=np.all(~valid|joint)
            valid&=joint
            common_valid=valid.reshape(rr,2,cc,2).all((1,3))
            dbvh,dbvv=bands(a,valid),bands(b,valid)
            zh,mask=normalize(dbvh,common_valid)
            zv,m2=normalize(dbvv,common_valid)
            zr,m3=normalize(dbvv-dbvh,common_valid)
            assert np.array_equal(mask,m2) and np.array_equal(mask,m3) and not (mask&~z["domain"]).any()
            if same_coverage:
                assert np.array_equal(zh,z["rd"]) and np.array_equal(mask,z["domain"])
            counts["identically_replayed_vh_tiles"]+=int(same_coverage)
            core=np.s_[sr:sr+h,sc:sc+w]
            top,left=r0+sr,c0+sc
            m=mask[core]
            counts["original_core_cells"]+=int(z["domain"][core].sum())
            counts["joint_core_cells"]+=int(m.sum())
            if not m.any():continue
            names.append(name)
            sh=zv[core].copy()
            for row,line in enumerate(m):
                edges=np.flatnonzero(np.diff(np.r_[False,line,False].astype("i1"))).reshape(-1,2)
                for low,high in edges:
                    length=high-low
                    shift=min(128,length//2)
                    v=sh[row,low:high].copy()
                    sh[row,low:high]=np.roll(v,shift)
                    moves[shift]+=int(length-shift)
                    if shift:moves[length-shift]+=int(shift)
            view=global_shift[top:top+h,left:left+w]
            view[m]=sh[m]
            np.savez(cache/name,vh=zh,vv=zv,ratio=zr,domain=mask,core=[sr,sc,h,w],offset=[r0,c0])
    global_shift.flush()
    for name in names:
        with np.load(cache/name) as z:
            r,c=z["offset"];h,w=z["domain"].shape
            field=np.array(global_shift[r:r+h,c:c+w])
            shuffle=np.where(np.isfinite(field),field,z["vv"])
            # Store the shuffled normalized field separately to avoid copying three large arrays.
            np.save(cache/(name[:-4]+"_shuffle.npy"),shuffle)
    total=sum(moves.values())
    assert total==counts["joint_core_cells"] and counts["original_core_cells"]==prior["cells"]
    locations=np.arange(max(moves)+1)
    cum=np.cumsum([moves[k] for k in locations])
    percentiles=[int(locations[np.searchsorted(cum,frac*total)]) for frac in (.05,.50,.95)]
    report=dict(day=day,source=native,**dict(counts),registered_tiles=len(prior["files"]),joint_tiles=len(names),
                area_km2=total*.0004,original_supported_area_km2=prior["area_km2"],
                original_sea_area_km2=prior.get("original_km2",prior.get("original_area_km2")),
                shuffle_unchanged_cells=moves[0],shuffle_euclidean_cell_distance_p05_p50_p95=percentiles)
    put(cache/"grid.json",dict(**report,files=names))
    put(HERE/f"grid_{day}.json",report)
    print(day,report,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("day",choices=(*EARLY,*LATER));p.add_argument("data",type=Path)
    x=p.parse_args();prepare(x.data,x.day)
