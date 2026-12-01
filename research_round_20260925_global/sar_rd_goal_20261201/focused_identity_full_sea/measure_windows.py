"""Sample all fixed peak windows directly from unrounded native VH amplitude, on the source 5 m lattice."""
import argparse
from collections import Counter
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree as ET
import os
import sys
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.stats import rankdata

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("SAR_RD_RESEARCH_ROOT", HERE.parent))
sys.path.insert(0,str(HERE.parent/"dense_identity_heads"))
from identity_data import EARLY,LATER,SEEDS,scan,get,put
sys.path.insert(0,str(ROOT/"dense_later_replay"))
from grid import common,ChipGeometry,inverse_bilinear
from mosaic import sources
BLOCK=128
OFF=(np.arange(4)-1.5)*.5


def banks(data,day):
    out={}
    for name,suffix in (("full",""),("external","_sub")):
        if suffix and day in EARLY:continue
        with np.load(data/"dense_identity_heads"/f"{day}{suffix}_calls.npz") as z:
            calls=z["ordinary"]
        assert np.array_equal(calls[:,1:],calls[:,1:].astype("i8")) and (np.diff(calls[:,0])<=0).all()
        out[name]=calls
    return out


class Raster:
    def __init__(self,data,day,vh_only=False):
        self.day=day
        self.vh_only=vh_only
        if day in EARLY:
            stage,_,_,_,_,self.aff,_,to_utm,self.to_ll=scan.geometry(day)
            area,self.obs,self.aux=sources(day)
            self.db=np.load(stage/"raw/VH_dB.npy",mmap_mode="r")
            self.priority=np.load(stage/"support.npy",mmap_mode="r")
        else:
            area,_,_,_,self.aff,_,to_utm,self.to_ll=common(day)
            self.obs=area
            self.aux=ROOT/"later_paired_focus/private"/day
            cached=np.load(data/"dense_later_replay"/day/"cells10.npy",mmap_mode="r")
            self.db,self.priority=cached[:,:,1],cached[:,:,0]
        assert tuple(self.aff)[:2]==(10.,0.) and (self.aff.d,self.aff.e)==(0.,-10.)
        self.ids=sorted(get(area/"selection.json")["chart_ids"],key=int)
        size=get(self.obs/"native_shapes.json")
        self.geos=[]
        bounds=[]
        for ident in self.ids:
            root=ET.parse(self.obs/"native"/f"DB_OPENSAR_VD_{ident}.xml").getroot()
            geom=ChipGeometry.from_metadata(root,ROOT/"engineering_local/safe_annotations",size[ident])
            x,y=(~self.aff)*to_utm.transform(geom.longitudes,geom.latitudes)
            bounds.append((min(y)-2,max(y)+2,min(x)-2,max(x)+2))
            self.geos.append(geom)
        self.bounds=np.asarray(bounds)
        self.accessed=set()
        self.native_dtypes=set()

    @lru_cache(maxsize=30)
    def native(self,index):
        ident=self.ids[index];geo=self.geos[index]
        vh=np.load(self.obs/"images"/f"{ident}.npy",allow_pickle=False)
        assert vh.shape==(512,512) and vh.dtype.kind=="f" and np.isfinite(vh).all() and vh.min()>=0
        u,v=np.indices(vh.shape)
        mask=(vh>0)&geo.valid(geo.pulse(u),v)
        if not self.vh_only:
            aux=np.load(self.aux/f"{ident}.npy",allow_pickle=False)
            assert aux.shape==vh.shape
            mask&=aux>0
        self.accessed.add(ident);self.native_dtypes.add(str(vh.dtype))
        return vh,mask

    def sample(self,gy,gx,audit=False):
        """Arbitrary floating UTM-grid pixel-corner coordinates (10 m units); no rounding of VH."""
        shared_shape=gy.shape
        ys,xs=gy.ravel(),gx.ravel()
        bounds=self.bounds
        nearby=np.flatnonzero((bounds[:,0]<=ys.max())&(bounds[:,1]>=ys.min())&
                              (bounds[:,2]<=xs.max())&(bounds[:,3]>=xs.min()))
        priority=np.zeros(len(xs),np.uint16)
        signal=np.zeros(len(xs),np.float64)
        amplitude=np.zeros(len(xs),np.float32) if audit else None
        lon,lat=self.to_ll.transform(*(self.aff*(xs,ys)))
        for index in nearby:
            yl,yh,xl,xh=bounds[index]
            subset=np.flatnonzero((ys>=yl)&(ys<=yh)&(xs>=xl)&(xs<=xh))
            if not len(subset):continue
            geo=self.geos[index]
            ry,cx=inverse_bilinear(geo,lat[subset],lon[subset])
            inside=(ry>=0)&(ry<511)&(cx>=0)&(cx<511)
            if not inside.any():continue
            ry,cx,subset=ry[inside],cx[inside],subset[inside]
            iy,ix=ry.astype(int),cx.astype(int)
            vh,valid=self.native(index)
            supported=valid[iy,ix]&valid[iy+1,ix]&valid[iy,ix+1]&valid[iy+1,ix+1]
            margin=(1+np.floor(64*np.minimum.reduce((ry,cx,511-ry,511-cx)))).astype("u2")
            keep=supported&(margin>priority[subset])
            if not keep.any():continue
            idx=subset[keep]
            priority[idx]=margin[keep]
            iy,ix,ry,cx=iy[keep],ix[keep],ry[keep],cx[keep]
            dy,dx=ry-iy,cx-ix
            sampled=np.zeros(len(idx),np.float64)
            for yy,xx,w in ((iy,ix,(1-dy)*(1-dx)),(iy,ix+1,(1-dy)*dx),
                         (iy+1,ix,dy*(1-dx)),(iy+1,ix+1,dy*dx)):
                sampled+=vh[yy,xx].astype("f8")**2*w
            signal[idx]=sampled
            if audit:amplitude[idx]=map_coordinates(vh,(ry,cx),order=1,prefilter=False)
        signal[priority==0]=np.nan
        if audit:return priority,amplitude
        return signal.reshape(shared_shape)


def segments(row,col):
    r0,c0=row-15,col-15
    for br in range(r0//BLOCK,(r0+31)//BLOCK+1):
        for bc in range(c0//BLOCK,(c0+31)//BLOCK+1):
            r,c=max(r0,br*BLOCK),max(c0,bc*BLOCK)
            h,w=min(r0+32,(br+1)*BLOCK)-r,min(c0+32,(bc+1)*BLOCK)-c
            yield (br,bc),np.s_[r-br*BLOCK:r-br*BLOCK+h,c-bc*BLOCK:c-bc*BLOCK+w],np.s_[r-r0:r-r0+h,c-c0:c-c0+w]


def ranks(window):
    return ((rankdata(window,method="average").reshape(32,32)-.5)*2/1024-1).astype("f4")


def run(data,day,vh_only=False):
    cache=data/HERE.name
    cache.mkdir(parents=True,exist_ok=True)
    src=Raster(data,day,vh_only)
    suffix="_vh" if vh_only else ""
    numbers=banks(data,day)
    coords=np.unique(np.concatenate([a[:,1:].astype("i8") for a in numbers.values()]),axis=0)
    cells={}
    for r,c in coords:
        for k,block,_ in segments(r,c):
            if k not in cells:cells[k]=np.zeros((BLOCK,BLOCK),bool)
            cells[k][block]=True
    # Direct native-pixel/ground geometry check at actual inherited ten-metre pixel centres.
    choose=coords[np.linspace(0,len(coords)-1,min(401,len(coords)),dtype=int)]
    r,c=(choose*2).T
    pri,amp=src.sample(r+.5,c+.5,audit=True)
    old=np.asarray(src.priority[r,c])
    assert np.all(pri>=old) and np.all(pri>0)
    qdb=np.rint(20*np.log10(amp))
    qa_agree=int(((pri==old)&(qdb==src.db[r,c])).sum())
    if not vh_only: assert qa_agree==len(choose)
    if vh_only: assert qa_agree>=.98*len(choose)
    pool={}
    ny=OFF[:,None]+np.zeros((4,4))
    nx=OFF[None,:]+np.zeros((4,4))
    count=0;usable=0
    for n,(key,need) in enumerate(sorted(cells.items())):
        a,b=np.where(need)
        gy=2*(a+key[0]*BLOCK);gx=2*(b+key[1]*BLOCK)
        val=src.sample(gy[:,None]+ny.reshape(1,16),gx[:,None]+nx.reshape(1,16))
        out=np.full(need.shape,np.nan,dtype="f8")
        out[a,b]=val.mean(1)
        pool[key]=out
        count+=len(a);usable+=int(np.isfinite(out[a,b]).sum())
        if (n+1)%120==0:print(day,n+1,len(cells),flush=True)
    output=np.zeros((len(coords),32,32),dtype="f4")
    valid=np.zeros(len(coords),bool)
    periods=np.zeros(len(coords),"u2")
    for i,(row,col) in enumerate(coords):
        window=np.full((32,32),np.nan)
        for k,block,patch in segments(row,col):
            window[patch]=pool[k][block]
        periods[i]=np.isfinite(window).sum()
        if periods[i]==1024:
            assert window.min()>0
            valid[i]=True
            output[i]=ranks(window)
    # Cross-check the block lookup with a distinct window-centred ordering of all samples.
    offsets=(np.arange(128)-63.5)*.5
    qa=0
    available=np.flatnonzero(valid)
    targets=available[np.linspace(0,len(available)-1,min(7,len(available)),dtype=int)]
    if not len(targets):targets=np.linspace(0,len(coords)-1,min(7,len(coords)),dtype=int)
    for i in targets:
        row,col=coords[i]
        gx,gy=np.meshgrid(2*col+1+offsets,2*row+1+offsets)
        direct=src.sample(gy,gx).reshape(32,4,32,4).mean(axis=(1,3))
        assert np.isfinite(direct).sum()==periods[i]
        if valid[i]:assert np.array_equal(ranks(direct),output[i])
        qa+=1
    np.savez_compressed(cache/f"{day}{suffix}_rank.npz",coords=coords,valid=valid,rank=output[valid],pooled_cells=periods)
    index={tuple(c):i for i,c in enumerate(coords)}
    admission={}
    for name,calls in numbers.items():
        ix=np.array([index[tuple(c)] for c in calls[:,1:]])
        admission[name]=dict(candidates=len(ix),complete_windows=int(valid[ix].sum()),fallback=int((~valid[ix]).sum()),
            supported_20m_pooled_cell_count_percentiles=np.percentile(periods[ix],[0,25,50,75,100]).tolist())
    put(HERE/f"windows_{day}{suffix}.json",dict(banks=admission,unique_centers=len(coords),combined_coarse_cells_needed=count,
        cells_with_all_sixteen_5m_samples=usable,registered_charts=len(src.ids),charts_decoded=len(src.accessed),
        native_VH_dtype=sorted(src.native_dtypes),direct_squares_and_ranks_rechecked=qa,
        independently_selected_10m_centres_with_exact_geometry_and_amplitude_codes=qa_agree,grid_check_sample_size=len(choose),
        per_band_admission="vh_and_geometry" if vh_only else "vh_auxiliary_and_geometry",
        cell_corner_offset_m=10.,sample_spacing_m=5.,first_to_last_sample_distance_m=635.))
    print(day,admission,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);p.add_argument("day",choices=(*EARLY,*LATER))
    p.add_argument("--vh-only",action="store_true")
    a=p.parse_args();run(a.data,a.day,a.vh_only)
