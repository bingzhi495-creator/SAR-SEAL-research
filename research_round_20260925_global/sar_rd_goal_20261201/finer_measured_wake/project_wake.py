"""Quarter-cell sampling of three preregistered April 2024 wake crops. No broadcast or heading input."""
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import struct
import sys
from zipfile import ZipFile
import zlib

import numpy as np
import requests
from scipy.interpolate import LinearNDInterpolator,RegularGridInterpolator
import shapely
from shapely.geometry import Polygon,box
from shapely.ops import transform,unary_union
import tifffile

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("SAR_RD_RESEARCH_ROOT","E:/SAR/seal/research_notes/sar_rd_goal_20261201"))
DATA=HERE.parents[1]/HERE.name/"private"
AUTHOR=HERE.parents[1]/"channel_independent_sources"
sys.path.insert(0,str(ROOT/"ueikap_signal_coverage"))
import evaluate as native
sys.path.insert(0,str(ROOT/"ueikap_wake_visibility"))
from measure import load_observations
from acquire import BUCKET
from pyproj import Transformer

UTM=Transformer.from_crs(4326,32633,always_xy=True)
ECEF=Transformer.from_crs(4979,4978,always_xy=True)
QUARTERS=((-1,-1),(-1,1),(1,-1),(1,1))


def chips():
    directory=(AUTHOR/"UEIKAP_SAR.central").read_bytes()
    n=directory.count(b"PK\x01\x02")
    end=struct.pack("<4s4H2IH",b"PK\x05\x06",0,0,n,n,len(directory),0,0)
    tables=defaultdict(dict)
    with ZipFile(BytesIO(directory+end)) as z:
        for item in z.infolist():
            if item.filename.startswith("__MACOSX/") or item.is_dir():continue
            kind=next((key for key in ("images_tifs","labels_jsons") if f"/{key}/" in item.filename),None)
            if kind is None:continue
            m=re.search(r"(S1[ABC])_(\d{8}T\d{6})_TC_?sub(\d+)_crop(\d+)",Path(item.filename).name,re.I)
            if m is None or m.group(2) not in native.SELECTED:continue
            key=m.groups()
            assert kind not in tables[key]
            tables[key][kind]=item
    def read(item):
        q=AUTHOR/("UEIKAP_SAR_"+sha256(item.filename.encode()).hexdigest()[:24]+".member")
        value=q.read_bytes()
        assert len(value)==item.file_size and zlib.crc32(value)==item.CRC
        return value
    assert len(tables)==20
    pool=[]
    for key,item in tables.items():
        with tifffile.TiffFile(BytesIO(read(item["images_tifs"]))) as tf:
            page=tf.pages[0];dx,dy,_=page.tags[33550].value
            c,r,_,x,y,_=page.tags[33922].value
            assert c==r==0 and page.shape==(512,512,3)
        ann=json.loads(read(item["labels_jsons"]))
        assert [f["name"] for f in ann["categories"]]==["wake"]
        polygons=[]
        for entry in ann["annotations"]:
            for ring in entry["segmentation"]:
                cc,rr=np.array(ring).reshape(-1,2).T
                value=shapely.make_valid(Polygon(np.c_[x+dx*cc,y-dy*rr]))
                polygons.append(transform(UTM.transform,shapely.segmentize(value,.001)))
        frame=transform(UTM.transform,shapely.segmentize(box(x,y-512*dy,x+512*dx,y),.002))
        pool.append(dict(date=key[1],grid=(x,y,dx,dy),frame=frame,area=unary_union(polygons).area,observations=[]))
    # Select previously reported geometric articles by their existing anonymous area checks, without loading point-related records.
    old=json.loads((ROOT/"ueikap_wake_visibility/results.json").read_bytes())
    targets=[k["first"]["wake_area_original_m2"] for k in old["results"]]
    chosen=[]
    for expected in sorted(targets):
        item,=[v for v in pool if abs(expected-v["area"])<.01]
        chosen.append(item)
    assert len(chosen)==3
    load_observations(chosen)
    return chosen


class Official:
    def __init__(self,date):
        filename,=native.PRIVATE.glob("S1A_IW_GRDH_1SDV_"+date+"_*.xml")
        self.parent=filename.stem
        from xml.etree import ElementTree as ET
        self.xml=ET.parse(filename);root=self.xml
        assert root.findtext("adsHeader/polarisation")=="VH" and root.findtext("adsHeader/productType")=="GRD"
        self.url=BUCKET+"GRD/2024/4/3/IW/DV/"+self.parent+"/measurement/iw-vh.tiff"
        self.hits=set()
        with tifffile.TiffFile(BytesIO(self.read(0,1048576))) as fh:
            p=fh.pages[0]
            assert (p.tilelength,p.tilewidth,int(p.compression),p.predictor)==(1024,1024,8,1)
            assert p.dtype==np.uint16
            self.dim=p.shape;self.offsets=p.dataoffsets;self.sizes=p.databytecounts
        assert self.dim==tuple(int(root.findtext(".//"+k)) for k in ("numberOfLines","numberOfSamples"))
        nodes=root.findall(".//geolocationGridPoint")
        rc=np.array([(int(v.findtext("line")),int(v.findtext("pixel"))) for v in nodes])
        llhs=np.array([[float(v.findtext(k)) for k in ("longitude","latitude","height","slantRangeTime")] for v in nodes])
        self.axis=np.unique(rc[:,0]),np.unique(rc[:,1])
        lattice=llhs[np.lexsort((rc[:,1],rc[:,0]))].reshape(*(len(t) for t in self.axis),4)
        self.forward=RegularGridInterpolator(self.axis,lattice,bounds_error=False,fill_value=None)
        self.inverse=LinearNDInterpolator(llhs[:,:2],rc)
        self.ncol=(self.dim[1]+1023)//1024
        self.spacing=[float(root.findtext(".//"+k)) for k in ("azimuthPixelSpacing","rangePixelSpacing")]

    def read(self,pos,size):
        name=f"{self.parent}_grd_bytes_{pos}_{size}.bin"
        orig=native.PRIVATE/name;local=DATA/"grd"/name
        if orig.is_file(): raw=orig.read_bytes()
        elif local.is_file(): raw=local.read_bytes()
        else:
            r=requests.get(self.url+f"?wake_tile={pos}",headers={"Range":f"bytes={pos}-{pos+size-1}","Accept-Encoding":"identity"},timeout=(15,75))
            r.raise_for_status()
            assert r.status_code==206 and r.headers["Content-Range"].startswith(f"bytes {pos}-{pos+size-1}/")
            raw=r.content;assert len(raw)==size
            local.parent.mkdir(exist_ok=True,parents=True)
            tmp=local.with_suffix(".part");tmp.write_bytes(raw);tmp.replace(local)
        assert len(raw)==size
        return raw

    @lru_cache(maxsize=48)
    def tile(self,i):
        value=zlib.decompress(self.read(self.offsets[i],self.sizes[i]))
        a=np.frombuffer(value,"<u2").reshape(1024,1024);self.hits.add(i)
        return a

    def values(self,r,c):
        which=(r//1024)*self.ncol+c//1024
        out=np.zeros(len(r))
        for key in np.unique(which):
            use=which==key
            out[use]=self.tile(int(key))[r[use]%1024,c[use]%1024]
        return out

    def sample(self,ll):
        guess=self.inverse(ll)
        good=np.isfinite(guess).all(axis=1)
        rc=guess[good].copy()
        # Solve the official bilinear tie grid, eliminating scattered linear inverse residuals.
        for _ in range(3):
            p=self.forward(rc)[:,:2]
            jr=(self.forward(rc+[.01,0])[:,:2]-p)/.01
            jc=(self.forward(rc+[0,.01])[:,:2]-p)/.01
            jac=np.stack((jr,jc),axis=-1)
            rc+=np.linalg.solve(jac,(ll[good]-p)[...,None])[...,0]
        fields=self.forward(rc)
        err=float(np.max(np.linalg.norm(ll[good]-fields[:,:2],axis=1))) if len(rc) else None
        assert err is None or err<1e-8
        good_ids=np.flatnonzero(good);rr,cc=np.floor(rc).astype(int).T
        inside=(rr>=0)&(cc>=0)&(rr+1<self.dim[0])&(cc+1<self.dim[1])
        ids=good_ids[inside];fr,fc=(rc-np.floor(rc))[inside].T
        focused=np.full(len(ll),np.nan);height=focused.copy();slant=focused.copy()
        height[good_ids]=fields[:,2];slant[good_ids]=fields[:,3]*native.C/2
        total=np.zeros(len(ids));valid=np.ones(len(ids),bool)
        for ir,wr in ((0,1-fr),(1,fr)):
            for ic,wc in ((0,1-fc),(1,fc)):
                amplitude=self.values(rr[inside]+ir,cc[inside]+ic)
                valid&=amplitude>0
                total+=wr*wc*amplitude**2
        focused[ids[valid]]=total[valid]
        return focused,height,slant,err


def spectral(xyz,record,rule,carrier,orbit):
    times=record["t"];delay=record["rank_swst"];power=record["power"]
    tx=orbit(times-delay);vt=orbit(times-delay,1);rx=orbit(times);vr=orbit(times,1)
    nwin,nfreq,nr=power.shape
    assert (nwin,nfreq,nr)==(85,64,rule["n"])
    out=np.full((4,len(xyz)),np.nan);support=np.zeros(len(xyz),int)
    for start in range(0,len(xyz),256):
        points=xyz[start:start+256,None,:]
        a=tx-points;ra=np.linalg.norm(a,axis=2)
        b=rx+vr*(2*ra/native.C-delay)[...,None]-points;rb=np.linalg.norm(b,axis=2)
        col=((ra+rb)/native.C-rule["origins"]["physical_nominal"])*rule["fs"]
        rate=np.einsum("nwj,wj->nw",a,vt)/ra+np.einsum("nwj,wj->nw",b,vr)/rb
        freq=32-(carrier/native.C)*rate*record["pri"]*64
        il=np.floor(col).astype(int);valid=(il>=0)&(il<nr-1);cr=col-il
        il=np.clip(il,0,nr-2)
        jf=np.floor(freq).astype(int);cf=freq-jf
        w=np.arange(85)
        def read(bins):
            left=power[w,bins,il];right=power[w,bins,il+1]
            valid[:]&=np.isfinite(left)&np.isfinite(right)&(left>=0)&(right>=0)
            return left*(1-cr)+right*cr
        def select(shift):
            return (1-cf)*read((jf+shift)%64)+cf*read((jf+1+shift)%64)
        correct=select(0);other=select(32);nyquist=read(0);edges=.5*(nyquist+read(63))
        count=valid.sum(axis=1)
        vals=np.stack([correct,other,nyquist,edges])
        out[:,start:start+len(points)]=np.where(valid,vals,0).sum(axis=2)/np.maximum(count,1)
        support[start:start+len(points)]=count
    return out,support


def generate(number,chip,radar,orbit):
    official=Official(chip["date"])
    lon0,lat0,dx,dy=chip["grid"]
    rr,cc=np.meshgrid(np.arange(2,512,4),np.arange(2,512,4),indexing="ij")
    make_ll=lambda dr,dc: np.column_stack(((lon0+(cc+dc)*dx).ravel(),(lat0-(rr+dr)*dy).ravel()))
    center=make_ll(0,0);xy=np.stack(UTM.transform(*center.T),axis=1)
    sub=np.stack([make_ll(r,c) for r,c in QUARTERS])
    grid_points=np.stack(UTM.transform(*np.moveaxis(sub,-1,0)),axis=-1)
    channels=[];heights=[];slants=[];errors=[]
    for ll in sub:
        part,h,s,err=official.sample(ll)
        channels.append(part);heights.append(h);slants.append(s);errors.append(err)
    channels=np.array(channels);heights=np.array(heights);slants=np.array(slants)
    valid=np.all(np.isfinite(channels)&(channels>0)&np.isfinite(heights)&np.isfinite(slants),axis=0)
    xyz=np.stack(ECEF.transform(sub[...,0],sub[...,1],heights),axis=-1)
    chosen=np.full(len(center),-1,int);windows=np.zeros(len(center),int)
    result=np.full((4,len(center)),np.nan);overlap=0;group_count={}
    old=defaultdict(list)
    for group,polys,_ in chip["observations"]:old[group].extend(polys)
    for group in sorted(old):
        record=radar[group]
        coverage=unary_union(old[group]);shapely.prepare(coverage)
        keep=valid.copy()
        for ll,ground in zip(sub,grid_points):
            keep&=shapely.intersects_xy(coverage,*ground.T)&shapely.intersects_xy(record["foot"],*ll.T)
        overlap+=int(np.sum(keep&(chosen>=0)))
        selected=np.flatnonzero(keep&(chosen<0))
        if not len(selected):continue
        rule=native.prescription(group,official.xml,record["packets"])
        carrier=float(official.xml.findtext(".//radarFrequency"))
        arr,ns=spectral(xyz[:,selected].reshape(-1,3),record,rule,carrier,orbit)
        ns=ns.reshape(4,-1);arr=arr.reshape(4,4,-1).mean(axis=1)
        good=(ns==85).all(axis=0)&(arr>0).all(axis=0)&np.isfinite(arr).all(axis=0)
        ix=selected[good];chosen[ix]=group;windows[ix]=ns[:,good].min(axis=0)
        result[:,ix]=arr[:,good];group_count[str(group)]=len(ix)
    mask=chosen>=0
    assert mask.any() and np.all(windows[mask]==85)
    ok_slant=np.isfinite(slants).all(axis=0)
    surface=np.full(len(center),np.nan);surface[ok_slant]=slants[:,ok_slant].mean(axis=0)
    f=channels.mean(axis=0);f[~mask]=np.nan
    shaped=lambda v:v.reshape(128,128)
    values=dict(xy=xy.reshape(128,128,2),mask=shaped(mask),focused=shaped(f),slant_range_m=shaped(surface),
                burst_index=shaped(chosen).astype("i2"),support_windows=shaped(windows).astype("u1"))
    for item,line in zip(("rd","halfshift","nyquist","edge"),result):
        values[item]=shaped(line)
    dest=DATA/f"{number}.npz"
    tmp=dest.with_suffix(".tmp.npz");np.savez_compressed(tmp,**values);tmp.replace(dest)
    # Independent source Fourier computation involving all bins (including the fixed edge bins).
    checks=[]
    for group in sorted(set(chosen[mask])):
        power=radar[group]["power"]
        x=np.load(ROOT/"denmark_iw3_repeat/private"/str(group)/"native_rc.npy",mmap_mode="r")
        cols=np.array([1287,5021,8989,16613])
        for w in [5,39,77]:
            t=np.hanning(64);z=np.asarray(x[16*w:16*w+64])[:,cols]
            ff=np.fft.fftshift(np.fft.fft(z*t[:,None],axis=0),axes=0)
            ref=abs(ff)**2/np.dot(t,t)
            actual=np.asarray(power[w])[:,cols]
            checks.append(float(np.max(abs(actual-ref))/np.max(ref)))
    assert max(checks)<1e-5
    lon_step=np.linalg.norm(np.diff(values["xy"],axis=1),axis=2)
    lat_step=np.linalg.norm(np.diff(values["xy"],axis=0),axis=2)
    return dict(crop=number,original_wake_area_utm_m2=chip["area"],common_cells=int(mask.sum()),
                overlap_candidate_cells_skipped=overlap,groups_kept=group_count,
                original_grd_product_suffix=official.parent[-4:],official_grd_shape=list(official.dim),
                native_grd_pixel_spacing_m=official.spacing,official_grd_full_resolution_tiles_read=len(official.hits),
                official_tie_inverse_forward_max_error_degrees=max(e for e in errors if e is not None),
                slant_range_plane_finite_cells=int(ok_slant.sum()),
                image_lattice_column_step_m_minmax=[float(lon_step.min()),float(lon_step.max())],
                image_lattice_row_step_m_minmax=[float(lat_step.min()),float(lat_step.max())],
                independent_native_spectral_bins=len(checks)*64*len(cols),independent_spectral_max_error_relative_to_peak=max(checks))


def mapped_sample_check(chosen,radar,orbit):
    """Evaluate discrete Fourier sums from the two native columns behind each proof sample."""
    channels=("rd","halfshift","nyquist","edge")
    maxerr={k:0. for k in ("focused",*channels)}
    checked=0
    for number,chip in enumerate(chosen,1):
        lon0,lat0,dx,dy=chip["grid"];official=Official(chip["date"])
        with np.load(DATA/f"{number}.npz",allow_pickle=False) as z:
            for row,col in ((16,30),(65,63),(114,101)):
                assert z["mask"][row,col]
                group=int(z["burst_index"][row,col]);record=radar[group];times=record["t"]
                raw=np.load(ROOT/"denmark_iw3_repeat/private"/str(group)/"native_rc.npy",mmap_mode="r")
                rule=native.prescription(group,official.xml,record["packets"])
                carrier=float(official.xml.findtext(".//radarFrequency"))
                ll=np.array([(lon0+(4*col+2+dc)*dx,lat0-(4*row+2+dr)*dy) for dr,dc in QUARTERS])
                fd,heights,_,_=official.sample(ll)
                maxerr["focused"]=max(maxerr["focused"],abs(fd.mean()/z["focused"][row,col]-1))
                coords=np.stack(ECEF.transform(*ll.T,heights),axis=1)
                sums=[]
                taper=np.hanning(64);n=np.arange(64);norm=taper@taper
                w=np.arange(85)
                for point in coords:
                    delay=record["rank_swst"]
                    tv,rv=orbit(times-delay,1),orbit(times,1)
                    inc=orbit(times-delay)-point
                    d1=np.linalg.norm(inc,axis=1)
                    out=orbit(times)-point+rv*((2*d1/native.C)-delay)[:,None]
                    d2=np.linalg.norm(out,axis=1)
                    sl=(d1+d2)/native.C
                    col_float=(sl-rule["origins"]["physical_nominal"])*rule["fs"]
                    lo=np.floor(col_float).astype(int);bx=col_float-lo
                    freq=-(np.sum(inc*tv,axis=1)/d1+np.sum(out*rv,axis=1)/d2)*carrier/native.C
                    fi=freq*record["pri"]*64+32;j=np.floor(fi).astype(int);v=fi-j
                    lines=w[:,None]*16+n
                    left=raw[lines,lo[:,None]].astype(complex);right=raw[lines,(lo+1)[:,None]].astype(complex)
                    def direct(bin_index):
                        k=np.broadcast_to(bin_index,(85,))
                        ph=taper*np.exp((-2j*np.pi/64)*((k-32)%64)[:,None]*n)
                        a=abs((ph*left).sum(axis=1))**2/norm
                        b=abs((ph*right).sum(axis=1))**2/norm
                        return (1-bx)*a+bx*b
                    physical=(1-v)*direct(j)+v*direct(j+1)
                    shifted=(1-v)*direct(j+32)+v*direct(j+33)
                    e0=direct(0)
                    sums.append([s.mean() for s in (physical,shifted,e0,.5*(e0+direct(63)))])
                expected=np.mean(sums,axis=0)
                for key,value in zip(channels,expected):
                    maxerr[key]=max(maxerr[key],float(abs(value/z[key][row,col]-1)))
                checked+=1
    assert max(maxerr.values())<2e-5
    return dict(ground_cells=checked,subpoints=4*checked,local_spectra=85*4*checked,
                selected_by="Three predetermined interior index pairs per anonymous crop; all four source quadrature locations.",
                independent="Direct complex exponential sums of raw range-compressed samples, explicit native adjacent range columns. Re-read the corresponding source GRD tile pixels for focused.",
                maximum_relative_error_by_channel=maxerr)


def main():
    DATA.mkdir(exist_ok=True,parents=True)
    chosen=chips()
    radar,qa=native.radar_data();orbit=native.precise_orbit()
    out=[]
    for n,chip in enumerate(chosen,1):
        out.append(generate(n,chip,radar,orbit))
        print(f"Finished anonymous crop {n}: {out[-1]['common_cells']} common cells",flush=True)
    audit=dict(acquisition="Sentinel-1A, 2024-04-03, VH",grid="128 by 128 in georeferenced author frame; grid center is at 2+4k. Four subpoints at +/-1 author source pixels along each axis.",
               input="Archive measured complex range-compressed VH. A 64-pulse Hann window and a 16-pulse hop produce 85 local spectra with 64 bins. The original packet times, precise orbit and nominal range origin define each static ground prediction.",
               support="All four subpoints lie inside the same earlier observed sea-core polygon and matching official focused-burst footprint. All 85 local spectra and all four GRD inputs per subpoint are required. Earliest fully supported burst wins overlap.",
               rd="Linear interpolation in predicted cyclic Doppler and slant range, then average over the 85 windows and four subpoints.",
               halfshift="Identical interpolation with a cyclic shift of 32 out of 64 Doppler bins.",
               nyquist="Fixed fftshift index 0, which denotes -PRF/2. No Doppler interpolation; range and all averaging weights are shared.",
               edge="Mean of fftshift index 0 and index 63, at -PRF/2 and +PRF/2-PRF/64, with shared range interpolation.",
               focused="Original non-rendered official VH GRD full-resolution digital number squared before bilinear interpolation, followed by four-subpoint averaging. Uncalibrated power.",
               slant_range_m="Official two-way slantRangeTime interpolated on the parent GRD radar tie grid, multiplied by c/2, averaged over the same four subpoints. Geometry remains available outside the power mask when supported by GRD ties.",
               grid_crs="EPSG:32633",author_rgb_used_for_power=False,vessel_records_accessed=False,
               independence="One historical acquisition and three previously selected annotation frames. A fine ground sampling lattice does not imply independent scatterers or finer intrinsic azimuth resolution.",
               native_power_qa=qa,crops=out,direct_source_integrated_power_qa=mapped_sample_check(chosen,radar,orbit))
    (HERE/"projection.json").write_text(json.dumps(audit,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    if sys.argv[1:]==["--verify-existing"]:
        metadata=json.loads((HERE/"projection.json").read_bytes())
        radar,_=native.radar_data()
        metadata["direct_source_integrated_power_qa"]=mapped_sample_check(chips(),radar,native.precise_orbit())
        (HERE/"projection.json").write_text(json.dumps(metadata,indent=2,allow_nan=False)+"\n",encoding="utf8")
    elif not sys.argv[1:]:
        main()
    else:
        raise SystemExit("Optional argument: --verify-existing")
