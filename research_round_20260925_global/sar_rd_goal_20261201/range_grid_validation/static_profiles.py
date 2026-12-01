"""Compare range marginals of two real civilian observations with independent recorded land imagery."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
import sys
from urllib.request import Request, urlopen
import zlib

import numpy as np
from scipy.interpolate import LinearNDInterpolator, RegularGridInterpolator
from scipy.ndimage import uniform_filter1d
from scipy.signal import fftconvolve
from shapely import contains_xy, prepare
from shapely.geometry import box, shape
from shapely.ops import unary_union
import tifffile
import zstandard

from acquire import BUCKET, PRIVATE, ROOT, save
from range_support import GEO, prescription
from validate_grid import C, annotation_orbit
import xml.etree.ElementTree as ET

sys.path.append(str(ROOT.parent/"tools_local"))
import shapefile


def load_bytes(url, offset, size):
    product=url.split("/")[-3]
    cache=PRIVATE/f"{product}_grd_bytes_{offset}_{size}.bin"
    first_product_cache=PRIVATE/f"grd_bytes_{offset}_{size}.bin"
    if product.endswith("_8F80") and first_product_cache.exists() and not cache.exists():
        return first_product_cache.read_bytes()
    if not cache.exists():
        req=Request(url+f"?part={offset}",headers={"Range":f"bytes={offset}-{offset+size-1}"})
        with urlopen(req,timeout=60) as r:
            assert r.status==206 and r.headers["Content-Range"].startswith(f"bytes {offset}-{offset+size-1}/")
            b=r.read()
            assert len(b)==size
            cache.write_bytes(b)
    return cache.read_bytes()


def overview(url, line, col):
    head=load_bytes(url,0,1048576)
    f=tifffile.TiffFile(BytesIO(head))
    p=f.pages[2]
    assert (p.tilewidth,p.tilelength,p.predictor,int(p.compression))==(1024,1024,1,8)
    rows=line//4
    cols=col//4
    n=(p.shape[1]+1023)//1024
    output=np.zeros((len(rows),len(cols)),np.uint16)
    def tile(key):
        i,j=key
        idx=i*n+j
        b=load_bytes(url,p.dataoffsets[idx],p.databytecounts[idx])
        return i,j,np.frombuffer(zlib.decompress(b),dtype="<u2").reshape(1024,1024)
    keys=[(i,j) for i in np.unique(rows//1024) for j in np.unique(cols//1024)]
    with ThreadPoolExecutor(4) as ex:
        for i,j,data in ex.map(tile,keys):
            rr,cc=rows//1024==i,cols//1024==j
            output[np.ix_(rr,cc)]=data[np.ix_(rows[rr]%1024,cols[cc]%1024)]
    f.close()
    return output


def reference(xml,path,rule,poly,coast):
    grid=xml.findall(".//geolocationGridPoint")
    rc=np.array([(int(g.findtext("line")),int(g.findtext("pixel"))) for g in grid])
    geo=np.array([[float(g.findtext(s)) for s in ("longitude","latitude","height")] for g in grid])
    line,col=np.unique(rc[:,0]),np.unique(rc[:,1])
    assert len(line)*len(col)==len(grid)
    order=np.lexsort((rc[:,1],rc[:,0]))
    model=RegularGridInterpolator((line,col),geo[order].reshape(len(line),len(col),3))
    inv=LinearNDInterpolator(geo[:,:2],rc)
    vertices=inv(np.array(poly.exterior.coords))
    assert np.isfinite(vertices).all()
    limits=np.array([np.maximum(vertices.min(axis=0)-120,0),np.minimum(vertices.max(axis=0)+120,rc.max(axis=0))])
    first,last=np.ceil(limits[0]/8).astype(int)*8,np.floor(limits[1]/8).astype(int)*8
    rows=np.arange(first[0],last[0]+1,8)
    cols=np.arange(first[1],last[1]+1,8)
    sub,=[m for m in xml.findall(".//swathMerge") if m.findtext("swath")==rule["swath"]]
    bound=sub.find("swathBoundsList/swathBounds")
    cols=cols[(cols>=int(bound.findtext("firstRangeSample")))&(cols<=int(bound.findtext("lastRangeSample")))]
    img=overview(BUCKET+"GRD/2024/4/3/IW/DV/"+path.stem+"/measurement/iw-vh.tiff",rows,cols)
    # Overview samples represent 4x4 original pixels; use their center on the original grid.
    rr,cc=np.meshgrid(rows+1.5,cols+1.5,indexing="ij")
    llh=model(np.stack([rr,cc],axis=-1))
    lo,la,h=llh[:,:,0],llh[:,:,1],llh[:,:,2]
    inside=contains_xy(poly,lo,la)&(img>0)
    inland=contains_xy(coast,lo,la)
    lon,lat=np.deg2rad(lo),np.deg2rad(la)
    e2=6.6943799901413165e-3
    a=6378137/np.sqrt(1-e2*np.sin(lat)**2)
    xyz=np.stack([(a+h)*np.cos(lat)*np.cos(lon),(a+h)*np.cos(lat)*np.sin(lon),(a*(1-e2)+h)*np.sin(lat)],axis=-1)
    t=rule["times"][1]
    sat=annotation_orbit(xml)(t-rule["raw_origin"]/2)
    ranges=np.linalg.norm(xyz-sat,axis=-1)
    return ranges[inside],img[inside].astype(float)**2,inland[inside]


def measured(rule,intake):
    if rule["index"]==1:
        rc=np.load(intake/"iw3_burst1_native_rc.npy",mmap_mode="r")
        assert rc.shape==(1410,rule["n"])
        total=np.zeros(rule["n"])
        for i in range(0,len(rc),32):
            total+=np.square(np.abs(rc[i:i+32]).astype(float)).sum(axis=0)
        return total/len(rc)
    stem="s1a-iw-raw-s-vh-20240403t052434-20240403t052507-053265-0674b9.zarr_burst_0_echo"
    cache=intake/"echo"
    meta=json.loads((cache/(stem+"_zarr.json")).read_text())
    h,w=meta["chunk_grid"]["configuration"]["chunk_shape"]
    rows,cols=meta["shape"]
    begin=rows//(2*h)-1
    raw=np.zeros((3*h,cols),np.complex64)
    for i in range(begin,begin+3):
        for j in range((cols+w-1)//w):
            n=min(w,cols-j*w)
            b=(cache/f"{stem}_c_{i}_{j}").read_bytes()
            a=np.frombuffer(zstandard.ZstdDecompressor().decompress(b,max_output_size=h*w*8),dtype="<c8").reshape(h,w)
            raw[(i-begin)*h:(i-begin+1)*h,j*w:j*w+n]=a[:,:n]
    p=json.loads((intake/"packet0.json").read_text())
    n=cols-rule["n"]+1
    t=np.arange(n)/rule["fs"]
    pulse=np.exp(2j*np.pi*(p["tx_pulse_start_freq"]*t+.5*p["tx_ramp_rate"]*t*t))
    rc=fftconvolve(raw,pulse[::-1].conj()[None,:],mode="valid",axes=1)
    return np.mean(np.abs(rc)**2,axis=0)


def filtered(power):
    power=np.log(np.maximum(power,1e-15))
    return uniform_filter1d(power,3,mode="nearest")-uniform_filter1d(power,31,mode="nearest")


def scores(x,y,indices,mask):
    even=mask&((indices//50)%2==0)
    odd=mask&~even
    estimates={}
    for name,flag in [("fit",even),("hold",odd)]:
        ids=indices[flag]
        if len(ids)>=30:
            estimates[name]=[float(np.corrcoef(x[ids],y[ids+k])[0,1]) for k in range(-15,16)]
    result=dict(fit_land_bins=int(even.sum()), heldout_land_bins=int(odd.sum()))
    if len(estimates)<2:
        return dict(**result,decision="insufficient land bins")
    fit,hold=estimates["fit"],estimates["hold"]
    i,j=int(np.argmax(fit)),int(np.argmax(hold))
    accepted=fit[i]>=.35 and hold[i]>=.35 and abs(i-j)<=2
    return dict(**result, fit_shift_m=(i-15)*100, fit_r=fit[i], fit_zero_shift_r=fit[15],
            heldout_r_at_fit_shift=hold[i], heldout_zero_shift_r=hold[15],
            diagnostic_heldout_optimum_m=(j-15)*100, diagnostic_heldout_best_r=hold[j],
            coarse_agreement_criteria_met=accepted)


def compare(rule,rr,power,land,meas):
    base=rule["origins"]["physical_nominal"]*C/2
    width=100
    nbin=int(np.ceil(rule["n"]*C/(2*rule["fs"])/width))
    bins=np.floor((rr-base)/width).astype(int)
    keep=(bins>=0)&(bins<nbin)
    bins,power,land=bins[keep],power[keep],land[keep]
    cnt=np.bincount(bins,minlength=nbin)
    land_n=np.bincount(bins,weights=land,minlength=nbin)
    xr=np.bincount(bins,weights=power*land,minlength=nbin)/np.maximum(land_n,1)
    indices=np.arange(nbin)
    present=land_n>0
    filled=np.interp(indices,indices[present],xr[present])
    xb=np.floor(np.arange(rule["n"])*C/(2*rule["fs"])/width).astype(int)
    ym=np.bincount(xb,weights=meas,minlength=nbin)/np.maximum(1,np.bincount(xb,minlength=nbin))
    x,y=filtered(filled),filtered(ym)
    mask=(cnt>=12)&(land_n>=.95*cnt)&(indices>=16)&(indices<nbin-16)
    main=scores(x,y,indices,mask)
    # Additional sensitivity: interpolation, filtering, and lag searches cannot cross a block boundary.
    local_x,local_y=np.zeros(nbin),np.zeros(nbin)
    isolated=mask.copy()
    for start in range(0,nbin,50):
        ids=indices[start:start+50]
        exists=present[ids]
        if not exists.any():
            isolated[ids]=False
            continue
        local_x[ids]=filtered(np.interp(ids,ids[exists],xr[ids[exists]]))
        local_y[ids]=filtered(ym[ids])
        isolated[ids]&=(ids>=ids[0]+15)&(ids<=ids[-1]-15)
    return dict(range_bins=nbin,**main, isolated_blocks=scores(local_x,local_y,indices,isolated))


def main(coast_path,intake):
    features=json.loads(GEO.read_text())["features"]
    pp=[shape(f["geometry"]) for f in features[:2]]
    area=unary_union(pp).envelope.buffer(.05)
    with shapefile.Reader(str(coast_path)) as reader:
        geoms=[shape(s.__geo_interface__).intersection(area) for s in reader.iterShapes()
               if box(*s.bbox).intersects(area)]
    coast=unary_union(geoms)
    prepare(coast)
    path=sorted(PRIVATE.glob("S1A_IW_GRDH_*.xml"))[0]
    xml=ET.parse(path)
    ans={}
    for i,poly in enumerate(pp):
        r=prescription(i,xml)
        prepare(poly)
        rr,power,land=reference(xml,path,r,poly,coast)
        ans[r["swath"]]=compare(r,rr,power,land,measured(r,intake))
    save(ROOT/"static_result.json",dict(overview_resolution_ground_m=40,ground_sampling_stride_m=80,
         range_bin_m=100,reference_land_fraction=.95,metrics=ans,
         scope="One-dimensional power marginals of static land. No azimuth timing calibration or exact native-bin localization."))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("natural_earth_land_zip",type=Path)
    parser.add_argument("intake_private",type=Path)
    args=parser.parse_args()
    main(args.natural_earth_land_zip,args.intake_private)
