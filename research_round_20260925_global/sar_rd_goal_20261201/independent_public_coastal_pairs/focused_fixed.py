"""Measure the preregistered historically registered facilities in actual same-pass VV GRD samples."""
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET
import argparse
import zlib

import numpy as np
import requests
from scipy.interpolate import LinearNDInterpolator,RegularGridInterpolator
import tifffile
from fixed_reference import archive,read_turbines
from finland import PRODUCT
from screen import HERE,list_raw,masks,write


def eligible_facilities(cache):
    _,a=read_turbines(archive(cache))
    return [(r,p) for r,p in a if r["Status_ori"]=="Operational (turbine)" and r["Status"].lower()=="operational"
            and int(r["CN_turbine"])==1 and 0<int(r["End_year"])<2018]


def footprint_inverse(xml, ll):
    z=ET.parse(xml)
    assert z.findtext(".//adsHeader/polarisation")=="VV" and z.findtext(".//adsHeader/absoluteOrbitNumber")=="28813"
    pts=np.asarray(sorted(tuple(float(x.findtext(k)) for k in ("line","pixel","longitude","latitude"))
                          for x in z.findall(".//geolocationGridPoint")))
    axes=[np.unique(pts[:,j]) for j in (0,1)]
    f=RegularGridInterpolator(axes,pts[:,2:].reshape(len(axes[0]),len(axes[1]),2))
    jac=LinearNDInterpolator(pts[:,2:],pts[:,:2])
    rc=jac(ll)
    ok=np.isfinite(rc).all(1)
    if np.any(ok):
        x=rc[ok]
        for _ in range(4):
            mat=np.stack([(f(x+d)-f(x-d))/.2 for d in ([.1,0],[0,.1])],axis=2)
            x+=np.linalg.solve(mat,(ll[ok]-f(x))[...,None])[...,0]
        rc[ok]=x
        assert np.max(abs(f(x)-ll[ok]))<1e-7
    margin=np.nanmin(np.stack((rc,np.asarray([a[-1] for a in axes])-rc)),axis=(0,2),initial=np.inf)
    margin[~ok]=-np.inf
    return rc,margin


def buffer_reader(product,shared,cache):
    bank=cache/"focused_overview"/product
    bank.mkdir(parents=True,exist_ok=True)
    url="https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2021/9/22/IW/DV/"+product+"/measurement/iw-vv.tiff"
    def get(start,n,head=False):
        name="header.bin" if head else f"{start}_{n}.bin"
        for path in (shared/"grd_overview"/product/name,bank/name):
            if path.exists():
                raw=path.read_bytes()
                assert len(raw)==n
                return raw
        with requests.Session() as session:
            session.auth=lambda q:q
            with session.get(url,headers={"Range":f"bytes={start}-{start+n-1}",
                    "Accept-Encoding":"identity"},stream=True,timeout=(20,60)) as q:
                q.raise_for_status()
                assert q.status_code==206 and q.headers["Content-Range"].startswith(f"bytes {start}-{start+n-1}/")
                raw=q.content
        assert len(raw)==n
        part=bank/(name+".partial")
        part.write_bytes(raw);part.replace(bank/name)
        return raw
    header=get(0,1048576,True)
    with tifffile.TiffFile(BytesIO(header)) as t:
        p=t.pages[2];h,w=p.tilelength,p.tilewidth
        assert t.byteorder=="<" and p.dtype.name=="uint16" and int(p.compression)==8 and int(p.predictor)==1
        assert max(abs(np.asarray(p.shape)*4-np.asarray(t.pages[0].shape)))<4
        nc=(p.shape[1]+w-1)//w; offsets,amount=p.dataoffsets,p.databytecounts
    @lru_cache(maxsize=20)
    def tile(idx):
        buf=zlib.decompress(get(offsets[idx],amount[idx]))
        assert len(buf)==h*w*2
        return np.frombuffer(buf,"<u2").reshape(h,w)
    def patch(rc):
        center=np.rint((rc-1.5)/4).astype(int)
        rr,cc=np.meshgrid(np.arange(-7,8)+center[0],np.arange(-7,8)+center[1],indexing="ij")
        idx=(rr//h)*nc+cc//w
        v=np.empty(idx.shape)
        for i in np.unique(idx):
            ok=idx==i
            v[ok]=tile(i)[rr[ok]%h,cc[ok]%w].astype("f8")**2
        return v
    return patch


def run(project,data):
    cache=data/HERE.name;local=data/"finnish_independent_sea/private"
    parent=list_raw(project,data)[PRODUCT].intersection(masks(cache,data)["FIN"])
    selected=[p for r,p in eligible_facilities(cache) if parent.covers(p)]
    if not selected:return dict(selected=0)
    ll=np.asarray([(p.x,p.y) for p in selected])
    outputs={p:footprint_inverse(p,ll) for p in sorted((local/"official_xml").glob("*/annotation_vv.xml"))}
    assert len(outputs)>=1
    readers={};patches=[];center_ratio=[];peak_ratio=[]
    y,x=np.mgrid[-7:8,-7:8]
    ring=(x*x+y*y>=16)&(x*x+y*y<=49)
    for j in range(len(ll)):
        chosen=max(outputs,key=lambda path:outputs[path][1][j])
        assert outputs[chosen][1][j]>=32
        if chosen not in readers:
            readers[chosen]=buffer_reader(chosen.parent.name,local,cache)
        v=readers[chosen](outputs[chosen][0][j])
        assert np.all(np.isfinite(v)) and np.all(v>0)
        baseline=np.median(v[ring])
        peak_ratio.append(10*np.log10(np.max(v[6:9,6:9])/baseline))
        center_ratio.append(10*np.log10(v[7,7]/baseline))
        patches.append(v)
    np.savez_compressed(cache/"registered_facility_VV.npz",power=np.asarray(patches),ll=ll)
    def stats(a):
        v=np.asarray(a)
        return dict(min_median_max_dB=np.percentile(v,[0,50,100]).tolist(),above_local_background=int(sum(v>0)))
    return dict(registered_parent_water_points=len(selected),usable_focused_windows=len(patches),
                contributing_same_orbit_VV_GRD_products=len(readers),spatial_sampling="4x GRD overview; approximately 40 m spacing; fixed 15x15 windows at registered sites",
                center_single_vs_local_median=stats(center_ratio),central_3x3_max_vs_local_median=stats(peak_ratio),
                reference="Points of individual artificial-island wind turbines, construction completed 2017. Contrast can include the island surface, other structures, or other scatterers. Aggregated local contrast only, no object masks or RD object labels.",
                control="4<=Euclidean radius in overview cells<=7; background sampled from the same dated image; sea truth and turbine-only attribution unavailable.")


if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("project",type=Path);a.add_argument("data",type=Path)
    s=a.parse_args();write(HERE/"focused_fixed.json",run(s.project,s.data))

