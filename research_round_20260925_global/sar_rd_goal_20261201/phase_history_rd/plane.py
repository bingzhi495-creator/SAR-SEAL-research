"""Compare a short CPHD aperture and its companion GEC on the same nominal reference plane."""
import argparse
from datetime import datetime,timedelta
from pathlib import Path
import json

import numpy as np
from pyproj import Transformer
import rasterio
from scipy.ndimage import map_coordinates
from scipy.stats import spearmanr
from shapely import contains_xy
from shapely.geometry import Polygon

from sample import C,PublicFile,metadata,read_window,calculate


def coordinates(xml,spacing):
    rec=xml.find("SceneCoordinates")
    if rec.find("ReferenceSurface/Planar") is None:
        raise ValueError("This pilot requires a declared planar reference surface")
    def terms(parent,axis):return np.array([float(parent.findtext(k)) for k in axis])
    ia=rec.find("IARP/ECF")
    basis=np.array([terms(rec.find("ReferenceSurface/Planar/"+name),("X","Y","Z")) for name in ("uIAX","uIAY")])
    assert np.allclose(basis@basis.T,np.eye(2),atol=2e-5)
    box=rec.find("ImageArea")
    bounds=np.array([terms(box.find(k),("X","Y")) for k in ("X1Y1","X2Y2")])
    lo,hi=bounds
    x,y=(np.arange(k+spacing*.5,h,spacing) for k,h in zip(lo,hi))
    xx,yy=np.meshgrid(x,y)
    limits=box.findall("Polygon/Vertex")
    active=contains_xy(Polygon([terms(p,("X","Y")) for p in limits]),xx,yy) if limits else np.ones_like(xx,dtype=bool)
    return (np.stack((xx,yy),axis=-1)@basis)+terms(ia,("X","Y","Z")),active,basis


def focused_overview(url,xyz):
    cfg=rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
          GDAL_HTTP_TIMEOUT="25",GDAL_HTTP_MAX_RETRY="2")
    with cfg:
        with rasterio.open("/vsicurl/"+url) as file:
            widths=file.overviews(1)
            if not any(x>=32 for x in widths):
                raise ValueError("No appropriately small official GEC overview")
            stride=min(x for x in widths if x>=32)
            sh=(int(np.ceil(file.height/stride)),int(np.ceil(file.width/stride)))
            a=file.read(1,out_shape=sh).astype(float)
            tform=file.transform*file.transform.scale(file.width/sh[1],file.height/sh[0])
            conv=Transformer.from_crs(4978,file.crs,always_xy=True)
            cx,cy,_=conv.transform(*np.moveaxis(xyz,-1,0))
            cols,rows=(~tform)*(cx,cy)
            points=np.stack((rows-.5,cols-.5))
            focus=map_coordinates(a,points,order=1,cval=np.nan,prefilter=False)
            return focus,dict(overview_ratio=stride,overview_shape=list(a.shape),source_raster_shape=[file.height,file.width])


def transfer(xyz,p,v,sign):
    n=len(p["TxPos"])
    tau_range=v["relative_range_m"]
    hz=v["doppler_hz"]
    win=np.hanning(n)
    absolute_time=p["TxTime"]
    lag=absolute_time-absolute_time.mean()
    slow_variance=(lag**2).sum()
    cfo=v["centered_carrier_hz"]
    delay_step=2*np.diff(tau_range)[0]/C
    first_delay=2*tau_range[0]/C
    fd_step=np.diff(hz)[0]
    rd=v["power"]
    slices={}
    z=v["range_compressed"]
    ref_range=np.linalg.norm(p["TxPos"]-p["SRPPos"],axis=1)+np.linalg.norm(p["RcvPos"]-p["SRPPos"],axis=1)
    for off in range(0,len(xyz),256):
        points=xyz[off:off+256]
        delta=np.linalg.norm(p["TxPos"]-points[:,None],axis=-1)+np.linalg.norm(p["RcvPos"]-points[:,None],axis=-1)-ref_range
        tau=delta/C
        mid=tau.mean(axis=1)
        f=sign*cfo*(tau@lag)/slow_variance
        clock_derivative=(tau[:,-1]-tau[:,0])/(absolute_time[-1]-absolute_time[0])
        f_end=sign*cfo*clock_derivative
        c=(mid-first_delay)/delay_step
        fd=(f-hz[0])/fd_step
        wrong=(-f-hz[0])/fd_step
        lo=np.floor(c).astype(int)
        frac=c-lo
        jj=np.clip(lo,0,len(tau_range)-2)
        w=(fd%len(hz))[:,None]
        r0=np.floor(w).astype(int)
        q=w-r0
        right=(r0+1)%len(hz)
        p00=rd[r0,jj[:,None]];p01=rd[r0,(jj+1)[:,None]]
        p10=rd[right,jj[:,None]];p11=rd[right,(jj+1)[:,None]]
        good=((1-q)*(p00+(p01-p00)*frac[:,None])+q*(p10+(p11-p10)*frac[:,None]))[:,0]
        def lookup(fgrid):
            it=(fgrid%len(hz))[:,None]
            row=np.floor(it).astype(int)
            next_row=(row+1)%len(hz)
            part=it-row
            r=(1-part)*((1-frac[:,None])*rd[row,jj[:,None]]+frac[:,None]*rd[row,(jj+1)[:,None]])
            return (r+part*((1-frac[:,None])*rd[next_row,jj[:,None]]+frac[:,None]*rd[next_row,(jj+1)[:,None]]))[:,0]
        assert np.allclose(good,lookup(fd),atol=1.e-10,rtol=1.e-10)
        changes=(tau-first_delay)/delay_step
        idx=np.floor(changes).astype(int)
        rem=changes-idx
        ii=np.clip(idx,0,len(tau_range)-2)
        sample=(1-rem)*z[np.arange(n),ii]+rem*z[np.arange(n),ii+1]
        phase=np.exp(-sign*2j*np.pi*cfo*tau)
        coherent=np.abs((sample*phase)@win)**2
        inverse=np.abs((sample*phase.conj())@win)**2
        valid=((idx>=0)&(idx<len(tau_range)-1)).all(axis=1) & (lo>=0)&(lo<len(tau_range)-1)
        slices[off]=dict(valid=valid,rd=good,opposite_rd=lookup(wrong),frequency_shift_rd=lookup(fd+len(hz)//4),
              short_aperture=coherent,inverse_phase_aperture=inverse,slope_endpoint_difference=abs(f-f_end),
              drift_bin=np.ptp(changes,axis=1))
    return {k:np.concatenate([m[k] for m in slices.values()]) for k in next(iter(slices.values()))}


def main(args):
    source=PublicFile(args.url)
    try:
        meta=metadata(source);x,p,start=read_window(source,meta);v=calculate(meta[3],x,p)
        xyz,active,basis=coordinates(meta[1],args.spacing)
        f,from_gec=focused_overview(args.gec,xyz)
        checked=active&np.isfinite(f)&(f>0)
        g=transfer(xyz[checked],p,v,meta[3])
        yes=g["valid"]
        assert yes.sum()>=100
        summary={k:float(spearmanr(q[yes],f[checked][yes]).statistic)
                 for k,q in g.items() if k in {"rd","opposite_rd","frequency_shift_rd","short_aperture","inverse_phase_aperture"}}
        epoch=datetime.fromisoformat(meta[1].findtext("Global/Timeline/CollectionStart").replace("Z","+00:00"))
        first,last=map(float,p["TxTime"][[0,-1]])
        times=[(epoch+timedelta(seconds=t)).isoformat() for t in (first,(first+last)/2,last)]
        report=dict(gec=from_gec,spacing_m=args.spacing,input_pulses=len(x),compensated_range_support=bool(yes.any()),
             first_vector_index=start,first_mid_last_transmit_utc=times,
             phase_and_timing=v["aq"],spectrum_shape=list(v["power"].shape),
             relative_range_spacing_m=float(np.diff(v["relative_range_m"])[0]),
             doppler_spacing_hz=float(np.diff(v["doppler_hz"])[0]),
             proposed_plane_cells=int(active.sum()),companion_positive_cells=int(checked.sum()),
             physical_common_cells=int(yes.sum()),rank_correlation_to_companion_gec=summary,
             signed_slope_endpoint_vs_linear_hz_quantiles=np.quantile(g["slope_endpoint_difference"][yes],[.5,.95]).tolist(),
             within_window_relative_range_span_sample_quantiles=np.quantile(g["drift_bin"][yes],[.5,.95]).tolist(),
             source_bytes_read=source.total_read,author_footprint_grid_not_ground_truth=True,
             historical_positions_used=False)
        args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
        if args.cache:
            arrays={}
            for k in ("rd","opposite_rd","frequency_shift_rd","short_aperture","inverse_phase_aperture"):
                restored=np.full(active.shape,np.nan);restored[checked]=np.where(yes,g[k],np.nan);arrays[k]=restored
            args.cache.parent.mkdir(exist_ok=True,parents=True)
            np.savez_compressed(args.cache,xyz=xyz,basis=basis,active=active,focused=f,spacing=args.spacing,**arrays)
        print(json.dumps(report,indent=2,allow_nan=False))
    finally:
        source.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("url");p.add_argument("gec")
    p.add_argument("out",type=Path);p.add_argument("--spacing",type=float,default=24.)
    p.add_argument("--cache",type=Path)
    main(p.parse_args())
