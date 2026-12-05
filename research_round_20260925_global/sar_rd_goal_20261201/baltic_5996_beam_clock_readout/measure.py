"""Discriminate physical folded Doppler for two registered Baltic steering clocks."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import erfa
import numpy as np
from pyproj import Transformer
import shapely
from zstandard import ZstdDecompressor

from historical_aux import audit

HERE=Path(__file__).resolve().parent
PREV=HERE.parent/"baltic_5996_whole_water_steering"
with patch.object(sys,"path",[str(PREV),*sys.path]):
    prior=runpy.run_path(str(PREV/"measure.py"))
import sources as src

C=src.C
ROWS=(3,8,12)
COLS=(3,4,5)
N=64
FS=46918402.800000004
GATE=.20
EST=Transformer.from_crs(4978,4979,always_xy=True)


def wrap(f,prf):
    return (f+prf/2)%prf-prf/2


def rows(index):
    i=index*89+12
    return slice(i,i+N)


def echoes(g,y,h):
    def decode(x):
        addr=src.ROOT+f"burst_{g}/echo/c/{y}/{x}"
        b,r=src.SOURCE.read(addr,430000,class_="echo")
        raw=ZstdDecompressor().decompress(b,max_output_size=8*89*2466)
        out=np.frombuffer(raw,dtype="<c8").reshape(89,2466)
        return out[12:12+N],r
    with ThreadPoolExecutor(max_workers=3) as pool:
        pieces=list(pool.map(decode,COLS))
    iq=np.hstack([i for i,r in pieces])
    t=np.arange(round(FS*h["tx_pulse_length"]))/FS
    chirp=np.exp(2j*np.pi*(h["tx_pulse_start_freq"]*t+.5*h["tx_ramp_rate"]*t*t))/np.sqrt(len(t))
    return src.API["SWANSEA"]["compress"](iq,chirp),[q for i,q in pieces]


def read_compare_archives(h):
    params={}
    receipts=[]
    for k in ("mpc_validity_date_prefix","mpc_positive"):
        record,=h[k]["decoded_records"]
        u=(record["product_name"],record["uuid"],record["size"],record["hash"].removeprefix("md5:"))
        _,x,r=src.SOURCE.open_aux(("AUX_INS",u))
        sw,=[t for t in x.findall(".//swathParams") if t.findtext("swath")=="IW3"]
        vv,=[t for t in x.findall(".//internalCalibrationParams") if t.findtext("swath")=="IW3"
                                                      and t.findtext("polarisation")=="VV"]
        fn={"swst_bias":vv.findtext("swstBias"),"azimuth_time_bias":vv.findtext("azimuthTimeBias"),
            "steering_rate":sw.findtext("radarParams/azimuthSteeringRate"),"delta_t_latch":x.findtext(".//deltaTXLatch"),
            "delta_t_suppression":x.findtext(".//deltaTSuppr")}
        out={k: float(v) if v is not None else None for k,v in fn.items()}
        ant=[n.tag for n in x.iter() if any(s in n.tag.lower() for s in ("steering","beamaddress","excitation"))]
        params[k]=dict(archive=record["product_name"],metadata=out,steering_named_xml_fields=sorted(set(ant)),
                       address_angle_table_present=False)
        receipts.append(r)
    return params,receipts


def aim(orbit,axis,when,radii,a):
    """Return band-center stationary positions and Dopplers for a right-looking beam rule."""
    st=np.full(len(radii),when)+radii/C
    s=orbit(st)
    v=orbit(st,1)
    x=axis(st)
    up=prior["unit"](s-(s*x).sum(axis=-1,keepdims=True)*x)
    right=prior["unit"](np.cross(-up,x))
    a=np.deg2rad(a)
    def ray(b):
        return np.sin(a)*x+np.cos(a)*(-np.cos(b)[:,None]*up+np.sin(b)[:,None]*right)
    def objective(beta):
        ground=s+radii[:,None]*ray(beta)
        _,_,h=EST.transform(*ground.T)
        return h-30.
    lo=np.full(len(radii),.25)
    hi=np.full(len(radii),.95)
    if np.any(objective(lo)>0) or np.any(objective(hi)<0):
        raise ValueError("Range annulus does not bracket a visible beam ray")
    for _ in range(27):
        mid=(lo+hi)/2
        go_hi=objective(mid)>0
        hi=np.where(go_hi,mid,hi)
        lo=np.where(go_hi,lo,mid)
    b=ray((lo+hi)/2)
    ground=s+radii[:,None]*b
    lon,lat,height=EST.transform(*ground.T)
    if np.max(abs(height-30.))>.08:
        raise ValueError("Ray ellipsoid solution did not meet height tolerance")
    return lon,lat,np.sum(b*v,axis=-1)


def wet(chart,poly,lon,lat):
    z,tr=chart
    i=np.floor((lon-tr[0,3])/tr[0,0]).astype(int)
    j=np.floor((lat-tr[1,3])/tr[1,1]).astype(int)
    ok=(i>=0)&(j>=0)&(i<z.shape[1])&(j<z.shape[0])
    result=np.zeros(len(i),dtype=bool)
    d=z[j[ok],i[ok]]
    result[ok]=np.isfinite(d)&(d>-3000)&(d<-10)
    return result & shapely.covers(poly,shapely.points(lon,lat))


def observations(rc,rd,prf):
    selection=np.array_split(np.arange(98,rc.shape[1]-98),8)
    frequencies=np.fft.fftshift(np.fft.fftfreq(N,d=1/prf))
    z=np.exp(2j*np.pi*frequencies/prf)
    obs=[]
    for ix in selection:
        a=rc[:,ix]
        p=np.sum(abs(rd[:,ix])**2,axis=1)
        circular=(p@z)/np.sum(p)
        num=np.sum(a[1:]*a[:-1].conj())
        denom=np.sqrt(np.sum(abs(a[1:])**2)*np.sum(abs(a[:-1])**2))
        lag=num/denom
        obs.append(dict(power_circular_hz=float(np.angle(circular)*prf/(2*np.pi)),
                        concentration=float(abs(circular)),lag_one_hz=float(np.angle(lag)*prf/(2*np.pi)),
                        lag_coherence=float(abs(lag))))
    return np.array([a.mean() for a in selection]),obs


def measure(g,y,h,t,addresses,poly,timing,model,eo,chart,rate,w):
    pick=rows(y)
    orbit,ta,q,carrier=model
    prf=1/h["pri"]
    gain_rate=2*carrier/C
    date=t[pick]
    prior["OLD"]["frames"].__globals__["earth"]=prior["earth"]
    axis,check=prior["OLD"]["frames"](orbit,date,(ta,q),eo)
    if check["registered_q3_body"]["cc_count"]!=64:
        raise ValueError("New wave window orbital attitude is not right-looking")
    (rc,rd,proof),receipts=w
    index,rows_out=observations(rc,rd,prf)
    rzero=C/2*(h["rank"]*h["pri"]+h["swst"])
    r=rzero+(COLS[0]*2466+index)*C/(2*FS)
    recv=np.mean(date)
    tx0=recv-h["rank"]*h["pri"]
    command=.002*(np.mean(addresses[pick])-511.5)
    focused=rate*(recv-timing["focused_mid"])
    cases=dict(code=command,focused=focused,opposite=-command,
               wrong_initial_focus=rate*(recv-timing["focused_first"]))
    expected={}
    waters={}
    for name,angle in cases.items():
        variants=[]
        masks=[]
        for tx in (tx0,tx0-h["swst"]):
            lon,lat,v=aim(orbit,axis,tx,r,angle)
            masks.append(wet(chart,poly,lon,lat))
            variants.append(wrap(gain_rate*v,prf))
        expected[name]=np.stack(variants,axis=1)
        waters[name]=np.all(masks,axis=0)
    use=waters["code"]&waters["focused"]
    for i,a in enumerate(rows_out):
        a["guarded_slant_center_m"]=float(r[i])
        a["used_both_forward_rays_wet"]=bool(use[i])
        for name,expect in expected.items():
            p0,p1=map(float,expect[i])
            a[name]=dict(prediction_hz=p0,prediction_on_alternative_tx_hz=p1,
                         abs_circular_residual_hz=float(abs(wrap(a["power_circular_hz"]-p0,prf))),
                         abs_lag_residual_hz=float(abs(wrap(a["lag_one_hz"]-p0,prf))))
    return dict(group=g,storage_row=y,pulses_inclusive=[pick.start,pick.stop-1],
                acquired_utc=[src.SOURCE.iso(z) for z in date[[0,-1]]],
                gain_models_degrees=cases,numeric_checks=proof,rd_shape=list(rd.shape),
                prf_hz=prf,power_band_results=rows_out),receipts


def summary(data):
    selected=[b for d in data for b in d["power_band_results"] if b["used_both_forward_rays_wet"]]
    high=[b for b in selected if b["concentration"]>=GATE]
    names=("code","focused","opposite","wrong_initial_focus")
    def roll(rows):
        result=dict(eligible_bands=len(rows))
        for suffix in ("abs_circular_residual_hz","abs_lag_residual_hz"):
            residual={k:np.array([r[k][suffix] for r in rows]) for k in names}
            result[suffix]=dict(medians={k:(float(np.median(v)) if len(rows) else None)
                                         for k,v in residual.items()},
                                code_better_than_focused=int(np.count_nonzero(residual["code"] < residual["focused"])),
                                focused_better_than_code=int(np.count_nonzero(residual["focused"] < residual["code"])))
        return result
    return {"all_common_water":roll(selected),"concentration_ge_0_20":roll(high)}


def run():
    with ThreadPoolExecutor(max_workers=9) as pool:
        hist=pool.submit(audit)
        production=pool.submit(src.production)
        footprints=pool.submit(src.catalog)
        eo=pool.submit(src.earth_orientation)
        chart=pool.submit(src.chart)
        headers={g:pool.submit(src.packets,g) for g in src.GROUPS}
        packets={g:f.result() for g,f in headers.items()}
        signal={(g,y):pool.submit(echoes,g,y,packets[g][0]) for g in src.GROUPS for y in ROWS}
        o,dates,q,carrier,_,prioraux,_,p0=production.result()
        fp,rp=footprints.result()
        eop,re=eo.result()
        depth,trans,rd=chart.result()
        intake=hist.result()
        archives,ra=read_compare_archives(intake)
        measured={idx:f.result() for idx,f in signal.items()}
    model=o,dates,q,carrier
    rate=prioraux["iw3_azimuth_steering_rate_deg_per_second"]
    all_data=[]
    all_receipts=p0+rp+[re,rd]+ra+sum((p[-1] for p in packets.values()),[])
    for (g,y),wave in measured.items():
        h,t,c,_=packets[g]
        value,receipt=measure(g,y,h,t,c,*fp[g],model,eop,(depth,trans),rate,wave)
        all_data.append(value)
        all_receipts+=receipt
        print(g,y,summary([value]),flush=True)
    comp=summary(all_data)
    grouped={g:summary([x for x in all_data if x["group"]==g]) for g in src.GROUPS}
    record=dict(status="bounded_native_clock_family_comparison_executed",
                fixed_protocol_sha256=sha256((HERE/"PROTOCOL.md").read_bytes()).hexdigest(),
                preceding_whole_water_sha256=sha256((PREV/"audit.json").read_bytes()).hexdigest(),
                spectrally_measured=all_data,comparison=comp,by_group=grouped,receipts=all_receipts,
                actual_source_bytes=sum(x["bytes"] for x in all_receipts)+sum(x["receipt"]["bytes"] for x in intake.values()),
                echo_bytes=sum(x["bytes"] for x in all_receipts if x.get("data_class")=="echo"),
                named_historical_metadata_intake=intake,qualified_newer_ancillary_archive_comparison=archives,
                exact_january_2025_AUX_INS_body_present=False,absolute_electrical_pointing_known=False,
                actual_whole_water_engineering_score=None,simultaneous_population_reference_labels=0)
    (HERE/"audit.json").write_text(json.dumps(record,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf8")
    print(comp,flush=True)


if __name__=="__main__":
    run()
