"""Measure the historical instrument scan without a ground-object roster or imagery."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import sys
import time
from xml.etree import ElementTree as ET

import numpy as np
import requests
import zstandard

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"adriatic_static_geometry"))
from metadata import DATA,PRIVATE as EARLIER
import measure
from admit import PRODUCT,WORK,instrument
from partial_static_rd import get as _get

DEST=DATA/HERE.name/"private"
LIMIT=10_000_000


def get(url,path,br=None,size=None):
    for attempt in range(4):
        try:
            return _get(url,path,br,size)
        except requests.RequestException:
            if attempt==3:
                raise
            time.sleep(1+attempt)


def read(path):
    return json.loads(path.read_bytes())


def write(path,record):
    path.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n",encoding="utf8")


def instrument_headers(group,n):
    base=instrument.RESOLVE+PRODUCT+f"/burst_{group}/zarr.json"
    before=EARLIER/f"ordinary_{group}"
    here=DEST/str(group);here.mkdir(exist_ok=True,parents=True)
    decoder=json.JSONDecoder();block=262144;buf=""
    for ix in range(32):
        name=f"packet_{ix}.bin"
        namepath=before/name if (before/name).is_file() else here/name
        buf+=get(base+f"?instrument_segment={ix}",namepath,(ix*block,(ix+1)*block-1),block).decode("utf8")
        start=buf.index("[",buf.index('"metadata"'))+1
        records=[]
        for j in range(n):
            while start<len(buf) and buf[start] in " ,\n\r\t":
                start+=1
            try:
                row,start=decoder.raw_decode(buf,start)
            except json.JSONDecodeError:
                break
            records.append(row)
        if len(records)==n:
            assert all(r["sync_marker_valid"] and not r["error_flag"] and not r["ssb_flag"] and r["signal_type_name"]=="echo" for r in records)
            assert np.all(np.diff([r["pri_count"] for r in records])==1)
            return records
    raise ValueError("Public packet header prefix insufficient")


def plan(group):
    shape=read(WORK/PRODUCT/f"shape{group}.json")
    h,w=shape["chunk_grid"]["configuration"]["chunk_shape"]
    nr,nc=shape["shape"]
    rows=np.rint(np.linspace(0,(nr-64)//h,7)).astype(int)
    cols=np.floor(np.array([nc/3,2*nc/3])/w).astype(int)
    assert len(set(rows))==7 and (cols[-1]+1)*w<=nc and min(cols)>=0
    ps=instrument_headers(group,int(rows[-1])*h+64)
    p0=ps[0];sw="IW"+str(p0["swath_number"]-9)
    assert all(p["pri"]==p0["pri"] and p["swath_number"]==p0["swath_number"] for p in ps)
    timestamp=lambda p:(instrument.utc(p)-measure.DAY).total_seconds()
    tx=np.array([(timestamp(ps[r*h])+timestamp(ps[r*h+63]))/2 for r in rows])
    mid=timestamp(p0)+(nr-1)*p0["pri"]/2
    data=read(HERE.parent/"adriatic_static_geometry/auxiliary.json")
    params=next(iter(data["models_by_grd_swath_VH"].values()))[sw]
    ks=2*params["carrier_hz"]/measure.C*np.linalg.norm(measure.orbit()(mid,1))*np.deg2rad(params["azimuth_steering_deg_per_s"])
    f=ks*(tx-mid)
    prf=1/p0["pri"]
    base=instrument.TREE+PRODUCT+f"/burst_{group}/echo/c/"
    here=DEST/str(group);before=EARLIER/f"ordinary_{group}"
    def listing(r):
        name=f"tree_{r}.json"
        path=before/name if (before/name).exists() else here/name
        entry=json.loads(get(base+f"{r}?recursive=false&limit=100",path))
        return {int(j["path"].split("/")[-1]):int(j["size"]) for j in entry if j["type"]=="file"}
    with ThreadPoolExecutor(4) as pool:
        trees=dict(zip(rows,pool.map(listing,rows)))
    files={}
    for r in rows:
        for c in cols:
            name=f"ordinary_{r}_{c}.zst"
            old=before/name
            path=old if old.exists() else here/name
            files[int(r),int(c)]=(path,trees[r][int(c)])
    addresses=np.asarray([p["azimuth_beam_address"] for p in ps])
    return dict(g=group,sw=sw,files=files,rows=rows,cols=cols,f=f,prf=prf,dt=tx-mid,h=h,w=w,ks=ks,
                address_span=[int(addresses.min()),int(addresses.max())],address_decreasing_steps=int(np.sum(np.diff(addresses)<0)),
                distinct_addresses=int(len(set(addresses))))


def circular(a,p):
    return (a+p/2)%p-p/2


def run():
    groups=sorted(int(x.name.split("_")[-1]) for x in EARLIER.glob("ordinary_*") if x.is_dir())
    assert len(groups)==2
    plans=[plan(i) for i in groups]
    total=sum(n for z in plans for p,n in z["files"].values())
    earlier=sum(n for z in plans for p,n in z["files"].values() if EARLIER in p.parents)
    assert total-earlier<=LIMIT
    receipt=dict(source_groups=2,sites_or_ownership_used=False,fast_time_strata=2,rows_per_group=7,
                 pulse_count_per_window=64,unique_chunks=sum(len(z["files"]) for z in plans),
                 compressed_bytes=total,previously_available_bytes=earlier,extra_bytes=total-earlier,
                 maximum_additional_echo_bytes=LIMIT)
    write(HERE/"admission.json",receipt)
    summaries=[]
    for z in plans:
        g=z["g"];h,w=z["h"],z["w"];prf=z["prf"];f=z["f"];coh=[];bands=[]
        for c in z["cols"]:
            observed=[];spread=[]
            for r in z["rows"]:
                path,n=z["files"][int(r),int(c)]
                url=instrument.RESOLVE+PRODUCT+f"/burst_{g}/echo/c/{r}/{c}"
                blob=get(url,path,size=n)
                q=np.frombuffer(zstandard.ZstdDecompressor().decompress(blob,max_output_size=h*w*8),"<c8").reshape(h,w)[:64].astype("c16")
                assert np.isfinite(q).all() and q.real.any() and q.imag.any()
                win=np.hanning(64)
                a=q[:-1,:]*np.sqrt((win[:-1]*win[1:])[:,None])
                b=q[1:,:]*np.sqrt((win[:-1]*win[1:])[:,None])
                prod=(a.conj()*b).sum(axis=0)
                phase=np.angle(prod.sum())/(2*np.pi)*prf
                coh.append(float(abs(prod.sum())/(np.linalg.norm(a)*np.linalg.norm(b))))
                observed.append(phase)
                part=np.array([np.angle(x.sum())/(2*np.pi)*prf for x in np.array_split(prod,4)])
                spread.extend(np.abs(circular(part-phase,prf)))
            observed=np.asarray(observed)
            same=np.abs(circular(observed-f,prf));oppo=np.abs(circular(observed+f,prf))
            gap=np.max(abs(np.diff(f)))/prf
            centered=np.unwrap(observed*2*np.pi/prf)*prf/(2*np.pi)
            slope=float(np.polyfit(z["dt"],centered,1)[0]) if gap<.5 else None
            bands.append(dict(windows=len(observed),signed_median_circular_abs_error_Hz=float(np.median(same)),
                         reversed_median_circular_abs_error_Hz=float(np.median(oppo)),
                         median_signed_error_fraction_PRF=float(np.median(same)/prf),
                         signed_closer_windows=int(sum(same<oppo)),observed_unwrapped_relative_slope_Hz_per_s=slope,
                         quarter_band_median_deviation_Hz=float(np.median(spread)),
                         maximum_expected_step_PRF=float(gap)))
        summaries.append(dict(swath=z["sw"],prf_Hz=float(prf),official_scan_slope_magnitude_Hz_s=float(z["ks"]),
                real_packet_address_span=z["address_span"],number_distinct_addresses_in_prefix=z["distinct_addresses"],
                address_reversals=z["address_decreasing_steps"],lag1_coherence_min_median_max=np.percentile(coh,[0,50,100]).tolist(),
                range_bands=bands))
    write(HERE/"scan.json",dict(geometry_only_rows_selected=True,independent_unlocated_range_bands=True,
                data=summaries,absolute_integer_PRF_from_slow_time_phase=None,individual_radar_objects_or_facility_intensities_read=False,
                full_area_km2=None))


if __name__=="__main__":
    run()
