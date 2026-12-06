"""Read the fixed Long Beach civil public FX aperture and independently verify AIS linkage."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import runpy
import time
import zlib

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
from shapely.geometry import Point, shape
from urllib3.exceptions import HTTPError


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
SAMPLE = runpy.run_path(str(PUBLIC / "phase_history_rd" / "sample.py"))
ADMISSION = PUBLIC / "unscored_short_cphd_reference" / "admission_2025-02-02.json"
PRIOR_AIS = PUBLIC / "independent_ais_day_recovery" / "recovery_feb02.json"
BINS = 2048
N = 64
FIRST = 414019904
SIZE = 1515957
ARCHIVE_LENGTH = 490136859
PORT_FILE = "national_port_ais_2025.zip"
C = 299792458.0


def public_part(url, lo, size, total, etag):
    hi = lo + size - 1
    request = {"Range": f"bytes={lo}-{hi}", "If-Match": etag, "Accept-Encoding": "identity"}
    for attempt in range(3):
        try:
            with requests.Session() as s:
                s.trust_env = False
                with s.get(url, headers=request, stream=True, allow_redirects=False, timeout=(5,9)) as r:
                    assert r.status_code == 206 and r.headers.get("Content-Range") == f"bytes {lo}-{hi}/{total}"
                    assert r.headers.get("ETag") == etag
                    data = r.raw.read(size + 1)
            assert len(data) == size
            return data
        except (requests.RequestException, HTTPError):
            if attempt == 2:
                raise RuntimeError("An exact anonymous range failed after three ordinary attempts") from None


def ais_member():
    routes = [f"https://zenodo.org/records/22169952/files/{PORT_FILE}",
              f"https://zenodo.org/api/records/23943768/files/{PORT_FILE}/content"]
    journal = []
    data = bytearray()
    deadline = time.monotonic() + 140
    for url in routes:
        if len(data) == SIZE or time.monotonic() >= deadline:
            break
        copied = len(data)
        interval = f"{FIRST+copied}-{FIRST+SIZE-1}"
        st = None
        try:
            with requests.Session() as s:
                s.trust_env = False
                with s.get(url,params={"download":1} if "api/" not in url else None,
                           headers={"Range": "bytes=" + interval,"Accept-Encoding":"identity"},
                           allow_redirects=False,stream=True,timeout=(6,25)) as response:
                    st = response.status_code
                    assert st == 206 and response.headers.get("Content-Range") == f"bytes {interval}/{ARCHIVE_LENGTH}"
                    for segment in response.iter_content(4096):
                        data.extend(segment)
                        assert len(data) <= SIZE
                        if time.monotonic() >= deadline:
                            raise TimeoutError("Single-member receive deadline")
            problem = None
        except (requests.RequestException,HTTPError,TimeoutError,AssertionError) as exc:
            problem = type(exc).__name__
        journal.append({"source":url,"interval":interval,"bytes":len(data)-copied,"HTTP":st,"failure":problem})
    receipt = {"transfer":journal,"bytes":len(data),"complete":len(data)==SIZE}
    if len(data)!=SIZE:
        return None, receipt
    plain = zlib.decompress(data,wbits=-15)
    assert len(plain)==1964740 and zlib.crc32(plain)==0x7B70608F
    rows = pq.ParquetFile(BytesIO(plain)).read(columns=["mmsi","timestamp","lat","lon","sog","vessel_type","source_file"]).to_pandas()
    assert len(rows)==154929 and set(rows.source_file)=={"ais-2025-02-02.csv.zst"}
    return rows, receipt | {"member_crc32":"7b70608f","member_rows":len(rows),"sha256_compressed":sha256(data).hexdigest()}


def recorded_aperture(config):
    source = SAMPLE["PublicFile"](config["cphd"])
    source.session.trust_env=False
    try:
        meta = SAMPLE["metadata"](source)
        _,root,blocks,sign,fmt = meta
        assert source.etag==config["etag"] and source.size==config["cphd_bytes"] and fmt=="CF8"
        first = config["cphd_row_first_index"]
        channel,p = SAMPLE["pvp_array"](source,meta,first,N)
        ns = int(channel.findtext("NumSamples"))
        assert np.all(p["SIGNAL"]==1) and np.all(np.diff(p["TxTime"])>0)
        lo = np.max(np.maximum(p["SC0"],p["FX1"]))
        hi = np.min(np.minimum(p["SC0"]+(ns-1)*p["SCSS"],p["FX2"]))
        a = np.maximum(np.ceil((lo-p["SC0"])/p["SCSS"]-1e-10).astype(int),0)
        b = np.minimum(np.floor((hi-p["SC0"])/p["SCSS"]-1e-10).astype(int),ns-1)
        width = int((b-a+1).min())
        assert width>=BINS and np.isfinite(p["TxPos"]).all()
        starts = a+(width-BINS)//2
        absolute = blocks["SIGNAL"][0]+int(channel.findtext("SignalArrayByteOffset"))+((first+np.arange(N,dtype=np.int64))*ns+starts)*8
        digest = sha256(absolute.astype("<i8").tobytes()).hexdigest()
        assert digest==config["signal_offsets_sha256"]
        with ThreadPoolExecutor(max_workers=4) as pool:
            chunks = list(pool.map(lambda offset:public_part(config["cphd"],offset,BINS*8,source.size,source.etag),absolute))
        received = np.stack([np.frombuffer(x,dtype=">c8") for x in chunks]).astype(np.complex128)
        assert np.isfinite(received).all() and received.real.any() and received.imag.any()
        p["SC0"] = p["SC0"]+p["SCSS"]*starts
        z = received*p.get("AmpSF",np.ones(N))[:,None]
        rd = SAMPLE["calculate"](sign,z,p)
        epoch = np.datetime64(root.findtext("Global/Timeline/CollectionStart").rstrip("Z"),"ns")
        clock = [str(epoch+np.timedelta64(round(x*1e9),"ns"))+"Z" for x in (p["TxTime"][0],p["TxTime"].mean(),p["TxTime"][-1])]
        assert clock==config["pvp_clock"]
        return {"CPHD_source":config["cphd"],"source_ETag":source.etag,"objects_bytes":source.size,"source_header_and_PVP_bytes":source.total_read,
                "offset_plan_fixed_before_this_AIS_and_signal_read":True,"verified_range_count":len(chunks),"signal_bytes":sum(map(len,chunks)),
                "sha256_signal_offsets":digest,"sha256_native_range_bodies_in_aperture_order":sha256(b"".join(chunks)).hexdigest(),
                "actual_PVP_UTC":clock,"range_Doppler_shape":list(rd["power"].shape),"computation_checks":rd["aq"],
                "power_finite_nonzero_coefficients":int(np.count_nonzero(np.isfinite(rd["power"])&(rd["power"]>0))),
                "planned_modeled_common_water_km2_prior_to_signal":config["area_common_modeled_core_km2"]}
    finally:
        source.close()


def nominal_refs(rows, source, exact_clock):
    with requests.get(source,auth=lambda r:r,stream=True,timeout=(6,12),allow_redirects=False) as r:
        data = r.raw.read(24001,decode_content=True)
        assert r.status_code==200 and len(data)<=24000
    poly = shape(json.loads(data)["geometry"])
    west,south,east,north = poly.bounds
    center = pd.Timestamp(exact_clock[1])
    dt = pd.to_datetime(rows.timestamp,utc=True)
    delta = (dt-center).dt.total_seconds()
    sub = rows.loc[delta.abs().le(180)&rows.lat.between(south-.018,north+.018)&rows.lon.between(west-.018,east+.018)].copy()
    sub["seconds"] = delta.loc[sub.index]
    refs = defaultdict(set)
    for m,k in sub.groupby("mmsi"):
        if k.vessel_type.nunique()!=1 or not k.vessel_type.between(70,89).all():
            continue
        q = k.drop_duplicates(["seconds","lon","lat"]).sort_values("seconds")
        if q.seconds.duplicated().any():
            continue
        near = q.iloc[np.abs(q.seconds).argmin()]
        if abs(near.seconds)<=30 and poly.covers(Point(near.lon,near.lat)):
            refs["nearest_30s"].add(m)
        low,high = q[q.seconds<0],q[q.seconds>0]
        if len(low) and len(high):
            a,b=low.iloc[-1],high.iloc[0]
            fraction = -a.seconds/(b.seconds-a.seconds)
            point=Point(a.lon+(b.lon-a.lon)*fraction,a.lat+(b.lat-a.lat)*fraction)
            if poly.covers(point):
                for cut in (60,120):
                    if max(-a.seconds,b.seconds)<=cut:
                        refs[f"interpolated_{cut}s"].add(m)
        for _, report in q.iterrows():
            if pd.Timestamp(exact_clock[0])<=(center+pd.to_timedelta(report.seconds,unit="s"))<=pd.Timestamp(exact_clock[-1]):
                if poly.covers(Point(report.lon,report.lat)):
                    refs["direct_actual_9ms_aperture"].add(m)
    return {"STAC_receipt":{"source":source,"bytes":len(data),"sha256":sha256(data).hexdigest()},
            "bounded_eligible_source_rows":len(sub),"nominal_scope_counts":{k:len(refs[k]) for k in
            ("direct_actual_9ms_aperture","nearest_30s","interpolated_60s","interpolated_120s")}}


def attach_prior_reference(reference):
    payload = PRIOR_AIS.read_bytes()
    prior = json.loads(payload)
    reference["previous_conservative_modeled_water_support"] = prior["counts"]
    reference["previous_source_receipt_sha256"] = sha256(payload).hexdigest()


def run():
    config = json.loads(ADMISSION.read_bytes())
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = pool.submit(ais_member)
        radar = recorded_aperture(config)
        print("Verified 64 public native FX byte ranges, exact epoch and differential Doppler transform",flush=True)
        rows, reference = pending.result()
    if rows is not None:
        reference.update(nominal_refs(rows,config["stac"],radar["actual_PVP_UTC"]))
    attach_prior_reference(reference)
    return {"radiometric_access_and_differential_RD":radar,"independent_reference_audit":reference,
            "scope":"civil public X-band phase history access with separate sparse AIS scope; no vessel echo claimed",
            "score_status":"unscored"}


if __name__=="__main__":
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("receipt",type=Path)
    args=options.parse_args()
    args.receipt.write_text(json.dumps(run(),indent=2)+"\n",encoding="utf-8")
