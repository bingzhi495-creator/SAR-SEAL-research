"""One bounded retry of the Charleston Aug11 AIS CRC member, without science reads."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
import struct
from threading import Lock,local
import time
import zlib

import numpy as np
import pyarrow.parquet as pq
import requests
from urllib3.exceptions import HTTPError

from admit import DAYS,capella,independent_chart,intake_case,preflight,usgs_water,write

HERE=Path(__file__).resolve().parent
DAY="2024-08-11"
ARCHIVE="https://zenodo.org/records/22169952/files/national_port_ais_2024.zip"
MIRROR="https://zenodo.org/api/records/23943768/files/national_port_ais_2024.zip/content"
ARCHIVE_SIZE=521436964
MEMBER="year=2024/month=08/pings_2024-08-11.parquet"
SPAN_WIDTH=65536

def read_ais():
    loc,packed,plain,crc=DAYS[DAY]
    start=loc+105
    latch=Lock()
    thread=local()
    t0=time.monotonic()
    cutoff=t0+100
    tally=dict(requests=0,unique_body_bytes=0,complete_ranges=0,span_width=SPAN_WIDTH,body_cap_bytes=packed+73)

    def span(first,stop):
        payload=bytearray()
        if not hasattr(thread,"session"):
            thread.session=requests.Session()
            thread.session.trust_env=False
        for attempt in range(2):
            if time.monotonic()>=cutoff:
                break
            begin=first+len(payload)
            byte_range=f"{begin}-{stop}"
            url=ARCHIVE if attempt==0 else MIRROR
            params=dict(download=1,verified_segment=byte_range) if attempt==0 else {"range_key":byte_range}
            with latch:
                tally["requests"]+=1
            try:
                with thread.session.get(url,params=params,stream=True,timeout=(5,9),allow_redirects=False,
                     headers={"Range":"bytes="+byte_range,"Accept-Encoding":"identity"}) as r:
                    if r.status_code!=206 or r.headers.get("Content-Range")!=f"bytes {byte_range}/{ARCHIVE_SIZE}":
                        continue
                    for block in r.iter_content(4096):
                        if len(payload)+len(block)>stop-first+1:
                            raise ValueError("AIS span exceeded the exact interval")
                        payload.extend(block)
                        with latch:
                            tally["unique_body_bytes"]+=len(block)
                        if len(payload)==stop-first+1 or time.monotonic()>=cutoff:
                            break
            except (requests.RequestException,HTTPError):
                continue
            if len(payload)==stop-first+1:
                with latch:
                    tally["complete_ranges"]+=1
                return bytes(payload)
        raise TimeoutError(f"Aug11 AIS exact span incomplete, collected {len(payload)} of {stop-first+1} bytes")

    try:
        header=span(loc,loc+72)
        assert header[:4]==b"PK\x03\x04" and struct.unpack_from("<H",header,8)[0]==8
        a,b=struct.unpack_from("<2H",header,26)
        assert header[30:30+a].decode()==MEMBER and loc+30+a+b==start
        parts=[(i,min(start+packed,i+SPAN_WIDTH)-1) for i in range(start,start+packed,SPAN_WIDTH)]
        with ThreadPoolExecutor(6) as pool:
            payload=b"".join(pool.map(lambda interval:span(*interval),parts))
        assert len(payload)==packed
        record=zlib.decompress(payload,-15)
        assert len(record)==plain and zlib.crc32(record)==int(crc,16)
        fields=["mmsi","timestamp","lon","lat","vessel_type","sog","source_file"]
        frame=pq.ParquetFile(BytesIO(record)).read(columns=fields).to_pandas()
        assert len(frame)==145875 and set(frame.source_file)=={"ais-2024-08-11.csv.zst"}
        return frame,dict(**tally,status="complete CRC verified",crc=crc,day=DAY,rows=len(frame),
                          body_bounds=[start,start+packed-1],elapsed_seconds=time.monotonic()-t0)
    except (AssertionError,ValueError,TimeoutError,zlib.error) as error:
        return None,dict(**tally,terminal=type(error).__name__,elapsed_seconds=time.monotonic()-t0)
    finally:
        assert tally["unique_body_bytes"]<=tally["body_cap_bytes"]

def run():
    capella.CENSUS["Charleston"]=32617
    original=HERE/"admission.json"
    earlier=json.loads(original.read_bytes())
    cases=[row for row in earlier["case_results"] if DAY in row["pvp_utc"][0]]
    statuses=[]
    with ThreadPoolExecutor(5) as pool:
        shoreline=pool.submit(usgs_water)
        chart=pool.submit(independent_chart)
        reference=pool.submit(read_ais)
        # The same code takes public geometry, but the CRC day receipt here uses a separate bounded reader.
        jobs=[pool.submit(intake_case,row["port"],row["stem"],shoreline,reference) for row in cases]
        ready=[(known,job.result()) for known,job in zip(cases,jobs,strict=True)]
        _,receipt=reference.result()
        print("CRC",json.dumps(receipt,allow_nan=False),flush=True)
        current,noaa=chart.result()
    for previous,(state,footprint,region,project,frame) in ready:
        for key in ("etag","pvp_utc","modeled_water_centers","modeled_water_area_km2","modeled_max_hann_fwhm_m",
                    "planned_exact_offsets_sha256","planned_range_count","planned_range_bytes_each","official_cphd_total_bytes"):
            if key in state:
                assert state[key]==previous[key],key
        if current is not None and region is not None:
            common=region.intersection(current)
            state["NOAA_USGS_overlap_km2"]=common.area/1e6
            if frame is not None:
                state["NOAA_USGS_counts"]=preflight.counts(frame,footprint,common,project,state["pvp_utc"])
        if "USGS_counts" in state:
            state["proposal_only"]=state["USGS_counts"]["distinct_tight_common_water"]>=4 and state["modeled_max_hann_fwhm_m"]<=24
        print("CASE",json.dumps(state,allow_nan=False),flush=True)
        statuses.append(state)
    write("aug11_replay.json",dict(case_results=statuses,one_corrected_member_read=receipt,
              previous_failed_member_attempts_sha256=preflight.hashlib.sha256(original.read_bytes()).hexdigest(),
              NOAA_independent_route=noaa,
              new_signal_bytes=0,
              recorded_cumulative_AIS_bytes=earlier["ais_total_body_bytes"]+receipt["unique_body_bytes"]))

if __name__=="__main__":
    run()
