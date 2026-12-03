"""Authenticate NOAA morning timestamps and run memory-only spatial/identity projection."""
from datetime import datetime,timedelta
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
from urllib3.exceptions import HTTPError

HERE=Path(__file__).resolve().parent
PUBLIC=HERE.parent
sys.path.insert(0,str(PUBLIC/"charleston_all_ais_aug26_projected"))
import read_missing_groups as resumed
from read_aug26 import sparse

# A new process uses the proven exact-range reader only with these immutable product values.
DAY="2024-08-11"
STEM="CAPELLA_C14_SS_CPHD_HH_20240811040843_20240811040855"
CENTER="2024-08-11T04:08:51.251893227Z"
ETAG="0x8DDB01C58C727DB"
SIZE=316_636_164
COLUMNS=("base_date_time","geometry","mmsi","vessel_type")
GROUPS=tuple(range(10))
MAX_COLUMNS=197_448_907
MAXIMUM_WALL_SECONDS=960
BODY_DEADLINE=900
sparse.SIZE=SIZE
sparse.ETAG=ETAG


def verified_source():
    prior=PUBLIC/"charleston_all_ais_aug11"
    exact=json.loads((prior/"geoparquet_footer.json").read_bytes())["daily_paths"]
    plan=json.loads((prior/"geoparquet_page_probe.json").read_bytes())["daily_paths"]
    expected=next(f for f in exact if f["day"]==DAY)
    offsets=next(f for f in plan if f["day"]==DAY)
    exp_case=next(c for c in expected["cases"] if c["acquisition_utc_center"]==CENTER)
    if (expected["etag"],expected["object_bytes"],tuple(exp_case["retained_row_groups"]))!=(ETAG,SIZE,GROUPS):
        raise ValueError("Prior morning NOAA product identity or scope differs")
    errors=[]
    for proxy in (False,True,False):
        try:
            with requests.Session() as session:
                session.trust_env=proxy
                md,size,tag,footer=sparse.footer(session,expected["url"])
            break
        except (requests.RequestException,HTTPError,TimeoutError) as exc:
            errors.append(type(exc).__name__)
    else:
        raise TimeoutError(f"Could not authenticate the official morning footer: {errors}")
    if (tag,size,footer,md.num_rows,md.num_row_groups)!=(ETAG,SIZE,expected["footer_bytes"],expected["rows"],expected["groups"]):
        raise ValueError("Verified NOAA footer no longer immutable")
    selected=[]
    modern=datetime.fromisoformat(CENTER[:26])
    left,right=modern-timedelta(seconds=180),modern+timedelta(seconds=180)
    time_col=md.schema.names.index("base_date_time")
    ranges=[]
    for i in GROUPS:
        row=md.row_group(i)
        stat=row.column(time_col).statistics
        if stat is None or not stat.has_min_max or (stat.min<=right and left<=stat.max):
            selected.append(i)
        for name in COLUMNS:
            column=row.column(md.schema.names.index(name))
            starts=[column.data_page_offset]
            if column.has_dictionary_page:
                starts.append(column.dictionary_page_offset)
            a=min(starts)
            p=sparse.Part(i,name,a,a+column.total_compressed_size)
            old=offsets["groups"][str(i)]["columns"][name]
            if (p.start,p.stop,column.compression)!=(old["start"],old["end_inclusive"]+1,old["compression"]):
                raise ValueError("At least one of 40 projected chunks differs from prior immutable footer")
            ranges.append(p)
    ranges.sort(key=lambda p:p.start)
    if tuple(selected)!=GROUPS or sum(x.length for x in ranges)!=MAX_COLUMNS or any(a.stop>b.start for a,b in zip(ranges,ranges[1:])):
        raise ValueError("Projected source scope or byte budget is invalid")
    return expected["url"],md,ranges,errors


def projected_file(spans,metadata):
    return pq.ParquetFile(sparse.SparseFile([(0,b"PAR1"),*spans],SIZE),metadata=metadata,
                          pre_buffer=False,page_checksum_verification=True)


def stage_json(name,data):
    with (HERE/name).open("x",encoding="utf-8",newline="\n") as f:
        f.write(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n")


def count_time(payload,groups):
    center=pd.Timestamp(CENTER).tz_localize(None)
    left=(center-pd.Timedelta(seconds=180)).to_datetime64()
    right=(center+pd.Timedelta(seconds=180)).to_datetime64()
    positions,summaries={},{}
    for g in groups:
        base=missing=0
        selected,stamps=[],[]
        for batch in payload.iter_batches(batch_size=65536,row_groups=[g],columns=["base_date_time"],use_threads=False):
            dates=batch.column(0).to_numpy(zero_copy_only=False).astype("datetime64[ns]")
            keep=np.flatnonzero((left<=dates)&(dates<=right))
            if len(keep):
                selected.append(keep+base)
                stamps.append(dates[keep].copy())
            base+=len(dates)
            missing+=int(np.isnat(dates).sum())
        if base!=payload.metadata.row_group(g).num_rows:
            raise ValueError("Authenticated timestamp did not cover the declared row-group length")
        ix=np.concatenate(selected) if selected else np.array([],dtype=np.int64)
        tt=np.concatenate(stamps) if stamps else np.array([],dtype="datetime64[ns]")
        positions[g]=(ix,tt)
        summaries[str(g)]=dict(rows_decoded=base,time_window_rows=len(ix),missing_timestamps=missing)
    return positions,summaries


def run():
    start=time.monotonic()
    cutoff=start+BODY_DEADLINE
    result=dict(acquisition=STEM,center_utc=CENTER,source_etag=ETAG,
                source_groups=list(GROUPS),maximum_projected_bytes=MAX_COLUMNS,wall_budget_seconds=MAXIMUM_WALL_SECONDS,
                original_ais_rows_written=0,radar_signal_bytes_read=0,formal_confirmation_scored=False,
                complete_admission_reference_scope=False)
    stage=None
    try:
        url,metadata,plan,errors=verified_source()
        result.update(url=url,footer_access_retries=errors)
        stage=dict(source_etag=ETAG,transport={},time_counts={},fully_authenticated_time_scope=False)
        pieces=[p for p in plan if p.col=="base_date_time"]
        resumed.TARGET_BYTES=sum(p.length for p in pieces)
        resumed.DEADLINE=min(260,int(cutoff-time.monotonic()))
        print(f"Verified morning NOAA footer and all candidate groups. Now reading {resumed.TARGET_BYTES} B of time columns.",flush=True)
        known,spans=resumed.fetch(url,pieces,stage["transport"])
        positions,stats=count_time(projected_file(spans,metadata),sorted(p.group for p in known))
        stage["time_counts"]=stats
        stage["fully_authenticated_time_scope"]=len(known)==len(GROUPS) and not any(x["missing_timestamps"] for x in stats.values())
        stage["active_groups"]=sorted((g for g,(ix,_) in positions.items() if len(ix)),
                                       key=lambda g:-len(positions[g][0]))
        stage_json("time_stage.json",stage)
        stage=None
        del spans
        print(f"Morning time gate {stats}",flush=True)
        if len(known)!=len(GROUPS) or any(x["missing_timestamps"] for x in stats.values()):
            raise TimeoutError("All ten complete time columns are needed for full reference scope")
        from morning_projection import spatial_and_identity
        result.update(spatial_and_identity(url,metadata,plan,positions,cutoff))
    except (ValueError,OSError,requests.RequestException,HTTPError,ImportError) as exc:
        if stage is not None and not (HERE/"time_stage.json").exists():
            stage_json("time_stage.json",stage)
        result["terminal"]=dict(type=type(exc).__name__,reason=str(exc)[:170] if isinstance(exc,(TimeoutError,ImportError)) else "")
    result["total_elapsed_seconds"]=round(time.monotonic()-start,3)
    return result


if __name__=="__main__":
    report=run()
    stage_json("result.json",report)
    print(json.dumps(report,allow_nan=False),flush=True)
    sys.exit("terminal" in report)
