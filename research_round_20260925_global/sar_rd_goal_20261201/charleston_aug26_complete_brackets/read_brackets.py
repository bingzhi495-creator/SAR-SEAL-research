"""Complete all original NOAA vessel-type bracket evidence without persisting point data."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
from urllib3.exceptions import HTTPError

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "charleston_all_ais_aug26_projected"
sys.path.insert(0,str(PREV))
from read_aug26 import verified_source, CENTER, ETAG, GROUPS, SIZE, STEM, sparse
import read_missing_groups as resumed

MAXIMUM_BYTES=70_340_289
MAX_TRANSFER_WALL_SECONDS=545
TEMPORAL_BUDGET=180
COLUMNS=("base_date_time","geometry","mmsi","vessel_type")


def projected_file(spans,metadata):
    return pq.ParquetFile(sparse.SparseFile([(0,b"PAR1"),*spans],SIZE),
                          metadata=metadata,pre_buffer=False,page_checksum_verification=True)


def time_gate(file,groups):
    center=pd.Timestamp(CENTER).tz_localize(None)
    start=(center-pd.Timedelta(seconds=180)).to_datetime64()
    stop=(center+pd.Timedelta(seconds=180)).to_datetime64()
    summary={}
    for group in groups:
        scanned,matched,nat=0,0,0
        for batch in file.iter_batches(batch_size=65536,row_groups=[group],
                                       columns=["base_date_time"],use_threads=False):
            dates=batch.column(0).to_numpy(zero_copy_only=False).astype("datetime64[ns]")
            scanned+=len(dates)
            matched+=int(((start<=dates)&(dates<=stop)).sum())
            nat+=int(np.isnat(dates).sum())
        if scanned!=file.metadata.row_group(group).num_rows:
            raise ValueError("The authenticated time column did not decode every row")
        summary[str(group)]=dict(rows_decoded=scanned,time_window_rows=matched,missing_timestamps=nat)
    return summary


def transfer(url,plan,receipt,cutoff,seconds=None):
    remaining=int(cutoff-time.monotonic())
    if remaining<=0:
        raise TimeoutError("Fixed transfer deadline reached before a stage could start")
    resumed.DEADLINE=remaining if seconds is None else min(remaining,seconds)
    resumed.TARGET_BYTES=sum(p.length for p in plan)
    return resumed.fetch(url,plan,receipt)


def run():
    started=time.monotonic()
    cutoff=started+MAX_TRANSFER_WALL_SECONDS
    result=dict(acquisition=STEM,center_utc=CENTER,source_etag=ETAG,scope_groups=list(GROUPS),
                no_sog_projected_maximum_bytes=MAXIMUM_BYTES,transport_global_deadline_seconds=MAX_TRANSFER_WALL_SECONDS,
                timestamp_transfer={},active_group_transfer={},original_ais_rows_written=0,radar_signal_bytes_read=0,
                formal_confirmation_scored=False,full_bracket_reference_scope=False)
    try:
        url,metadata,prior,errors=verified_source()
        result.update(url=url,footer_access_retries=errors)
        plan=[p for p in prior if p.col in COLUMNS]
        if len(plan)!=16 or sum(p.length for p in plan)!=MAXIMUM_BYTES:
            raise ValueError("The full scoped 4-column plan differs from the verified older receipt")
        time_plan=[p for p in plan if p.col=="base_date_time"]
        print(f"Verified official scope. Reading all 4 time columns, {sum(p.length for p in time_plan)} B.",flush=True)
        known,first=transfer(url,time_plan,result["timestamp_transfer"],cutoff,TEMPORAL_BUDGET)
        if len(known)!=len(GROUPS):
            raise TimeoutError("Some of the four relevant date-time columns did not finish")
        times=time_gate(projected_file(first,metadata),GROUPS)
        result["complete_time_gate"]=times
        active=[g for g in GROUPS if times[str(g)]["time_window_rows"] or times[str(g)]["missing_timestamps"]]
        result["time_matching_groups"]=active
        resolve=[p for p in plan if p.group in active and p.col!="base_date_time"]
        print(f"Authenticated whole-group time counts {times}. Next projection {sum(p.length for p in resolve)} B.",flush=True)
        ready,second=transfer(url,resolve,result["active_group_transfer"],cutoff) if resolve else ([],[])
        if len(ready)!=len(resolve):
            raise TimeoutError("One or more active-group geometry or identity columns were incomplete")
        from bracket_score import score
        result.update(score(projected_file([*first,*second],metadata),times,active))
    except (ValueError,OSError,requests.RequestException,HTTPError,ImportError) as exc:
        result["terminal"]=dict(type=type(exc).__name__,reason=str(exc)[:160] if isinstance(exc,(TimeoutError,ImportError)) else "")
    result["total_elapsed_seconds"]=round(time.monotonic()-started,3)
    return result


if __name__=="__main__":
    record=run()
    with (HERE/"bracket_result.json").open("x",encoding="utf-8",newline="\n") as f:
        f.write(json.dumps(record,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps(record,allow_nan=False),flush=True)
    sys.exit("terminal" in record)
