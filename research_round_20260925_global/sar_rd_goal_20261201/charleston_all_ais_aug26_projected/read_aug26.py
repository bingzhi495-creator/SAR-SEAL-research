"""Repeat the verified sparse NOAA transport on one fixed Aug26 evening scene."""
from datetime import datetime, timedelta
import json
from pathlib import Path
import sys
import time

import pyarrow.parquet as pq
import requests
from urllib3.exceptions import HTTPError

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
PRIOR = PUBLIC / "charleston_all_ais_aug11"
sys.path.insert(0, str(PUBLIC / "charleston_all_ais_projected_read"))

import projected_read as sparse

DAY = "2024-08-26"
STEM = "CAPELLA_C09_SS_CPHD_HH_20240826182039_20240826182056"
CENTER = "2024-08-26T18:20:47.589391630Z"
SIZE = 309_501_724
ETAG = "0x8DDB01C2FC0C939"
GROUPS = (6, 7, 8, 9)
BODY_BYTES = 73_676_362
BODY_TIMEOUT_SECONDS = 540

# One independent process uses the exact new object for the proven HTTP reader.
sparse.SIZE = SIZE
sparse.ETAG = ETAG
sparse.MAX_BYTES = BODY_BYTES


def verified_source():
    records = json.loads((PRIOR/"geoparquet_footer.json").read_bytes())["daily_paths"]
    day = next(d for d in records if d["day"]==DAY)
    cases = next(c for c in day["cases"] if c["acquisition_utc_center"]==CENTER)
    prior = json.loads((PRIOR/"geoparquet_page_probe.json").read_bytes())["daily_paths"]
    plan = next(p for p in prior if p["day"]==DAY)
    if (day["object_bytes"], day["etag"], tuple(cases["retained_row_groups"]), cases["projected_total_bytes"]) != (SIZE,ETAG,GROUPS,BODY_BYTES):
        raise ValueError("Prior exact footer witness differs")
    errors = []
    for proxy in (False, True, False):
        try:
            with requests.Session() as session:
                session.trust_env = proxy
                md, size, tag, footer_len = sparse.footer(session,day["url"])
            break
        except (requests.RequestException,HTTPError,TimeoutError) as exc:
            errors.append(type(exc).__name__)
    else:
        raise TimeoutError(f"Fixed NOAA source footer unavailable: {errors}")
    values=(size,tag,footer_len,md.num_rows,md.num_row_groups)
    if values!=(SIZE,ETAG,day["footer_bytes"],day["rows"],day["groups"]):
        raise ValueError("Live official object or footer differs")
    center=datetime.fromisoformat(CENTER[:26])
    left,right=center-timedelta(seconds=180),center+timedelta(seconds=180)
    time_col=md.schema.names.index("base_date_time")
    valid=[]
    for group in range(md.num_row_groups):
        stat=md.row_group(group).column(time_col).statistics
        if stat is None or not stat.has_min_max or (stat.min<=right and left<=stat.max):
            valid.append(group)
    if tuple(valid)!=GROUPS:
        raise ValueError("The registered time range now selects different row groups")
    chunks=[]
    for i in GROUPS:
        group=md.row_group(i)
        for name in sparse.COLUMNS:
            col=group.column(md.schema.names.index(name))
            offsets=[col.data_page_offset]
            if col.has_dictionary_page:
                offsets.append(col.dictionary_page_offset)
            start=min(offsets)
            item=sparse.Part(i,name,start,start+col.total_compressed_size)
            expected=plan["groups"][str(i)]["columns"][name]
            if (item.start,item.stop,col.compression)!=(expected["start"],expected["end_inclusive"]+1,expected["compression"]):
                raise ValueError("A projected column extent differs from the official prior footer")
            chunks.append(item)
    chunks.sort(key=lambda p:p.start)
    if sum(p.length for p in chunks)!=BODY_BYTES or any(a.stop>b.start for a,b in zip(chunks,chunks[1:])):
        raise ValueError("Invalid projected source extent or byte budget")
    return day["url"],md,chunks,errors


def run():
    t0=time.monotonic()
    result=dict(day=DAY,acquisition=STEM,etag=ETAG,transport=dict(requests=0),
                formal_confirmation_scored=False,original_ais_rows_written=0,radar_signal_bytes_read=0)
    try:
        url,md,planned,errors=verified_source()
        result.update(url=url,footer_access_retries=errors,projection_groups=list(GROUPS),
                      projected_column_bytes=BODY_BYTES,transport_deadline_seconds=BODY_TIMEOUT_SECONDS)
        print(f"Verified fixed source and {BODY_BYTES} column bytes across {len(GROUPS)} groups",flush=True)
        ready,spans=sparse.transport(url,planned,result["transport"],limit=BODY_TIMEOUT_SECONDS)
        if not ready:
            raise TimeoutError("No full column completed the projected transport")
        from aug26_score import score
        payload=pq.ParquetFile(sparse.SparseFile([(0,b"PAR1"),*spans],SIZE),metadata=md,
                               pre_buffer=False,page_checksum_verification=True)
        result.update(score(payload,ready))
    except (ValueError,OSError,requests.RequestException,HTTPError,ImportError) as exc:
        result["terminal"]=dict(type=type(exc).__name__,reason=str(exc)[:150] if isinstance(exc,(TimeoutError,ImportError)) else "")
    result["total_elapsed_seconds"]=round(time.monotonic()-t0,3)
    return result


if __name__=="__main__":
    aggregate=run()
    with (HERE/"projected_result.json").open("x",encoding="utf-8",newline="\n") as output:
        output.write(json.dumps(aggregate,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps(aggregate,allow_nan=False),flush=True)
    sys.exit("terminal" in aggregate)
