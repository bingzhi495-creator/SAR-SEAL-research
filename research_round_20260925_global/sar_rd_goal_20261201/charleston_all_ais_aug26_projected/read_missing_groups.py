"""Target the still unverified Aug26 18:20 local geometry in row groups 8 and 9."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
from pathlib import Path
import sys
import time

import pyarrow.parquet as pq
import requests
from urllib3.exceptions import HTTPError

from read_aug26 import SIZE, STEM, CENTER, ETAG, sparse, verified_source

HERE=Path(__file__).resolve().parent
GROUPS=(8,9)
COLUMNS=("base_date_time","geometry","mmsi","vessel_type")
TARGET_BYTES=29_381_762
DEADLINE=330


def fetch(url,chunks,receipt):
    started=time.monotonic()
    cutoff=started+DEADLINE
    rank={c:i for i,c in enumerate(COLUMNS)}
    pieces=[sparse.Part(p.group,p.col,i,min(p.stop,i+sparse.SPAN))
            for p in sorted(chunks,key=lambda p:(rank[p.col],p.group))
            for i in range(p.start,p.stop,sparse.SPAN)]
    kept={p.start:bytearray() for p in pieces}
    counts=Counter()
    signature={p.start:p for p in pieces}
    submitted=0
    last_notice=0
    recovered=0
    with ThreadPoolExecutor(sparse.WORKERS) as pool:
        for turn in range(2):
            if time.monotonic()>=cutoff:
                break
            ranges={p.start:sparse.Part(p.group,p.col,p.start+len(kept[p.start]),p.stop)
                    for p in pieces if len(kept[p.start])<p.length}
            if not ranges:
                break
            pending={pool.submit(sparse.get_exact,url,part,cutoff):token for token,part in ranges.items()}
            for f in as_completed(pending):
                origin=pending[f]
                part,data,n,why=f.result()
                if part.start!=origin+len(kept[origin]) or len(kept[origin])+len(data)>signature[origin].length:
                    raise ValueError("A resumed range crossed its verified source bounds")
                kept[origin].extend(data)
                submitted+=n
                counts.update(why)
                if turn:
                    recovered+=len(data)
                accepted=sum(map(len,kept.values()))
                if accepted>=last_notice+1_048_576:
                    last_notice=accepted
                    print(f"Accepted {accepted} authenticated targeted bytes",flush=True)
    parts=[]
    healthy=[]
    for chunk in chunks:
        cells=[p for p in pieces if chunk.start<=p.start<chunk.stop]
        full=sum(len(kept[p.start]) for p in cells)
        parts.append(dict(group=chunk.group,column=chunk.col,expected_bytes=chunk.length,
                          accepted_bytes=full,complete=full==chunk.length))
        if full==chunk.length:
            healthy.append(chunk)
    total=sum(map(len,kept.values()))
    receipt.update(accepted_bytes=total,expected_bytes=TARGET_BYTES,requests=submitted,
                   bytes_recovered_from_second_pass=recovered,
                   elapsed_seconds=round(time.monotonic()-started,3),range_errors=dict(counts),
                   complete=total==TARGET_BYTES,parts=parts)
    spans=[(p.start,kept[p.start]) for p in pieces if any(c.start<=p.start<c.stop for c in healthy)]
    return healthy,spans


def run():
    start=time.monotonic()
    result=dict(acquisition=STEM,clock_center_utc=CENTER,etag=ETAG,transport={},targeted_groups=list(GROUPS),
                original_ais_rows_written=0,radar_signal_bytes_read=0,formal_confirmation_scored=False,
                admission_bracketing_complete=False)
    try:
        url,md,planned,retries=verified_source()
        target=[p for p in planned if p.group in GROUPS and p.col in COLUMNS]
        if len(target)!=8 or sum(p.length for p in target)!=TARGET_BYTES:
            raise ValueError("The targeted projection does not match the fixed receipt")
        result.update(url=url,footer_access_retries=retries)
        print(f"Confirmed {TARGET_BYTES} column bytes for groups 8/9, omitting SOG",flush=True)
        have,spans=fetch(url,target,result["transport"])
        if not have:
            raise TimeoutError("No targeted column finished")
        from targeted_score import score
        read=pq.ParquetFile(sparse.SparseFile([(0,b"PAR1"),*spans],SIZE), metadata=md,
                            pre_buffer=False,page_checksum_verification=True)
        result.update(score(read,have))
    except (ValueError,OSError,requests.RequestException,HTTPError,ImportError) as exc:
        result["terminal"]=dict(type=type(exc).__name__,reason=str(exc)[:150] if isinstance(exc,(TimeoutError,ImportError)) else "")
    result["total_elapsed_seconds"]=round(time.monotonic()-start,3)
    return result


if __name__=="__main__":
    out=run()
    with (HERE/"targeted_result.json").open("x",encoding="utf-8",newline="\n") as f:
        f.write(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps(out,allow_nan=False),flush=True)
    sys.exit("terminal" in out)
