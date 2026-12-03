"""Recover only the explicitly named NOAA ENC chart bodies, without radar or AIS calls."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import time

import requests
from urllib3.exceptions import HTTPError

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("capella_august_preflight",HERE/"preflight.py")
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
CHARTS=module.CHARTS
parse_chart=module.parse_chart
CHUNK=32768

def fetch(key,size):
    path=f"https://charts.noaa.gov/ENCs/{key}.zip"
    state=dict(key=key,source=path,expected=size,body_bytes=0,range_requests=0,exact_complete_spans=0)
    blocks=[]
    deadline=time.monotonic()+90
    with requests.Session() as session:
        session.trust_env=False
        for begin in range(0,size,CHUNK):
            last=min(size,begin+CHUNK)-1
            part=bytearray()
            for attempt in range(2):
                if time.monotonic()>=deadline:
                    break
                low=begin+len(part)
                span=f"{low}-{last}"
                state["range_requests"]+=1
                try:
                    with session.get(path,params={"section":span},headers={"Range":"bytes="+span,"Accept-Encoding":"identity"},
                                stream=True,timeout=(5,8),allow_redirects=False) as result:
                        state["status"]=result.status_code
                        if result.status_code!=206 or result.headers.get("Content-Range")!=f"bytes {span}/{size}":
                            return None,dict(**state,terminal="content_range_mismatch")
                        tag=result.headers.get("ETag")
                        if "etag" in state and state["etag"]!=tag:
                            return None,dict(**state,terminal="changed_source")
                        state["etag"]=tag
                        for item in result.iter_content(4096):
                            assert len(part)+len(item)<=last-begin+1
                            state["body_bytes"]+=len(item)
                            part.extend(item)
                            if len(part)==last-begin+1 or time.monotonic()>=deadline:
                                break
                    if len(part)==last-begin+1:
                        break
                except (requests.RequestException, HTTPError):
                    continue
            if len(part)!=last-begin+1:
                return None,dict(**state,terminal="incomplete_bounded_range")
            blocks.append(part)
            state["exact_complete_spans"]+=1
    data=b"".join(blocks)
    assert len(data)==size and state["body_bytes"]==size
    try:
        geom,receipt=parse_chart(key,data,path)
        state.update(sha256=sha256(data).hexdigest(),verified_chart=receipt)
        return geom,state
    except Exception as error:
        return None,dict(**state,terminal=type(error).__name__,error_detail=str(error)[:150])

def run():
    with ThreadPoolExecutor(3) as pool:
        jobs=[pool.submit(fetch,key,size) for key,size in CHARTS.items()]
        receipts=[]
        for future in as_completed(jobs):
            _,info=future.result()
            receipts.append(info)
            print("CHART",json.dumps(info,allow_nan=False),flush=True)
    with (HERE/"chart_recovery.json").open("x",encoding="utf8") as f:
        json.dump(dict(receiver="bounded exact chart-only transport, no AIS or radar",
                       total_consumed_body_bytes=sum(s["body_bytes"] for s in receipts),
                       receipts=sorted(receipts,key=lambda row:row["key"])),f,indent=2,sort_keys=True)
        f.write("\n")

if __name__=="__main__":
    run()
