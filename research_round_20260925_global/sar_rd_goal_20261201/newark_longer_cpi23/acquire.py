"""Acquire only the two predeclared lobes bracketing the verified 64-pulse ordinary historical data."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
from threading import Lock

import numpy as np
import requests

HERE=Path(__file__).resolve().parent
PUB=HERE.parent;BASE=PUB.parent;DATA=BASE/HERE.name
OLD=BASE/"newark_january_search";CACHED=OLD/"cphd_ranges"
NATIVE=PUB/"phase_history_rd"
sys.path.insert(0,str(NATIVE))
import sample

LOCK="ab66ed5a032fe30c9ce6bb9e92dea8bbcc9a70c3fe0f04086de7f453ed64c834"
WINDOW=32674
ROW=500000
CAP=110*2**20
COUNT=256
READ=lambda path:json.loads(path.read_bytes())
OUT=DATA/"ordinary_ranges"

class DataFile:
    def __init__(self):
        receipt=READ(CACHED/"object.json")
        self.size,self.etag,self.url=(receipt[k] for k in ("size","etag","url"))
    def part(self,start,n):
        """Exact cached subrange; never performs network I/O."""
        out=[];target=start+n
        paths=list(CACHED.glob("*.bin"))+list(OUT.glob("*.bin"))
        spans=sorted((int(path.stem.split("_")[0]),path.stat().st_size,path) for path in paths)
        while start<target:
            found=next(((base,length,path) for base,length,path in spans if base<=start<base+length),None)
            if found is None:raise ValueError("Missing ordinary source interval")
            base,length,path=found
            want=min(base+length,target)-start
            with path.open("rb") as f:
                f.seek(start-base);data=f.read(want)
            assert len(data)==want
            out.append(data);start+=want
        return b"".join(out)

def layout():
    src=DataFile()
    meta=sample.metadata(src)
    channel,fields=sample.pvp_array(src,meta,WINDOW-96,256)
    assert meta[4]=="CF8" and int(channel.findtext("NumSamples"))*8==ROW
    assert all(np.isfinite(v).all() for v in fields.values())
    assert np.all(np.diff(fields["TxTime"])>0) and np.all(fields["FX2"]>fields["FX1"]) and np.all(fields["SCSS"]>0)
    assert "SIGNAL" not in fields or np.all(fields["SIGNAL"]==1)
    base=meta[2]["SIGNAL"][0]+int(channel.findtext("SignalArrayByteOffset"))+WINDOW*ROW
    known=CACHED/f"{base}_{64*ROW}.bin"
    assert known.is_file() and known.stat().st_size==64*ROW and READ(PUB/"newark_january_search/plane.json")["first_vector_index"]==WINDOW
    return src,meta,base,fields

def fetch():
    OUT.mkdir(exist_ok=True,parents=True)
    assert sha256((OLD/"water_blind.npz").read_bytes()).hexdigest()==LOCK
    source,meta,base,fields=layout()
    # Each range is 8 original pulses. Existing 64-pulse center is read locally.
    begins=[base+i*ROW for i in list(range(-96,0,8))+list(range(64,160,8))]
    size=8*ROW
    meter=OUT/"allocated_bytes.json"; mutex=Lock()
    def get(start):
        target=OUT/f"{start}_{size}.bin";stamp=target.with_suffix(".json")
        if target.exists() and stamp.exists():
            data=target.read_bytes();r=READ(stamp)
            assert len(data)==size and sha256(data).hexdigest()==r["sha256"] and r["etag"]==source.etag
            return
        for attempt in range(2):
            with mutex:
                total=READ(meter)["requested_upper_bound"] if meter.exists() else 0
                if total+size>CAP:raise ValueError("Predeclared source byte bound exhausted")
                temp=meter.with_suffix(".part");temp.write_text(json.dumps({"requested_upper_bound":total+size}));temp.replace(meter)
            try:
                end=start+size-1
                with requests.get(source.url,headers={"Range":f"bytes={start}-{end}","If-Match":source.etag,"Accept-Encoding":"identity"},auth=lambda r:r,stream=True,timeout=(12,55)) as response:
                    response.raise_for_status()
                    assert response.status_code==206 and response.headers["Content-Range"]==f"bytes {start}-{end}/{source.size}" and response.headers["ETag"]==source.etag
                    data=response.raw.read(size+1);assert len(data)==size
                break
            except requests.RequestException:
                if attempt:raise
                time.sleep(1)
        temp=target.with_suffix(".part");temp.write_bytes(data);temp.replace(target)
        stamp.write_text(json.dumps({"sha256":sha256(data).hexdigest(),"etag":source.etag}),encoding="utf8")
    with ThreadPoolExecutor(max_workers=6) as pool:list(pool.map(get,begins))
    assert len(begins)==24
    receipt=dict(new_unique_echo_bytes=len(begins)*size,reused_signal_bytes=64*ROW,server_etag=source.etag,
        network_requested_payload_upper_bound=READ(meter)["requested_upper_bound"],source=source.url,byte_budget=CAP,exact_disjoint_range_count=len(begins),
        rows_per_window=[64,128,256],source_samples_per_row=ROW//8,old_blind_sha256=LOCK,
        archive_binding="Each new byte interval received a matching HTTP 206 Content-Range and original object ETag.")
    (HERE/"source.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf8")
if __name__=="__main__":fetch()
