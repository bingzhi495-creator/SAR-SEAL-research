"""Build and verify one complete historical NOAA object from the known local prefix."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from hashlib import sha256, md5
from base64 import b64encode
import json
import os
import time
import requests

HERE=Path(__file__).resolve().parent
BASE=Path(os.environ.get("SAR_RD_DATA_ROOT","D:/SAR_PUBLIC_RD_CONTINUATION_20261201"))
DATA=BASE/HERE.name
SOURCE="https://noaaocm.blob.core.windows.net/ais/csv2/csv2025/ais-2025-01-23.csv.zst"
PREFIX=BASE/"newark_january_reference/private/reference_work/savannah/noaa_first_32m.zst.part"
KNOWN="9a1e24d74a1fd65e30429a6cb72a3bbf625d81bf15607c920125b63d9c209d37"
TOTAL=201726149
CHUNK=4*1024**2


def digests(path):
    a=sha256();b=md5()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(2**20),b""):
            a.update(chunk);b.update(chunk)
    return a.hexdigest(),b64encode(b.digest()).decode()


def build():
    DATA.mkdir(exist_ok=True)
    final=DATA/"20250123.csv.zst"
    with requests.head(SOURCE,auth=lambda r:r,timeout=25) as h:
        h.raise_for_status()
        size=int(h.headers["Content-Length"]);etag=h.headers["ETag"];md5_b64=h.headers["Content-MD5"]
    assert size==TOTAL and digests(PREFIX)[0]==KNOWN and PREFIX.stat().st_size==32*2**20
    begins=list(range(PREFIX.stat().st_size,size,CHUNK))
    if not final.exists():
        partial=final.with_suffix(".part")
        done=DATA/"ranges";done.mkdir(exist_ok=True)
        if not partial.exists():
            with partial.open("wb") as f:
                f.write(PREFIX.read_bytes())
                f.truncate(size)
        def block(start):
            stop=min(start+CHUNK,size)-1
            marker=done/f"{start}.json"
            if marker.exists():
                r=json.loads(marker.read_bytes())
                with partial.open("rb") as f:
                    f.seek(start);b=f.read(stop-start+1)
                if sha256(b).hexdigest()==r["sha"] and r["etag"]==etag:
                    return
            for attempt in range(1):
                try:
                    with requests.get(SOURCE,params={"source_bytes":f"{start}-{stop}"},auth=lambda r:r,timeout=(12,45),stream=True,
                                      headers={"Range":f"bytes={start}-{stop}","Accept-Encoding":"identity","If-Match":etag,
                                               "x-ms-range-get-content-md5":"true"}) as res:
                        res.raise_for_status()
                        assert res.status_code==206 and res.headers["Content-Range"]==f"bytes {start}-{stop}/{size}"
                        assert res.headers.get("ETag")==etag
                        b=res.raw.read(stop-start+2)
                        assert len(b)==stop-start+1
                        if res.headers.get("Content-MD5"):
                            assert b64encode(md5(b).digest()).decode()==res.headers["Content-MD5"]
                    break
                except requests.RequestException:
                    if attempt==0:raise
                    time.sleep(attempt+1)
            with partial.open("r+b") as f:
                f.seek(start);f.write(b)
            marker.write_text(json.dumps(dict(sha=sha256(b).hexdigest(),etag=etag)))
        with ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(block,begins))
        assert digests(partial)[1]==md5_b64
        partial.replace(final)
    a,b=digests(final)
    assert final.stat().st_size==TOTAL and b==md5_b64
    receipt=dict(source=SOURCE,archive_bytes=size,source_etag=etag,verified_whole_content_md5_base64=b,
                 whole_sha256=a,reused_old_prefix_bytes=PREFIX.stat().st_size,verified_old_prefix_sha256=KNOWN,
                 remaining_unique_bytes=size-PREFIX.stat().st_size,new_range_count=len(begins),
                 publisher="NOAA Office for Coastal Management, USCG NAIS",source_notice="https://www.fisheries.noaa.gov/inport/item/77594",
                 rights="CC0 1.0")
    (HERE/"archive.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":build()

