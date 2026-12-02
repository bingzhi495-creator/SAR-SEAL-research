"""Complete the official historical day under an ETag and publisher whole-object MD5."""
from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5, sha256
import json
from pathlib import Path
import sys
import requests

from acquire import AIS, HERE, PRIVATE

PREFIX = PRIVATE/"reference_work/savannah/noaa_first_32m.zst.part"
DAY = PRIVATE/"20250128.csv.zst"
SIZE = 212008666
CHUNK = 4*1024**2


def hashes(path):
    h=sha256(); m=md5()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024**2),b""):
            h.update(chunk);m.update(chunk)
    return h.hexdigest(),b64encode(m.digest()).decode()


def run():
    described=json.loads((HERE/"references.json").read_bytes())["coverage"]
    assert PREFIX.stat().st_size==32*1024**2 and hashes(PREFIX)[0]==described["sha256_of_entire_scan"]
    request=dict(auth=lambda r:r,timeout=(10,40))
    with requests.head(AIS,**request) as res:
        res.raise_for_status()
        expected=res.headers["Content-MD5"];etag=res.headers["ETag"]
        assert int(res.headers["Content-Length"])==SIZE
    ranges=list(range(PREFIX.stat().st_size,SIZE,CHUNK))
    pool=PRIVATE/"blocks";pool.mkdir(exist_ok=True)
    def fetch(start):
        end=min(start+CHUNK,SIZE)-1
        file=pool/f"{start}.bin"
        receipt=pool/f"{start}.json"
        if file.exists() and receipt.exists():
            rec=json.loads(receipt.read_bytes())
            assert rec["etag"]==etag and file.stat().st_size==end-start+1 and hashes(file)[1]==rec["md5"]
            return
        span=f"bytes={start}-{end}"
        with requests.get(AIS,params={"byte_slice":f"{start}-{end}"},headers={"Range":span,"If-Match":etag,
            "Accept-Encoding":"identity","x-ms-range-get-content-md5":"true"},stream=True,**request) as res:
            res.raise_for_status()
            assert res.status_code==206 and res.headers["Content-Range"]==f"bytes {start}-{end}/{SIZE}" and res.headers["ETag"]==etag
            data=res.raw.read(end-start+2)
            assert len(data)==end-start+1
            checksum=b64encode(md5(data).digest()).decode()
            assert checksum==res.headers["Content-MD5"]
        file.write_bytes(data)
        receipt.write_text(json.dumps({"etag":etag,"md5":checksum}),encoding="utf8")
    if not DAY.exists():
        with ThreadPoolExecutor(max_workers=6) as executor:
            list(executor.map(fetch,ranges))
        temp=DAY.with_suffix(".tmp")
        with temp.open("wb") as out:
            for file in [PREFIX]+[pool/f"{s}.bin" for s in ranges]:
                with file.open("rb") as f:
                    for v in iter(lambda:f.read(1024**2),b""):
                        out.write(v)
        assert temp.stat().st_size==SIZE and hashes(temp)[1]==expected
        temp.replace(DAY)
    full_sha, full_md5=hashes(DAY)
    assert DAY.stat().st_size==SIZE and full_md5==expected
    result=dict(source=AIS,bytes=SIZE,prefix_bytes=PREFIX.stat().st_size,remaining_bytes=SIZE-PREFIX.stat().st_size,
                verified_ranges=len(ranges),official_etag=etag,whole_md5_base64=full_md5,whole_sha256=full_sha,each_new_range_verified_md5=True)
    (HERE/"archive.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    run()

