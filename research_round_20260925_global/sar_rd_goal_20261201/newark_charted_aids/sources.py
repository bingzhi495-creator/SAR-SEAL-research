"""Obtain historical USCG lights and navigation notices and a later agency snapshot."""
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime
from hashlib import sha256
import json
from pathlib import Path
import requests

HERE=Path(__file__).resolve().parent
PRIVATE=HERE.parents[1]/HERE.name/"private"
BASE="https://www.navcen.uscg.gov/sites/default/files"
FILES={"annual2025.pdf":BASE+"/pdf/lightLists/LightList_V1_2025.pdf"}
for week in (3,4,5):
    FILES[f"notice{week}.pdf"]=BASE+f"/pdf/lnms/lnm01{week:02d}2025.pdf"
for group in range(1,11):
    FILES[f"current{group}.geojson"]=BASE+f"/msi/lightListD01_{group}.geojson"


def acquire(record):
    name,url=record
    path=PRIVATE/name
    proof=PRIVATE/(name+".receipt")
    fixed=proof.exists() and path.exists()
    if fixed:
        note=json.loads(proof.read_bytes())
        raw=path.read_bytes()
        assert sha256(raw).hexdigest()==note["sha256"]
        return name,note
    if name=="annual2025.pdf" and path.exists():
        raw=path.read_bytes();assert len(raw)==4555458 and raw.startswith(b"%PDF")
        modified=None
    else:
        response=requests.get(url,params={"chart_source":"full"},headers={"Accept-Encoding":"identity"},
                              auth=lambda r:r,stream=True,timeout=(12,45))
        with response:
            response.raise_for_status()
            assert response.status_code==200
            limit=5_000_000 if name=="annual2025.pdf" else 4_000_000
            raw=response.raw.read(limit+1)
            assert len(raw)<=limit
            modified=response.headers.get("Last-Modified")
        if name.endswith(".geojson"):
            assert json.loads(raw)["type"]=="FeatureCollection"
        else:
            assert raw.startswith(b"%PDF")
        path.write_bytes(raw)
    note={"url":url,"bytes":len(raw),"sha256":sha256(raw).hexdigest(),"server_last_modified":modified}
    proof.write_text(json.dumps(note),encoding="utf8")
    return name,note


def main():
    PRIVATE.mkdir(parents=True,exist_ok=True)
    record=HERE/"sources.json"
    previous=json.loads(record.read_bytes())["files"] if record.exists() else None
    # No retry of successful bodies; partial ranges for file-size checks were under 10 kB.
    with ThreadPoolExecutor(max_workers=5) as pool:rows=dict(pool.map(acquire,FILES.items()))
    total=sum(v["bytes"] for v in rows.values())
    assert total<30*1024**2
    assert all(parsedate_to_datetime(rows[f"current{i}.geojson"]["server_last_modified"]).year>2025 for i in range(1,11))
    if previous is not None:
        if any(rows[k]["sha256"]!=previous[k]["sha256"] for k in rows):
            raise ValueError("The public source now serves a different snapshot. Use the recorded dated copy to reproduce the original study.")
        return
    record.write_text(json.dumps(dict(files=rows,source_files_total_bytes=total),indent=2)+"\n",encoding="utf8")


if __name__=="__main__":main()

