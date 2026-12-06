"""Audit the author's public SARmaps download and interactive source modes."""
import argparse
from collections import Counter
import hashlib
import io
import json
import re
import tarfile

import requests

BASE = "https://sarmaps.gitlab.io/"
ASSETS = ("analysis_data.html", "map_light.html", "data/ship_detection_dataset.tar.gz",
          "dist/data/all_sar.geojson", "dist/js/data_2.js")
LIMIT = 2_000_000


def public(path):
    with requests.get(BASE + path, stream=True, timeout=(8, 16), auth=lambda r: r,
                      headers={"Range": f"bytes=0-{LIMIT-1}", "Accept-Encoding": "identity"}) as response:
        response.raise_for_status()
        raw = response.raw.read(LIMIT+1,decode_content=True)
        status = response.status_code
        reported = response.headers.get("Content-Length")
    if len(raw)>LIMIT or status != 200 or int(reported) != len(raw):
        raise ValueError("Need complete bounded public assets")
    return raw, dict(url=BASE+path,status=status,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def run():
    checked = dict((path,public(path)) for path in ASSETS)
    assert b'data/ship_detection_dataset.tar.gz' in checked[ASSETS[0]][0]
    assert b'dist/data/all_sar.geojson' in checked[ASSETS[1]][0]
    assert b'dist/js/data_2.js' in checked[ASSETS[1]][0]
    with tarfile.open(fileobj=io.BytesIO(checked[ASSETS[2]][0]), mode="r:gz") as archive:
        files = {x.name:x.size for x in archive.getmembers() if x.isfile()}
    outlines = json.loads(checked[ASSETS[3]][0])["features"]
    assert all(x["geometry"]["type"] in ("Polygon","MultiPolygon") for x in outlines)
    parents = {x["properties"]["name"] for x in outlines}
    response = checked[ASSETS[4]][0].decode("utf8")
    prefix = "var geojson_1="
    assert response.startswith(prefix)
    collections, used = json.JSONDecoder().raw_decode(response[len(prefix):])
    assert not response[len(prefix)+used:].strip().strip(";")
    points = [point["properties"] for collection in collections for point in collection["features"]]
    assert {r["fullname"] for r in points}==parents
    counts = Counter()
    by_detection = Counter()
    times=[]
    for name in parents:
        kind = name.split("_")[1] if name.startswith("S1") else "RADARSAT-2"
        counts[kind]+=1
        times.extend(re.findall(r"\d{8}T\d{6}",name))
    for event in points:
        name = event["fullname"]
        by_detection[name.split("_")[1] if name.startswith("S1") else "RADARSAT-2"]+=1
    # These checks pin the publicly observed assets, not the wider 46-image paper inventory.
    assert len(outlines)==len(parents)==25 and len(points)==1598 and files=={"README.md":312}
    assert dict(counts)=={"EW":22,"RADARSAT-2":3} and by_detection["IW"]==0
    return dict(assets={p:v[1] for p,v in checked.items()}, compressed_members=files,
                visible_parent_count=len(parents), source_mode_counts=dict(counts),
                record_mode_counts=dict(by_detection), open_point_rows=len(points),
                sentinel1_first_start=min(times), sentinel1_last_clock=max(times),
                matching_iw_parents=0, formal_scored_area_added_km2=0)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=argparse.FileType("w",encoding="utf-8"))
    args=cli.parse_args()
    json.dump(run(),args.output,ensure_ascii=False,indent=2,sort_keys=True)
    args.output.write("\n")

