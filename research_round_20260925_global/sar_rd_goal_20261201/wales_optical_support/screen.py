"""Check time-aligned external optical catalogue footprints for the clean 82C1 raw strip."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys
from urllib.parse import urljoin, urlparse

import requests
from shapely.geometry import shape
from shapely.validation import make_valid

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path[:0] = [str(PUBLIC/"iss_optical_overlap_probe"),str(PUBLIC/"wales_icoads_reference")]
from evaluate import same_collection
from probe import compare, controlled, intersecting_tiles, verify_photo
from tiles import tile

ZOOM = 7
TILE_LIMIT = 1_100_000
MAX_TILES = 8
STAC_LIMIT = 1_500_000
STAC_SOURCES = {
    "sentinel2": ("https://earth-search.aws.element84.com/v1/search","sentinel-2-l2a"),
    "landsat": ("https://landsatlook.usgs.gov/stac-server/search","landsat-c2l1"),
}


def utc(iso):
    return datetime.fromisoformat(iso.replace("Z","+00:00"))


def score_item(item,poly,start,end):
    p=item.get("properties",{})
    if not item.get("geometry"):
        return None
    geom=make_valid(shape(item["geometry"]))
    if geom.intersection(poly).area<=0:
        return None
    a=utc(p.get("start_datetime") or p["datetime"])
    b=utc(p.get("end_datetime") or p["datetime"])
    gap=max(0.,(start-b).total_seconds(),(a-end).total_seconds())
    return dict(name=item["id"],start=a.isoformat(),end=b.isoformat(),gap_s=gap,
                scene_cloud_coverage_pct=p.get("eo:cloud_cover"))


def stac_search(name,poly,start,end):
    address,col=STAC_SOURCES[name]
    params=dict(collections=col,bbox=",".join(map(str,poly.bounds)),limit=32,
                datetime=(start-timedelta(days=1)).isoformat()+"/"+(end+timedelta(days=1)).isoformat())
    read=[]
    observations={}
    scope=dict(url=address,collection=col,raw_polygon_bounds=poly.bounds,params=params)
    for _ in range(4):
        with requests.get(address,params=params,stream=True,timeout=(8,22)) as response:
            response.raise_for_status()
            raw=response.raw.read(STAC_LIMIT+1,decode_content=True)
            if len(raw)>STAC_LIMIT:
                raise ValueError(f"Unbounded {name} metadata page")
        packet=json.loads(raw)
        assert packet["type"]=="FeatureCollection"
        read.append(dict(status=200,bytes=len(raw),sha256=sha256(raw).hexdigest(),
                         returned=len(packet["features"]),number_matched=packet.get("numberMatched")))
        for item in packet["features"]:
            relevant=score_item(item,poly,start,end)
            if relevant is not None:
                observations[item["id"]]=relevant
        next_pages=[link for link in packet.get("links",[]) if link.get("rel")=="next"]
        if not next_pages:
            break
        if len(next_pages)!=1 or next_pages[0].get("method","GET").upper()!="GET":
            raise ValueError("Unrecognized pagination")
        new_url=urljoin(address,next_pages[0]["href"])
        if urlparse(new_url).netloc!=urlparse(STAC_SOURCES[name][0]).netloc or urlparse(new_url).scheme!="https":
            raise ValueError("Unexpected pagination host")
        address,params=new_url,None
    else:
        raise ValueError("Incomplete STAC catalogue at page bound")
    ordered=sorted(observations.values(),key=lambda r:(r["gap_s"],r["name"]))
    return dict(scope=scope,pages=read,nominal_overlaps_near_180s=sum(r["gap_s"]<=180 for r in ordered),
                number_nominal_overlaps_24h=len(ordered),nearest=ordered[0] if ordered else None)


def jsc_search(poly,start,end):
    tiles=list(intersecting_tiles(poly,ZOOM))
    if not tiles or len(tiles)>MAX_TILES:
        raise ValueError("Unexpected tile coverage")
    with ThreadPoolExecutor(4) as pool:
        items=list(pool.map(lambda key:tile(*key,TILE_LIMIT),tiles))
        control=pool.submit(controlled).result()
    evidence={k:r for k,r in zip(tiles,items)}
    if any(meta.get("status")!=200 or meta.get("truncated") for meta,_ in items):
        raise ValueError("Incomplete NASA GIS tile coverage")
    counts=compare(("Wales west",start,end,poly,tiles),evidence)
    timestamp_test=verify_photo(control["dataset"])
    assert timestamp_test["same_clock"]
    return dict(scene=counts,tiles={"/".join(map(str,k)):meta for k,(meta,_) in evidence.items()},
                control=control,photo_timestamp_control=timestamp_test)


def main():
    item,poly,start,end,_=same_collection()
    lock=dict(raw_id=item["id"],raw_parent=item["title"],t0=start.isoformat(),t1=end.isoformat(),
              polygon_wkb_sha256=sha256(poly.wkb).hexdigest(),matching_slack_s=180,
              nearest_catalogue_margin_s=86400,requested_no_pixels=True)
    p=HERE/"lock.json"
    p.write_text(json.dumps(lock,indent=2)+"\n",encoding="utf8",newline="\n")
    with ThreadPoolExecutor(3) as pool:
        jsc=pool.submit(jsc_search,poly,start,end)
        other={name:pool.submit(stac_search,name,poly,start,end) for name in STAC_SOURCES}
        result=dict(lock_sha256=sha256(p.read_bytes()).hexdigest(),nasa=jsc.result(),
                    stac={name:future.result() for name,future in other.items()},
                    formal_scored=False,external_optical_pixels_read=0)
    (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8",newline="\n")
    print(json.dumps({"nasa":result["nasa"]["scene"],
                      "stac":{k:{n:v[n] for n in ("nominal_overlaps_near_180s",
                                                 "number_nominal_overlaps_24h","nearest")}
                              for k,v in result["stac"].items()}}))


if __name__=="__main__":
    main()
