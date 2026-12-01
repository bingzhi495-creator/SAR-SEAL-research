"""Intersect publisher STAC product footprints with independently declared civil-reference domains."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from urllib.parse import urljoin

from shapely import make_valid
from shapely.geometry import shape
from shapely.ops import unary_union

from archives import cached,write_atomic

CAPELLA="https://capella-open-data.s3.us-west-2.amazonaws.com/stac/capella-open-data-by-product-type/capella-open-data-cphd/collection.json"
MM_AOI="https://zenodo.org/api/records/17491518/files/AOI.geojson/content"


def run(cache,inventory,output):
    items=cache/"capella_catalog";items.mkdir(exist_ok=True)
    doc=json.loads(cached(CAPELLA,items/"collection.json"))
    urls=sorted({urljoin(CAPELLA,l["href"]) for l in doc["links"] if l["rel"]=="item"})
    aoi=unary_union([shape(f["geometry"]) for f in json.loads(cached(MM_AOI,cache/"AOI.geojson"))["features"]])
    dk=shape(json.loads((inventory/"vliz.json").read_bytes())["features"][0]["geometry"])
    dk=make_valid(dk)
    def item(url):
        j=json.loads(cached(url,items/url.rsplit("/",1)[-1]))
        date=j["properties"]["datetime"][:10]
        geom=make_valid(shape(j["geometry"]))
        d=geom.intersection(dk).area>0
        in_period="2023-07-01"<=date<"2023-10-01"
        mm=geom.intersection(aoi).area>0
        assets=[urljoin(url,a["href"]) for k,a in j["assets"].items() if a["href"].lower().endswith(".cphd")]
        assert len(assets)==1
        return dict(id=j["id"],date=date,geometry=j["geometry"] if d or mm else None,
                    datetime=j["properties"]["datetime"],denmark=d,mm_date=in_period,mm_aoi=mm,
                    url=assets[0] if d or (in_period and mm) else None,source_item=url)
    with ThreadPoolExecutor(10) as pool:out=list(pool.map(item,urls))
    matches=[r for r in out if r["denmark"] or r["mm_aoi"] and r["mm_date"]]
    write_atomic(cache/"cphd_positive_geometries.json",json.dumps(matches).encode())
    report=dict(publisher_STAC_items=len(urls),distinct_items=len({r["id"] for r in out}),
       in_MMDEC_quarter=sum(r["mm_date"] for r in out),
       in_MMDEC_footprint_all_dates=sum(r["mm_aoi"] for r in out),
       in_MMDEC_footprint_and_quarter=sum(r["mm_date"] and r["mm_aoi"] for r in out),
       intersecting_Danish_jurisdiction=sum(r["denmark"] for r in out),
       Danish_separate_dates=sorted({r["date"] for r in out if r["denmark"]}))
    write_atomic(output/"cphd_catalog.json",(json.dumps(report,indent=2)+"\n").encode())


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--cache",required=True,type=Path)
    ap.add_argument("--inventory-cache",required=True,type=Path);ap.add_argument("--output",required=True,type=Path)
    a=ap.parse_args();run(a.cache,a.inventory_cache,a.output)
