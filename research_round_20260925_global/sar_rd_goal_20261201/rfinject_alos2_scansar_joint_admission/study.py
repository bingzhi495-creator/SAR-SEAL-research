"""Join public ALOS-2 ScanSAR metadata to ordinary RFInject coastal parent clocks."""
import argparse
import json
import runpy

import requests
import shapely
from pathlib import Path
from shapely.geometry import shape,Polygon
from datetime import timedelta
from concurrent.futures import ThreadPoolExecutor
BASE = Path(__file__).resolve().parents[1]
p = runpy.run_path(str(BASE/"sarfish_holdout_honduras_reference/probe.py"))
URL="https://cmr.earthdata.nasa.gov/search/granules.json"
C="C3315903479-ASF"
def retrieve(bb=None,t=None):
 a={"collection_concept_id":C,"page_size":100 if t else 1}
 if bb is not None: a["bounding_box"]=",".join(str(x) for x in bb)
 if t is not None: a["temporal"]=",".join(v.isoformat().replace("+00:00","Z") for v in t)
 for i in range(3):
  try:
   with requests.get(URL,params=a,timeout=(10,15),stream=True,auth=lambda r:r) as h:
    h.raise_for_status()
    b=h.raw.read(500001,decode_content=True)
    if len(b) > 500000:
     raise ValueError("Response exceeds declared bound")
    j=json.loads(b)
    return int(h.headers["CMR-Hits"]),len(b),j["feed"]["entry"]
  except Exception:
   if i==2:raise
def outline(item):
 arr=[[float(x) for x in raw.split()] for sub in item["polygons"] for raw in sub]
 return max([shapely.make_valid(Polygon(zip(v[1::2],v[::2]))) for v in arr],key=lambda g:g.area)
def scan(n, reg):
 _,a,b=p["parse"](n); bg=p["utc"](a)-timedelta(seconds=180); ed=p["utc"](b)+timedelta(seconds=180)
 g=reg[n]
 hits,count,returned=retrieve(g.bounds,(bg,ed))
 assert hits==len(returned)
 return n, hits, count, [[i.get("title"),i.get("time_start"),i.get("time_end"),g.intersection(outline(i)).area] for i in returned]
def main():
 parser = argparse.ArgumentParser(description=__doc__)
 parser.add_argument("ordinary_catalogue_cache", type=Path)
 parser.add_argument("output", type=Path)
 a = parser.parse_args()
 reg = p["registry"](a.ordinary_catalogue_cache)
 targets = json.loads((BASE/"rfinject_iss_hsi_catalogue_join/receipt.json").read_bytes())["sea_possible_parents"]
 if len(targets)!=43 or not set(targets)<=reg.keys():
  raise ValueError("Unexpected ordinary marine-parent registry")
 hits, total, x = retrieve()
 first = x[0]
 bb = outline(first).bounds
 lo = p["utc"](first["time_start"][0:19].replace("-","").replace(":",""))
 hi = p["utc"](first["time_end"][0:19].replace("-","").replace(":",""))
 positive = retrieve(bb,(lo-timedelta(seconds=20),hi+timedelta(seconds=20)))
 negative = retrieve(bb,(lo.replace(year=1999),hi.replace(year=1999)))
 assert first["id"] in {j["id"] for j in positive[2]} and negative[0]==0
 with ThreadPoolExecutor(8) as pool:
  out = list(pool.map(lambda n:scan(n,reg),sorted(targets)))
 records = {n:{"http_status":200,"returned":count,"response_bytes":size,"matches":rows}
            for n,count,size,rows in out}
 result = dict(collection=C,endpoint=URL,global_concept_hits=hits,catalogue_own_item=first["title"],
               discovery_bytes=total, positive_joint_control=dict(count=positive[0],bytes=positive[1],expected_item_found=True),
               prelaunch_negative_joint_control=dict(count=negative[0],bytes=negative[1],year=1999),
               target_count=len(out),target_hits=sum(x[1] for x in out),target_body_bytes=sum(x[2] for x in out),
               target_geometric_intersections=sum(1 for v in out for j in v[3] if j[-1]>0),
               formal_scored_water_km2=0,seconds_before_and_after=180,records=records)
 a.output.write_bytes((json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\\n").encode("utf8"))
 print(json.dumps({k:v for k,v in result.items() if k!="records"}))

if __name__ == "__main__":
 main()
