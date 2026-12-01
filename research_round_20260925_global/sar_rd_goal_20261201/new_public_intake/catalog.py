"""Match public baseline-echo collections to Sentinel-1 catalogue footprints."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
BUCKET = "ESA-philab/RFInject-v1-L0"
HF = "https://huggingface.co"
RESOLVE = HF+"/buckets/"+BUCKET+"/resolve/"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"


def get(url):
    with urlopen(Request(url, headers={"User-Agent": "Public-SAR-study/1.0"}), timeout=60) as result:
        return result.read()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")


def lookup(keys):
    params=[("provider","ASF"),("options[producer_granule_id][pattern]","true"),("page_size",200)]
    for sat,start in keys:
        params.append(("producer_granule_id[]",sat.upper()+"_IW_RAW__*"+start.upper()+"*"))
    r=json.loads(get(CMR+"?"+urlencode(params)))["feed"]["entry"]
    rows={}
    for x in r:
        name=x["producer_granule_id"]
        rings=x.get("polygons",[])
        if not rings:continue
        points=[tuple(map(float,v.split())) for rr in rings for v in rr]
        row=dict(product=name,points=[[[p[i+1],p[i]] for i in range(0,len(p),2)] for p in points])
        if name in rows and rows[name]!=row:raise ValueError("Footprint conflict")
        rows[name]=row
    return rows


def main():
    listing=json.loads(get(HF+"/api/buckets/"+BUCKET+"/tree?recursive=false&limit=1000"))
    paths=sorted(x["path"] for x in listing if x["path"].endswith(".zarr"))
    keys=sorted(set((p.split("-")[0],p.split("-")[5]) for p in paths))
    raw={}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for rows in pool.map(lookup,[keys[i:i+10] for i in range(0,len(keys),10)]):
            raw.update(rows)
    matched={}
    for p in paths:
        sat,_,_,_,pol,start,stop,orbit,take=p.removesuffix(".zarr").split("-")
        candidates=[r for n,r in raw.items() if n.startswith(sat.upper()+"_IW_RAW") and
                    ("_"+start+"_"+stop+"_"+orbit+"_"+take+"_").upper() in n]
        if len(candidates)>1:raise ValueError("Ambiguous product")
        if candidates:matched[p]=candidates[0]
    save(HERE/"private"/"footprints.json",matched)
    save(HERE/"catalog_counts.json",dict(bucket=BUCKET,polarization_arrays=len(paths),
         distinct_satellite_start_keys=len(keys),matched_arrays=len(matched),
         matched_distinct_products=len({r["product"] for r in matched.values()}),
         polarization_counts={k:sum(p.split("-")[4]==k for p in paths) for k in ("hh","hv","vv","vh")},
         missing_catalogue_arrays=[p for p in paths if p not in matched]))


if __name__=="__main__":
    main()
