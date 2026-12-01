"""Test the four-character image prefixes against older official dual-pol products at the five source ports."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import re
from urllib.parse import urlencode

from shapely.geometry import box, Polygon
from archive import HERE, PublicSession, write_atomic

PORTS = [(121.5,31.2), (114.1,22.5), (117.8,39.0), (139.65,35.45), (103.85,1.27)]
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"


def query(cache, index, codes):
    path = cache / f"cmr_{index}.json"
    if path.exists():
        return json.loads(path.read_text())
    params = [("provider","ASF"), ("temporal","2014-04-01T00:00:00Z,2017-10-14T00:00:00Z"),
              ("options[producer_granule_id][pattern]","true"), ("page_size",2000)]
    for code in codes:
        for level in ("GRDH","SLC_"):
            params.append(("producer_granule_id[]", f"S1?_IW_{level}_1SDV_*_{code.upper()}"))
    with PublicSession() as s:
        r = s.get(CMR + "?" + urlencode(params), timeout=(10, 90))
        r.raise_for_status()
        entries = r.json()["feed"]["entry"]
        assert int(r.headers["CMR-Hits"]) == len(entries)
    data = [{k:e[k] for k in ("producer_granule_id","polygons") if k in e} for e in entries]
    write_atomic(path,json.dumps(data).encode())
    return data


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--cache",type=Path,required=True)
    args=p.parse_args()
    cache=args.cache
    with (cache / "metadata.csv").open(encoding="utf-8-sig") as f:
        codes=sorted({r["file_name"].split("_")[0] for r in csv.DictReader(f)})
    batches=[codes[i:i+5] for i in range(0,len(codes),5)]
    with ThreadPoolExecutor(4) as pool:
        data=[r for result in pool.map(lambda x:query(cache,*x),enumerate(batches)) for r in result]
    names = {code:set() for code in codes}
    for r in data:
        name=r["producer_granule_id"]
        key=name.split("_")[-1].lower()
        assert key in names
        for ring in r.get("polygons",[]):
            for text in ring:
                numbers=list(map(float,text.split()))
                poly=Polygon(zip(numbers[1::2],numbers[::2]))
                if poly.bounds[2]-poly.bounds[0] <= 180 and any(poly.intersects(box(lon-1,lat-1,lon+1,lat+1)) for lon,lat in PORTS):
                    names[key].add(name)
    checked={}
    for code, products in names.items():
        dates=sorted({re.search(r"_(\d{8})T\d{6}_",n)[1] for n in products})
        checked[code]=dict(dates=dates, products=sorted(products))
    report=dict(catalogue="NASA Earthdata CMR ASF", image_prefixes=len(codes), examined_catalogue_records=len(data),
                unique_eligible_date=sum(len(x["dates"])==1 for x in checked.values()),
                unresolved=sum(len(x["dates"])!=1 for x in checked.values()), prefixes=checked,
                criteria="IW dual VV/VH GRDH or SLC; in or touching 1 degree around one of five source ports; before original 2017 publication. Short suffix agreement is candidate linkage.")
    (HERE / "catalogue.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print({k:report[k] for k in ("image_prefixes","examined_catalogue_records","unique_eligible_date","unresolved")})


if __name__=="__main__":
    main()
