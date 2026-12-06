"""Check DLR DESIS and NASA EMIT public ISS optical catalogues against raw IW coastal parents."""

from argparse import ArgumentParser
import json
import runpy
from pathlib import Path
from datetime import timedelta
from concurrent.futures import ThreadPoolExecutor

def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("ordinary_catalogue_cache", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    cache = args.ordinary_catalogue_cache
    root = Path(__file__).resolve().parents[1]
    base=root/"rfinject_new_optical_flightline_admission"/"scan.py"
    api=runpy.run_path(str(base))
    reg=runpy.run_path(str(root/"sarfish_holdout_honduras_reference"/"probe.py"))
    url="https://geoservice.dlr.de/eoc/ogc/stac/v1/collections/DESIS_HSI_L2A"
    api["lookup"].__globals__["DLR"]=url+"/items"
    emit_ids=("C2408750690-LPCLOUD","C4079844428-LPCLOUD")
    controls={}
    for kind,key in (("DLR","DESIS_HSI_L2A"), *(("NASA",key) for key in emit_ids)):
     controls[key]=api["control"](kind,(key,))
    metadata={}
    for key, kind, where, params in (
     ("DESIS_HSI_L2A","DLR",url,{"f":"json"}),("EMITL2ARFL","NASA","https://cmr.earthdata.nasa.gov/search/collections.json",{"short_name":"EMITL2ARFL"})):
     doc,r=api["get"](where,params)
     if kind=="DLR": metadata[key]={"extent":doc["extent"],"receipt":r}
     else: metadata[key]={"versions":{e["id"]:{"version":e.get("version_id"),"start":e.get("time_start"),"end":e.get("time_end")} for e in doc["feed"]["entry"]},"receipt":r}

    raw=reg["registry"](cache)
    ocean,=json.loads((cache/"ocean.json").read_bytes())["features"]
    poly=api["shapely"].make_valid(api["shapely"].make_valid(api["shape"](ocean["geometry"])).simplify(.025,preserve_topology=True))
    coast={}
    jobs=[]
    skip={}
    for name,geom in sorted(raw.items()):
     water=geom.intersection(poly)
     if water.area<=0: continue
     _,a,b=reg["parse"](name)
     first,last=reg["utc"](a),reg["utc"](b)
     coast[name]={"start":api["iso"](first),"stop":api["iso"](last)}
     for kind,keys,start,lat in (
       ("DLR",("DESIS_HSI_L2A",),"2019-01-01T00:00:00Z",(-52,55)),
       ("NASA",emit_ids,"2022-08-09T00:00:00Z",(-60,60))):
      _,minlat,_,maxlat=geom.bounds
      reason="before_collection_start" if last+api["SPAN"]<api["utc"](start) else "outside_instrument_latitudes" if maxlat < lat[0] or minlat > lat[1] else None
      if reason:
       skip.setdefault(kind,{})[name]=reason
       continue
      jobs.append((kind,keys,name,geom,first,last,water))
    out={}
    with ThreadPoolExecutor(10) as pool:
     for name,source,rec in pool.map(api["inspect"],jobs):
      out.setdefault(source,{})[name]=rec
    totals={}
    for k,v in out.items():
     totals[k]={"requests":len(v),"succeeded":sum("error" not in x for x in v.values()),"returned":sum(x.get("returned",0) for x in v.values()),"polygon_overlaps":sum(len(x.get("intersections",[])) for x in v.values()),"bytes":sum(x.get("receipt",{}).get("bytes",0) for x in v.values())}
    data={"all_registries":len(raw),"sea_possible_parents":coast,"seconds_pad":180,"collections":metadata,"controls":controls,"skipped":skip,"totals":totals,"records":out}
    args.receipt.write_bytes((json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf8"))
    print(json.dumps(totals))
    if any(x["succeeded"] != x["requests"] for x in totals.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
