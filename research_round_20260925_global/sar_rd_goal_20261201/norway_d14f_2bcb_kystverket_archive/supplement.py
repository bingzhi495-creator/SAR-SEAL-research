"""Check the older AIS endpoint for low-speed exclusion and anchorage response positive controls."""
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path
import runpy
from unittest.mock import patch

from shapely.geometry import shape
from shapely.validation import make_valid


HERE=Path(__file__).resolve().parent
n=runpy.run_path(str(HERE/"probe.py"))
main=json.loads((HERE/"receipt.json").read_bytes())
locked=json.loads((HERE/"anchor_prelock.json").read_bytes())


def low_speed(shapes):
    normal=n["pull"]
    active=n["positions"]
    def no_cut(url,cap,**kw):
        if url==n["AIS"]:
            kw["args"]=kw["args"]|{"minSpeed":-1}
        return normal(url,cap,**kw)
    with patch.dict(active.__globals__,pull=no_cut),ThreadPoolExecutor(max_workers=4) as pool:
        jobs={k:pool.submit(active,*v,180) for k,v in shapes.items()}
        for k,(p,a,b) in shapes.items():
            jobs[k+"_same_geometry_2024"]=pool.submit(active,p,a.replace(year=2024),b.replace(year=2024),180)
        return dict(explicit_minSpeed=-1,applicability="Sensitivity to exclusive default zero cutoff",
                    observations={k:f.result() for k,f in jobs.items()})


def positive_anchorage(shapes):
    pull=n["pull"]
    root,areas=pull(n["ANCHOR"]+"areas",150_000)
    ids={v["id"] for v in root["data"]}
    found,geo=pull(n["ANCHOR"]+"area/geojson",1_400_000,args={"anchorageSysIds":sorted(ids)})
    index={f["id"]:make_valid(shape(f["geometry"])) for f in found["data"] if f.get("geometry")}
    qs={}
    for k,(p,a,b) in shapes.items():
        chosen=sorted(i for i,q in index.items() if p.intersects(q))
        if sha256(json.dumps(chosen).encode()).hexdigest()!=locked["candidate_ids_sha256"][k]:
            raise ValueError("Published geometry intersecting anchorage IDs changed")
        outside=a.replace(year=2024,hour=0,minute=0,second=0,microsecond=0)
        until=outside+timedelta(days=1)
        args=dict(anchorageSysIds=chosen,startTime=outside.isoformat(),endTime=until.isoformat())
        obj,r=pull(n["ANCHOR"]+"anchorage/for-sysid-time",500_000,args=args)
        ok=r.get("http")==200 and isinstance(obj,dict) and obj.get("success") is True
        qs[k]=r|dict(day_2024_UTC=outside.date().isoformat(),official_same_anchorage_count=len(chosen),
                    success=ok,record_schema=n["summarize_stays"](obj["data"],outside,until) if ok else None)
    return dict(catalogue=[areas,geo],whole_day_comparison=qs)


def run():
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending={k:pool.submit(n["exact_concept"],k) for k in n["GEOREF"]}
        output={k:v.result() for k,v in pending.items()}
    geo={k:v[0] for k,v in output.items()}
    independent=positive_anchorage(geo)
    speed=low_speed(geo)
    result=dict(main_sha256=sha256((HERE/"receipt.json").read_bytes()).hexdigest(),
                source_file_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                anchorage_full_day_control=independent,zero_speed_inclusive_attempt=speed)
    (HERE/"supplement.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n",encoding="utf8")
    print(json.dumps({"port":independent["whole_day_comparison"],
                      "AIS":{k:(v.get("http"),v.get("returned_records"),v.get("expanded_exact_UTC_keys"))
                             for k,v in speed["observations"].items()}},ensure_ascii=True),flush=True)


if __name__=="__main__":
    run()
