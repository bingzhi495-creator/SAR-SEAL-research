import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from norway_candidate import points
cases={
"recent_oslo_10m_geom":("10.655,59.865,10.775,59.925","202612031300","202612031310",0.5),
"recent_bergen_10m_geom":("5.22,60.36,5.36,60.45","202612031300","202612031310",0.5),
"recent_trondheim_10m_geom":("10.32,63.42,10.48,63.52","202612031300","202612031310",0.5),
"documented_official_example":("5.28682157,59.78800673,5.33535137,59.83483231","202601011000","202601011400",0.5),
}
def one(item):
    key,(box,a,b,speed)=item
    return key,points(dict(bbox=box,start=a,end=b,minSpeed=speed))
with ThreadPoolExecutor(4) as ex:
    result=dict(ex.map(one,cases.items()))
with (Path(__file__).resolve().parent/"norway_controls.json").open("x",encoding="utf8") as out:
    json.dump(result,out,indent=2,sort_keys=True)
    out.write("\n")
print(json.dumps({k:{j:v.get(j) for j in ("http","transport","received","success","data_rows","valid_window_rows","status_message")} for k,v in result.items()}),flush=True)
