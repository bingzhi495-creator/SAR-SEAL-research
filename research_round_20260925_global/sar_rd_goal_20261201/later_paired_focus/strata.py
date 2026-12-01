"""Public aggregate recall by reference provenance and shoreline proximity, without changing decisions."""
from collections import Counter,defaultdict
from pathlib import Path
import sys
from types import SimpleNamespace
from shapely.geometry import shape
from shapely.prepared import prep

from compare import read,ranked_ships

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
sys.path.insert(0,str(ROOT))
from score_ground import geocode
from validation_miss_audit import reference


def run():
    import json
    result=read(OUT/"result.json")
    heatmap=read(ROOT/"heatmap_transfer/pool.json")["paths"]["rd_to_rd"]
    cuts={"box_rd":result["rd_thresholds"],"box_slc":result["rd_thresholds"],
          "heatmap_rd":{k:heatmap[k]["threshold"] for k in ("first80","best_budget")}}
    tallies={m:{w:defaultdict(lambda:defaultdict(Counter)) for w in thresh} for m,thresh in cuts.items()}
    for day in result["dates"]:
        base=ROOT/"later_acquisitions"/day/"private"
        water,=read(base/"water_ne.geojson")["features"]
        scene=water["properties"]["product"]
        areas={scene:prep(shape(water["geometry"]))}
        pieces={f["properties"]["id"]:prep(shape(f["geometry"])) for f in read(base/"searchable.geojson")["features"]}
        events=reference(base/"source.csv",areas)[scene]
        candidates={"box_rd":base/"base_zero100.json","box_slc":OUT/"private"/day/"focused.json",
                    "heatmap_rd":ROOT/"heatmap_transfer/private"/day/"rd_to_rd.json"}
        for name,path in candidates.items():
            args=SimpleNamespace(validation=base/"native",safe=ROOT/"engineering_local/safe_annotations",predictions=path,format="projected")
            calls=geocode(args,areas,pieces,len(pieces)).get(scene,[])
            scores=ranked_ships([(r["role"],r["pos"]) for r in events],calls)
            for key,threshold in cuts[name].items():
                for idx,e in enumerate(events):
                    if e["role"]!="ship":
                        continue
                    for field in ("length_m","shore","source","confidence"):
                        row=tallies[name][key][field][e[field]]
                        row["ships"]+=1
                        row["hit"]+=idx in scores and scores[idx]>=threshold
    for name,topic in tallies.items():
        for key,groups in topic.items():
            for values in groups.values():
                expected=(heatmap[key] if name=="heatmap_rd" else
                          result["pooled"]["ne"]["domains"][name.split("_")[1]]["common_rd_"+key])
                if sum(row["ships"] for row in values.values())!=324 or sum(row["hit"] for row in values.values())!=expected["tp"]:
                    raise ValueError("Subgroups do not sum to the published count")
    (OUT/"strata.json").write_text(json.dumps(tallies,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    run()
