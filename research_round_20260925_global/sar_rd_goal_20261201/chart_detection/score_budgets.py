"""Common alert/workload checkpoints on the primary offshore validation domain."""
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
import sys

from shapely.geometry import shape
from shapely.prepared import prep

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from score_ground import curve, geocode, mark_scene, reference_by_product


def calculate(args):
    masks=json.loads(args.water.read_text(encoding="utf8"))["features"]
    regions={v["properties"]["product"]:prep(shape(v["geometry"])) for v in masks}
    area=sum(v["properties"]["area_km2"] for v in masks)
    chips=json.loads(args.footprints.read_text(encoding="utf8"))["features"]
    pieces={str(v["properties"]["id"]):prep(shape(v["geometry"])) for v in chips}
    truth=reference_by_product(args.source,regions)
    n=sum(Counter(t[0] for t in objs)["ship"] for objs in truth.values())
    out={"area_km2":area,"reference_ships":n,"input":args.water.name,"models":{}}
    for model in ("range","rd","rd_coco_r50","rd_ssdd_r50"):
        args.predictions=args.models/(model+"_val_proposals.json")
        detections=geocode(args,regions,pieces)
        marks=list(itertools.chain.from_iterable(mark_scene(truth[s],detections[s])[0] for s in regions))
        values=curve(marks,n,area)
        def last(predicate):
            eligible=[t for t in values if predicate(t)]
            return eligible[-1] if eligible else None
        out["models"][model]={"fp_budget_without_precision_gate":last(lambda t:t["fp_per_1000_km2"]<=1),
             "under_20_calls":last(lambda t:sum(t["breakdown"].values())<=20),
             "under_100_calls":last(lambda t:sum(t["breakdown"].values())<=100)}
    args.out.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("validation","safe","source","models","water","footprints","out"):
        p.add_argument("--"+name,required=True,type=Path)
    p.set_defaults(format="chart")
    calculate(p.parse_args())
