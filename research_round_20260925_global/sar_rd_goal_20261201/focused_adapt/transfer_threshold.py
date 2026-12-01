"""Apply the operating score selected on focused validation directly to the projected view."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from shapely.geometry import shape
from shapely.prepared import prep

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from score_ground import geocode,mark_scene,metrics,reference_by_product


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("focused-result","predictions","validation","safe","water","footprints","source","out"):
        cli.add_argument("--"+k,type=Path,required=True)
    a=cli.parse_args()
    a.format="projected"
    threshold=json.loads(a.focused_result.read_text())["best_budget"]
    if threshold is None:
        result={"available":False,"reason":"no feasible focused validation threshold"}
    else:
        t=threshold["threshold"]
        sea=json.loads(a.water.read_text())["features"]
        regions={v["properties"]["product"]:prep(shape(v["geometry"])) for v in sea}
        area={v["properties"]["product"]:v["properties"]["area_km2"] for v in sea}
        chips=json.loads(a.footprints.read_text())["features"]
        pieces={str(v["properties"]["id"]):prep(shape(v["geometry"])) for v in chips}
        truth=reference_by_product(a.source,regions)
        calls=geocode(a,regions,pieces)
        pooled=Counter()
        ships=0
        by_product={}
        for scene in regions:
            marked,_=mark_scene(truth[scene],calls[scene])
            counts=Counter(k for s,k in marked if s>=t)
            n=sum(1 for k,_ in truth[scene] if k=="ship")
            pooled.update(counts)
            ships+=n
            by_product[scene]=metrics(counts,n,area[scene],t)
        result={"available":True,"threshold_source":"unchanged focused development cutoff",
                "projection":metrics(pooled,ships,sum(area.values()),t),"acquisitions":by_product}
    a.out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
