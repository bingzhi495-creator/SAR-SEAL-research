"""Describe source-reported vessel length and confidence at the two locked VH operating points."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from shapely.geometry import shape
from shapely.prepared import prep

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from score_ground import geocode
from validation_miss_audit import diagnose, reference


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def run(root):
    records = []
    for date in ("20200511","20200514","20200706","20200719"):
        suffix = Path("additional")/date if date!="20200511" else Path()
        fp = root/"third_development_footprint"/suffix/"private"
        signal = root/"third_development_signal"/suffix/"private"
        score = read(root/f"development_transfer/{date}_ne.json")
        scene = score["product"]
        reg = {scene:prep(shape(read(fp/"water_ne.geojson")["features"][0]["geometry"]))}
        pieces = {str(f["properties"]["id"]):prep(shape(f["geometry"])) for f in read(fp/"searchable.geojson")["features"]}
        ev = reference(fp/"source.csv",reg)[scene]
        args = SimpleNamespace(validation=signal/"native",safe=root/"engineering_local/safe_annotations",
                               predictions=signal/"early.json",format="projected")
        geo = geocode(args,reg,pieces,expected_charts=score["charts"])[scene]
        for point, row in score["models"]["early94"]["locked_on_previous_two"].items():
            kept=[call for call in geo if call[0]>=row["threshold"]]
            found, _, diag = diagnose(ev,kept)
            if len(found)!=row["tp"] or diag["benchmark_categories"]!=row["breakdown"]:
                raise ValueError("Stratum reconstruction differs from full threshold counts")
            for j,obj in enumerate(ev):
                if obj["role"]=="ship":
                    records.append((date,point,obj,j in found))
    def group(sub):
        by = {}
        for metric in ("length_m","confidence","source","shore"):
            table=defaultdict(Counter)
            for _,point,obj,hit in sub:
                k=obj[metric]
                table[k][point]+=int(hit)
                if point=="first80":
                    table[k]["ships"]+=1
            by[metric]=dict(table)
        return by
    return {"scope":"additional four; main coastline; early94 VH fixed thresholds; matched reference recall only",
            "pooled":group(records),"by_date":{d:group([r for r in records if r[0]==d]) for d in sorted({r[0] for r in records})}}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    a=parser.parse_args()
    (a.root/"development_transfer/reference_strata.json").write_text(json.dumps(run(a.root),indent=2)+"\n",encoding="utf8")
