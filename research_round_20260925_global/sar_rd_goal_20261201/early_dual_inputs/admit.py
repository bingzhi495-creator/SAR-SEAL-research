"""Freeze a time/spatial subset of the established 240 proposals images before examining source roles."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from xml.etree import ElementTree as ET

from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely.prepared import prep


def acquisition_header(path):
    with path.open("rb") as stream:
        scene = None
        for _, node in ET.iterparse(stream, events=("end",)):
            if node.tag == "SARProduct":
                scene = node.text
            if node.tag == "Corner_Coord":
                lat = list(map(float,node.findtext("Latitude").split()))
                lon = list(map(float,node.findtext("Longitude").split()))
                polygon = Polygon(zip(lon, lat))
                if scene is None or len(lat)!=4 or len(lon)!=4 or not polygon.is_valid or polygon.area <= 0:
                    raise ValueError("Invalid acquisition-only footprint")
                return scene, polygon
    raise ValueError("Incomplete geometry")


def run(a):
    s = a.study
    pool = json.loads((s / "phase_adapt/train_private/records_private.json").read_text())
    validation = [acquisition_header(p) for p in (s / "intake_local/full_labels/val").glob("DB_OPENSAR_VD_*.xml")]
    if len(pool)!=240 or len({r["id"] for r in pool})!=240 or len(validation)!=311:
        raise ValueError("Unexpected fixed cohorts")
    cutoff = min(p.split("_")[5] for p,_ in validation)
    region = prep(unary_union([poly for _,poly in validation]))
    included, excluded = [], Counter()
    for r in pool:
        scene, poly = acquisition_header(Path(r["xml"]))
        if scene != r["scene"]:
            raise ValueError("Source product changed")
        if scene.split("_")[6] >= cutoff:
            excluded["later"] += 1
        elif region.intersects(poly):
            excluded["earlier_with_spatial_intersection"] += 1
        else:
            included.append(r)
    if not included:
        raise ValueError("No eligible training chart")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(included, separators=(",",":")),encoding="utf8")
    breakdown = defaultdict(lambda:{"charts":Counter(),"upstream_event_roles":Counter()})
    events = set()
    for r in included:
        breakdown[r["scene"]]["charts"][r["group"]] += 1
        for obj in r["objects"]:
            key = (r["scene"],obj["event"])
            if key in events:
                raise ValueError("Repeated source event in admitted charts")
            events.add(key)
            breakdown[r["scene"]]["upstream_event_roles"][obj["role"]] += 1
    result = dict(pool=240, early_count=len(included), excluded=excluded, cutoff_utc=cutoff,
                  comparison_footprints=len(validation), unique_selected_events=len(events), by_product=breakdown)
    a.summary.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("study","out","summary"):
        p.add_argument("--"+n,type=Path,required=True)
    run(p.parse_args())
