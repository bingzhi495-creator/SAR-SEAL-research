"""Refit the focused-SAR detector with earlier and geographically disjoint local supervision."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from xml.etree import ElementTree as ET

from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely.prepared import prep

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "focused_adapt"))
from train_focused import read_training, run


def footprint(path):
    xml = ET.parse(path)
    corner = xml.find("ProcessingData/Corner_Coord")
    lat = list(map(float, corner.findtext("Latitude").split()))
    lon = list(map(float, corner.findtext("Longitude").split()))
    poly = Polygon(zip(lon, lat))
    if len(lat)!=4 or len(lon)!=4 or poly.is_empty or not poly.is_valid or not poly.area:
        raise ValueError("Invalid published chart footprint")
    scene = xml.findtext("SARData/SARProduct")
    return scene, poly


def main(a):
    root = a.root
    args = SimpleNamespace(events=root/"engineering_local/train_val_event_map.json", training_images=root/"slc_local/train",
                           training_xml=root/"focused_adapt/private/train_labels.tar", teacher=a.teacher,
                           weights=a.weights, summary=a.summary)
    pos, neg, _ = read_training(args)
    held = [footprint(p) for p in (root/"intake_local/full_labels/val").glob("*.xml")]
    if len(held)!=311 or len({s for s,_ in held})!=2:
        raise ValueError("Validation footprint roster mismatch")
    first = min(s.split("_")[5] for s,_ in held)
    region = prep(unary_union([poly for _,poly in held]))
    pools = []
    by_scene = Counter()
    reasons = Counter()
    for group, charts in (("ship",pos),("nonship",neg)):
        selected = []
        for record in charts:
            key = record[0].stem.split("_")[3]
            scene, poly = footprint(root/f"intake_local/full_labels/train/DB_OPENSAR_VD_{key}.xml")
            if scene.split("_")[6] >= first:
                reasons["later_than_first_validation"] += 1
            elif region.intersects(poly):
                reasons["earlier_but_intersects_validation"] += 1
            else:
                reasons[group] += 1
                by_scene[scene] += 1
                selected.append(record)
        pools.append(selected)
    if not all(pools):
        raise ValueError("No usable earlier geographically disjoint two-pool supervision")
    summary = dict(training_products=dict(by_scene), admission=dict(reasons), validation_footprints=len(held),
                   overlap_with_validation=0, earlier_than_both=True, initialization="same SSDD seed 43")
    a.admission.write_text(json.dumps(summary, indent=2)+"\n", encoding="utf8")
    run(args, (*pools, summary))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","teacher","weights","summary","admission"):
        p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
