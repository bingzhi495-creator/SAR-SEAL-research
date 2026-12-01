"""Register all later public development products and reconstruct their original ground support."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from xml.etree import ElementTree as ET

from shapely.geometry import shape
from shapely.ops import transform, unary_union

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0, str(ROOT/"tools_local"))
sys.path.insert(0, str(ROOT/"third_development_footprint"))
sys.path.insert(0, str(ROOT))
from admit import footprint, safe_coverage, save, load
from make_searchable_sea import TO_METERS

DAYS = ("20200724", "20200824", "20200910")


def select():
    index = load(ROOT/"intake_local/full_labels/train/patch_to_acquisition.json")["id_to_sar_product"]
    previously = load(ROOT/"rolling_origin/geometry_summary.json")
    accepted = set(previously["accepted_products"])
    later = sorted({s for s in index.values() if s.split("_")[5][:8] > "20200719"})
    if tuple(s.split("_")[5][:8] for s in later) != DAYS or accepted.intersection(later):
        raise ValueError("Unexpected development split")
    lock = load(ROOT/"rolling_proposals/expanded/selection.json")
    if lock["chosen"] != "zero100":
        raise ValueError("Published threshold rule changed")
    rows = []
    for day, scene in zip(DAYS, later):
        keys = sorted((k for k,v in index.items() if v==scene),key=int)
        save(OUT/day/"private/selection.json",dict(product=scene, chart_ids=keys))
        rows.append(dict(date=day, charts=len(keys), product=scene))
    if [row["charts"] for row in rows] != [379,187,301]:
        raise ValueError("Published chart counts changed")
    save(OUT/"admission.json",dict(source_split="OpenSAR train, subsequent public observations", cohorts=rows,
                                   base_model="five earlier acquisitions; 339 focused SAR charts",locked_scores=lock["thresholds"]))


def geometry():
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT/"tools_local")+os.pathsep+env.get("PYTHONPATH","")
    for day in DAYS:
        subprocess.run([sys.executable,str(ROOT/"third_development_footprint/search_area.py"),"--output",str(OUT/day)],env=env,check=True)
    training = load(ROOT/"rolling_origin/private/base_records.json")
    if len(training)!=339:
        raise ValueError("Unexpected training roster")
    xml_dir = ROOT/"intake_local/full_labels/train"
    training_area = unary_union([footprint(ET.parse(xml_dir/f"DB_OPENSAR_VD_{r['id']}.xml").getroot()) for r in training])
    swaths = unary_union([safe_coverage(s) for s in sorted({r["scene"] for r in training})])
    overlap = {}
    for day in DAYS:
        overlap[day] = {}
        for mask in ("ne","gshhg"):
            water, = load(OUT/day/"private"/("water_"+mask+".geojson"))["features"]
            sea = shape(water["geometry"])
            overlap[day][mask] = dict(sea_km2=water["properties"]["area_km2"],
                training_chart_overlap_km2=transform(TO_METERS,sea.intersection(training_area)).area/1e6,
                training_full_safe_overlap_km2=transform(TO_METERS,sea.intersection(swaths)).area/1e6)
    save(OUT/"training_overlap.json",overlap)


def extract():
    cmd = [sys.executable,str(ROOT/"third_development_signal/prepare.py"),"extract","--study",str(ROOT)]
    for i,day in enumerate(DAYS):
        manifest, dest = str(OUT/day/"private/selection.json"),str(OUT/day/"private")
        cmd.extend(["--selection",manifest,"--out",dest] if i==0 else ["--extra-selection-out",manifest,dest])
    subprocess.run(cmd,check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("select","geometry","extract"))
    {"select":select,"geometry":geometry,"extract":extract}[p.parse_args().stage]()
