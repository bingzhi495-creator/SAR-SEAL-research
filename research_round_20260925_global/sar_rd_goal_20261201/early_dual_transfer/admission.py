"""Independently recover both early training cohorts using the actual chart footprints."""
from collections import Counter
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"third_development_footprint"))
from admit import footprint, load, save, training_role


def admitted():
    labels = ROOT/"intake_local/full_labels"
    held = [ET.parse(p).getroot() for p in (labels/"val").glob("*.xml")]
    assert len(held)==311
    cutoff=min(v.findtext("SARData/SARProduct").split("_")[5] for v in held)
    region=unary_union([footprint(v) for v in held])
    def xml(k):
        return ET.parse(labels/f"train/DB_OPENSAR_VD_{k}.xml").getroot()
    records=load(ROOT/"phase_adapt/train_private/records_private.json")
    eligible=[]
    causes=Counter()
    for r in records:
        if r["scene"].split("_")[6]>=cutoff:
            causes["not_earlier"]+=1
        elif region.intersects(footprint(xml(r["id"]))):
            causes["overlap"]+=1
        else:
            eligible.append(r)
            causes["admitted"]+=1
    assert len(records)==len({row["id"] for row in records})==240
    early=load(ROOT/"early_disjoint/admission.json")["training_products"]
    owner=load(labels/"train/patch_to_acquisition.json")["id_to_sar_product"]
    events=load(ROOT/"engineering_local/train_val_event_map.json")["events_by_product"]
    initial_detector=set()
    for f in (ROOT/"slc_local/train").glob("*_SLC_VH.tiff"):
        k=f.stem.split("_")[3]
        s=owner[k]
        if s in early:
            chip=xml(k)
            if not region.intersects(footprint(chip)) and training_role(chip,events[s]):
                initial_detector.add(k)
    assert len(initial_detector)==94
    by_product={}
    for s in sorted({r["scene"] for r in eligible}):
        rows=[r for r in eligible if r["scene"]==s]
        by_product[s]=dict(n_charts=len(rows),original_pool=dict(Counter(r["group"] for r in rows)),
            detections_training_pool_overlap=sum(r["id"] in initial_detector for r in rows),
            source_roles=dict(Counter(o["role"] for r in rows for o in r["objects"])),
            distinct_source_events=len({o["event"] for r in rows for o in r["objects"]}))
    summary=dict(original_charts=240, admission=dict(causes), exclusive_cutoff_utc=cutoff,by_product=by_product)
    return eligible,summary


if __name__=="__main__":
    _,summary=admitted()
    save(OUT/"admission.json",summary)
    print(summary)
