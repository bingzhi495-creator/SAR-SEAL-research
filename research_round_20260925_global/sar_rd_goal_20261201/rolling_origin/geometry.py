"""Lock chronological source products using complete published footprints and full SAFE coverage."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

from shapely.ops import unary_union

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY))
from third_development_footprint.admit import footprint, safe_coverage
from third_development_signal.prepare import header


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def save(p, v):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,indent=2)+"\n",encoding="utf8")


def main(a):
    study = a.study
    future = study/"third_development_footprint/additional"
    cal = read(future/"20200706/private/selection.json")["product"]
    target = read(future/"20200719/private/selection.json")["product"]
    scenes, id_scene = defaultdict(list), {}
    for p in (study/"intake_local/full_labels/train").glob("DB_OPENSAR_VD_*.xml"):
        s, h = header(p)
        scenes[s].append(footprint(ET.fromstring(h)))
        id_scene[p.stem.split("_")[-1]] = s
    previous = []
    for p in (study/"intake_local/full_labels/val").glob("DB_OPENSAR_VD_*.xml"):
        _, h = header(p)
        previous.append(footprint(ET.fromstring(h)))
    if len(scenes)!=10 or len(id_scene)!=2671 or len(previous)!=311:
        raise ValueError("Incomplete public geometries")
    unions = {s:unary_union(parts) for s,parts in scenes.items()}
    previous_union = unary_union(previous)
    safes = {s:safe_coverage(s) for s in scenes}
    separation = dict(published_chips_intersect=unions[cal].intersects(unions[target]),
                      full_safe_intersects=safes[cal].intersects(safes[target]))
    if any(separation.values()):
        raise ValueError("The locked calibration and target footprints are not independent")
    assessment = []
    accepted = []
    for s in sorted(scenes,key=lambda k:k.split("_")[5]):
        prior = s.split("_")[6] < cal.split("_")[5]
        comparisons = dict(chips_intersect_calibration=unions[s].intersects(unions[cal]),
                           chips_intersect_target=unions[s].intersects(unions[target]),
                           full_safe_intersects_calibration=safes[s].intersects(safes[cal]),
                           full_safe_intersects_target=safes[s].intersects(safes[target]))
        use = prior and not any(comparisons.values())
        if use:
            accepted.append(s)
        assessment.append(dict(product=s,published_charts=len(scenes[s]),ends_before_calibration=prior,
                               **comparisons, intersects_old_validation_chips=unions[s].intersects(previous_union),
                               accepted=use))
    if not accepted:
        raise ValueError("No earlier spatially independent training products")
    roster = dict(calibration=cal,target=target,accepted=accepted,
                  chart_to_product={i:s for i,s in id_scene.items() if s in accepted})
    save(a.manifest,roster)
    save(a.summary,dict(calibration=cal,target=target,calibration_target_geometry=separation,
                        accepted_products=accepted,assessment=assessment,labels_used_for_selection=False))
    print("Accepted before labels", [(s.split("_")[5][:8],len(scenes[s])) for s in accepted],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("study","manifest","summary"):
        p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
