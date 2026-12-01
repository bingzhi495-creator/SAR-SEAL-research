"""Measure coverage of the exact 328-chart training roster and its five full acquisitions."""
from collections import Counter
from xml.etree import ElementTree as ET
import sys
from shapely.geometry import shape
from shapely.ops import transform,unary_union
from shapely.prepared import prep
from sources import ROOT,OUT,DATES,read,save
sys.path.insert(0,str(ROOT/"tools_local"))
from third_development_footprint.admit import footprint,safe_coverage
from make_searchable_sea import TO_METERS
from score_ground import reference_by_product


def main():
    prior=ROOT/"rolling_origin/private"
    ids={p.stem for p in (prior/"train_vh").glob("*.npy")}
    training=[r for r in read(prior/"base_records.json") if r["id"] in ids]
    scenes=sorted({r["scene"] for r in training})
    assert len(training)==328 and len(scenes)==5
    xml=ROOT/"intake_local/full_labels/train"
    charts=unary_union([footprint(ET.parse(xml/("DB_OPENSAR_VD_"+r["id"]+".xml")).getroot()) for r in training])
    safe=unary_union([safe_coverage(s) for s in scenes])
    result={}
    for day in DATES:
        fp=ROOT/"later_acquisitions"/day/"private"
        scene=read(fp/"selection.json")["product"]
        assert scene not in scenes
        result[day]={}
        for coast in ("ne","gshhg"):
            w,=read(fp/("water_"+coast+".geojson"))["features"]
            water=shape(w["geometry"])
            disjoint=water.difference(safe)
            refs=reference_by_product(fp/"source.csv",{scene:prep(disjoint)})[scene]
            result[day][coast]=dict(reference_area_km2=w["properties"]["area_km2"],
                training_328_chart_overlap_km2=transform(TO_METERS,water.intersection(charts)).area/1e6,
                outside_training_full_safe_km2=transform(TO_METERS,disjoint).area/1e6,
                reference_counts_outside_training_full_safe=dict(Counter(role for role,_ in refs)))
    save(OUT/"overlap.json",result)


if __name__=="__main__":
    main()
