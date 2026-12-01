"""Recover the original working points from saved predictions with an independent match implementation."""
from collections import Counter
import re
import sys
from xml.etree import ElementTree as ET
from sources import OUT,ROOT,LOCAL,DATES,read,save
from transfer import MODELS, scores
sys.path.insert(0,str(ROOT/"tools_local"))
from shapely.geometry import shape
from shapely.prepared import prep
from chart_prior.experiment import coordinates
from paired_detector.check import checkpoint,score_calls
from validation_miss_audit import reference
from rc_geolocation import ChipGeometry


def main():
    expected=read(OUT/"results.json")
    counts=Counter()
    details={}
    for day in DATES:
        work=ROOT/"later_acquisitions"/day/"private"
        roster=read(work/"selection.json")
        scene=roster["product"]
        dims=read(work/"native_shapes.json")
        area_by_chip={str(f["properties"]["id"]):prep(shape(f["geometry"])) for f in read(work/"searchable.geojson")["features"]}
        geometry={}
        files=sorted((work/"native").glob("*-vh-*-VD_*_rescaled.npy"))
        for f in files:
            k=re.search(r"VD_(\d+)_rescaled",f.name)[1]
            xml=ET.parse(work/"native"/("DB_OPENSAR_VD_"+k+".xml")).getroot()
            geometry[k]=ChipGeometry.from_metadata(xml,ROOT/"engineering_local/safe_annotations",dims[k])
        assert set(geometry)==set(roster["chart_ids"])==set(area_by_chip)
        calls={m:coordinates(geometry,boxes=read(LOCAL/day/(m+".json"))) for m in MODELS}
        details[day]={}
        for mask in ("ne","gshhg"):
            water,=read(work/("water_"+mask+".geojson"))["features"]
            area=water["properties"]["area_km2"]
            sea=prep(shape(water["geometry"]))
            refs=reference(work/"source.csv",{scene:sea})[scene]
            n=sum(r["role"]=="ship" for r in refs)
            target=expected[mask]["by_date"][day]["models"]
            ids={}
            for m,candidates in calls.items():
                placed=[(i,*r) for i,r in enumerate(candidates) if sea.covers(r[3]) and area_by_chip[r[2]].covers(r[3])]
                marks,mapped=score_calls(refs,placed)
                assert len(set(mapped.values()))==target[m]["all_emitted_tp"]
                ids[m]={}
                for pt,cut in scores()[m].items():
                    record=target[m]["workpoints"][pt]
                    if cut is None:
                        assert record is None
                        counts["undefined"]+=1
                    else:
                        checkpoint(marks,cut,n,area,record)
                        counts["actual"]+=1
                        ids[m][pt]={mapped[i] for s,k,i in marks if k=="tp" and s>=cut}
            overlap={}
            for first,second,pt in (("vh","vv","strict"),("vh","paired","coverage"),("vh","dual","strict")):
                a,b=ids[first][pt],ids[second][pt]
                overlap[first+"_"+second+"_"+pt]=dict(common=len(a&b),only_first=len(a-b),only_second=len(b-a))
            details[day][mask]=overlap
    save(OUT/"recheck.json",dict(workpoints=dict(counts),matched_reference_overlap=details))


if __name__=="__main__":
    main()
