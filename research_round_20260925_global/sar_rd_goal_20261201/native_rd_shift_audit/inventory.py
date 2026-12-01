"""Recount permitted public training dates without loading images, coordinates, or identifiers into outputs."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET
import numpy as np
from shapely.geometry import Point, Polygon
from shapely.strtree import STRtree

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("SAR_RD_RESEARCH_ROOT",HERE.parent))
sys.path.insert(0,str(ROOT))
from build_source_event_map import collapse
from rc_geolocation import ChipGeometry

EARLY=("20200407","20200421","20200511","20200514","20200630")
DEV=("20200719","20200724","20200824","20200910")
EXTRA=("20200706",)
DAYS=(*EARLY,*EXTRA,*DEV)
def get(path):
    return json.loads(path.read_bytes())
def put(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")
def dayof(scene):
    return scene.split("_")[5][:8]
def role(event):
    if event["confidence"] not in ("MEDIUM","HIGH") or event["is_vessel"] is None:
        return "unknown"
    return "ship" if event["is_vessel"] else "nonship"


def loose():
    roots=[ROOT/"intake_local/full_training/train",ROOT/"intake_local/full_training/publisher_nonship/train",
           ROOT/"intake_local/train",ROOT/"intake_local/publisher_nonship/train",
           ROOT/"third_development_signal/private/native",
           *(ROOT/"third_development_signal/additional"/d/"private/native" for d in ("20200514","20200706","20200719")),
           *(ROOT/"later_acquisitions"/d/"private/native" for d in DEV[1:])]
    result={}
    for folder in roots:
        for path in folder.glob("*-s-vh-*_rescaled.npy"):
            m=re.search(r"-VD_(\d+)_rescaled.npy$",path.name)
            if m:result.setdefault(m[1],path)
    for path in (ROOT/"native_background/private/rc_vh").glob("*.npy"):
        result.setdefault(path.stem,path)
    return result


def build():
    xml_root=ROOT/"intake_local/full_labels/train"
    acquisition=get(xml_root/"patch_to_acquisition.json")["id_to_sar_product"]
    scenes=set(acquisition.values())
    assert {dayof(s) for s in scenes}==set(DAYS) and len(scenes)==len(DAYS)
    numbers=Counter(dayof(s) for s in acquisition.values())
    old=get(ROOT/"chart_detection/charts_private/train/index_private.json")
    shapes={str(v["patch"]):v["native_shape"] for v in old}
    assert len(shapes)==len(acquisition)==2671 and set(shapes)==set(acquisition)
    cached=loose()
    assert set(cached)<=set(acquisition)
    header_errors=Counter()
    for k,path in cached.items():
        a=np.load(path,mmap_mode="r",allow_pickle=False)
        assert list(a.shape)==shapes[k] and a.ndim==2 and a.shape[1]==512 and a.dtype==np.complex64
        header_errors[dayof(acquisition[k])]+=1
    raw=defaultdict(list)
    with (ROOT/"engineering_local/SLCvalidation.csv").open(encoding="utf-8-sig",newline="") as csvfile:
        for r in csv.DictReader(csvfile):
            s=r["SLC_product_identifier"]
            if s in scenes:
                key=f"{float(r['detect_lat']):.7f},{float(r['detect_lon']):.7f}"
                raw[s,key].append(r)
    entries={}
    points=defaultdict(list);keys=defaultdict(list)
    previous=get(ROOT/"engineering_local/train_val_event_map.json")["events_by_product"]
    for (scene,key),rows in raw.items():
        event,_=collapse(rows)
        entries[scene,key]=event
        if key in previous[scene]:
            for field in ("detect_id","is_vessel","confidence","swath_indices"):
                assert event[field]==previous[scene][key][field]
        for sw in event["swath_indices"]:
            lat,lon=map(float,key.split(","))
            points[scene,sw].append(Point(lon,lat));keys[scene,sw].append(key)
    tree={k:STRtree(v) for k,v in points.items()}
    stats=defaultdict(Counter);distinct=defaultdict(lambda:defaultdict(set));samples={}
    for k,s in acquisition.items():
        d=dayof(s);t=ET.parse(xml_root/f"DB_OPENSAR_VD_{k}.xml").getroot()
        sw=t.findtext("SARData/SLCSwath")
        assert t.findtext("SARData/SARProduct")==s
        c=t.find("ProcessingData/Corner_Coord")
        polygon=Polygon(zip(np.fromstring(c.findtext("Longitude"),sep=" "),np.fromstring(c.findtext("Latitude"),sep=" ")))
        upstream={keys[s,sw][i] for i in tree[s,sw].query(polygon,predicate="covers")} if (s,sw) in tree else set()
        xml=[]
        for o in t.findall(".//List_of_ships/Ship"):
            p=o.find("Centroid_Position")
            ident=f"{float(p.findtext('Latitude')):.7f},{float(p.findtext('Longitude')):.7f}"
            ev=entries[s,ident]
            assert sw in ev["swath_indices"]
            xml.append((ident,role(ev),float(p.findtext("Scene_Line"))-1,float(p.findtext("Scene_Sample"))-1))
        assert len(xml)==int(t.findtext("ProcessingData/StatisticsReport/Number_of_ships"))
        kinds={x[1] for x in xml};signed={x[0] for x in xml}
        st=stats[d];st["charts"]+=1
        st["xml_empty"]+=int(not xml)
        st["xml_contains_known_ship"]+=int("ship" in kinds)
        st["xml_only_known_nonship_one_or_more"]+=int(kinds=={"nonship"})
        st["xml_other_no_known_ship"]+=int(bool(xml) and "ship" not in kinds and kinds!={"nonship"})
        st["xml_single_reference"]+=int(len(xml)==1)
        st["same_subswath_foothas_extra_source"]+=int(bool(upstream-signed))
        st["xml_point_outside_geographic_quadrilateral"]+=int(bool(signed-upstream))
        st["empty_xml_but_known_ship_in_same_swath_corners"]+=int(not xml and any(role(entries[s,key])=="ship" for key in upstream))
        if len(xml)==1:
            key,v,r,col=xml[0];st["xml_single_"+v]+=1
            if v in ("ship","nonship") and upstream=={key}:
                st["single_geographically_concordant_"+v]+=1
                distinct[d]["single_concordant_"+v].add(entries[s,key]["detect_id"])
                geom=ChipGeometry.from_metadata(t,ROOT/"engineering_local/safe_annotations",shapes[k])
                pulse=geom.pulse(r)
                assert entries[s,key]["detect_id"]
                if 0<=pulse<shapes[k][0] and 0<=col<512 and geom.valid(pulse,col):
                    st["single_concordant_valid_center_"+v]+=1
                    distinct[d]["single_concordant_valid_"+v].add(entries[s,key]["detect_id"])
        if k in cached:
            address=(d,sw)
            if address not in samples or int(k)<samples[address][0]:
                samples[address]=(int(k),cached[k])
    out={}
    for d in DAYS:
        assert stats[d]["charts"]==numbers[d]
        assert sum(stats[d][f] for f in ("xml_empty","xml_contains_known_ship","xml_only_known_nonship_one_or_more","xml_other_no_known_ship"))==numbers[d]
        out[d]=dict(**stats[d],local_loose_complex_vh_images=header_errors[d],
                    archive_index_with_native_shape=numbers[d],
                    distinct_source_events={k:len(v) for k,v in distinct[d].items()})
    return out,samples


if __name__=="__main__":
    result,_=build()
    put(HERE/"inventory.json",dict(dates=result,main_dates=(*EARLY,*DEV),historical_calibration_only=EXTRA,
        loose_count_scope="Union of named ordinary folders in loose(); archive adds remaining train charts.",
        label_scope="Single medium/high event, same product/swath geographic polygon agrees with upstream, independent SAFE/pulse-center test; energy not checked for every chart."))
