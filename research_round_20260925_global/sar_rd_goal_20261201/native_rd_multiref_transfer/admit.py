"""Apply the original multi-reference admission to the three historical held-development dates."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from io import BytesIO
from pathlib import Path
import os
import re
import sys
import tarfile
from xml.etree import ElementTree as ET

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import transform,unary_union
from shapely.strtree import STRtree
import zstandard

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("SAR_RD_RESEARCH_ROOT",HERE.parent))
sys.path[:0]=[str(HERE.parent/"native_rd_crop_classification"),str(ROOT/"denmark_sar_teacher/private/geodeps"),str(ROOT),str(ROOT/"tools_local")]
from prepare import DAYS,polygons_source,read,rd_view,save
from pyproj import Transformer
from rc_geolocation import ChipGeometry
from scan_publisher_nonship import Snapshot
DATES=DAYS[-3:]


def main(data):
    cache=data/HERE.name;cache.mkdir(parents=True,exist_ok=True)
    labels=ROOT/"intake_local/full_labels/train"
    catalog=read(labels/"patch_to_acquisition.json")["id_to_sar_product"]
    roster={k:p for k,p in catalog.items() if p.split("_")[5][:8] in DATES}
    truth=read(ROOT/"engineering_local/train_val_event_map.json")["events_by_product"]
    sources=polygons_source(ROOT/"engineering_local/SLCvalidation.csv",set(roster.values()))
    shapes={str(r["patch"]):tuple(r["native_shape"]) for r in read(ROOT/"chart_detection/charts_private/train/index_private.json") if str(r["patch"]) in roster}
    with np.load(data/"native_rd_crop_classification/derived/cohort.npz") as z:
        old=dict(zip(z["key"][np.isin(z["day"],DATES)], z["y"][np.isin(z["day"],DATES)]))
    assert len(old)==154 and set(old).issubset(roster) and len(set(roster.values()))==3
    projection=Transformer.from_crs(4326,6933,always_xy=True)
    counts=defaultdict(Counter);single={};eligible={};polygons={};swaths={}
    for k,prod in roster.items():
        day=prod.split("_")[5][:8];ct=counts[day];ct["published"]+=1
        xml=ET.parse(labels/f"DB_OPENSAR_VD_{k}.xml").getroot()
        objs=xml.findall(".//List_of_ships/Ship");n=len(objs)
        ct["xml_empty" if not n else "xml_single" if n==1 else "xml_multiple"]+=1
        if k not in old and n<2:continue
        assert xml.findtext("SARData/SARProduct")==prod
        sw=xml.findtext("SARData/SLCSwath")
        refs,ids,tree=sources[prod,sw]
        c=xml.find("ProcessingData/Corner_Coord")
        poly=Polygon(np.column_stack([np.fromstring(c.findtext(t),sep=" ") for t in ("Longitude","Latitude")]))
        assert poly.is_valid
        events=[];roles=[];rc=[];uncertain=False
        for o in objs:
            c=o.find("Centroid_Position")
            lat,lon=[float(c.findtext(t)) for t in ("Latitude","Longitude")]
            record=truth[prod][f"{lat:.7f},{lon:.7f}"]
            if record["is_vessel"] is None or record["confidence"] not in ("HIGH","MEDIUM"):
                uncertain=True;continue
            event=record["detect_id"];role=bool(record["is_vessel"])
            assert refs[event][2:]==(str(role).lower(),record["confidence"])
            events.append((day,event));roles.append(int(role))
            rc.append([float(c.findtext(t))-1 for t in ("Scene_Line","Scene_Sample")])
        if uncertain:
            assert k not in old;ct["excluded_any_uncertain"]+=1;continue
        if len(set(events))!=n:
            assert k not in old;ct["excluded_repeated_event_in_xml"]+=1;continue
        selected={(day,ids[i]) for i in tree.query(poly,predicate="covers")}
        if selected!=set(events):
            assert k not in old;ct["excluded_upstream_set_mismatch"]+=1;continue
        geom=ChipGeometry.from_metadata(xml,ROOT/"engineering_local/safe_annotations",shapes[k])
        row,col=np.asarray(rc).T
        if not geom.valid(geom.pulse(row),col).all():
            assert k not in old;ct["excluded_any_invalid_centre"]+=1;continue
        polygons[k]=transform(projection.transform,poly);swaths[k]=sw
        record=dict(day=day,events=set(events),ship=sum(roles),nonship=n-sum(roles),
                    margin=float(np.min(np.r_[row,col,511-row,511-col])))
        if k in old:
            assert n==1 and record["ship"]==old[k]
            single[k]=record
        else:
            assert n>=2
            eligible[k]=record;ct["qualified_pre_signal"]+=1
    baseline_events={e for r in single.values() for e in r["events"]}
    assert set(single)==set(old) and len(baseline_events)==154
    # Read measured originals only at accepted keys, with a second independent parent/time check.
    pat=re.compile(r"(s1[ab])-iw-raw-s-vh-(\d{8}t\d{6})-(\d{8}t\d{6})-(\d+)-([0-9a-f]+)-iw([123])-VD_(\d+)_rescaled\.npy",re.I)
    arc=Snapshot(ROOT/"intake_local/range_cache/train/range_compressed_rescaled")
    assert arc.limit==arc.total==10395354466
    seen=set();views={};errors=[0.,0.]
    with zstandard.ZstdDecompressor().stream_reader(arc,closefd=False) as stream,tarfile.open(fileobj=stream,mode="r|") as tf:
        for item in tf:
            m=pat.fullmatch(Path(item.name).name)
            if not m or m[7] not in eligible:continue
            k=m[7];day=eligible[k]["day"]
            assert k not in seen and item.isfile() and item.size<16_000_000
            mission,_,_,_,_,t0,t1,orbit,take,_=roster[k].lower().split("_")
            assert day==m[2][:8] and (m[1].lower(),m[4],m[5].lower(),m[6])==(mission,orbit,take,swaths[k])
            assert max(t0,m[2].lower())<min(t1,m[3].lower())
            a=np.load(BytesIO(tf.extractfile(item).read()),allow_pickle=False)
            assert a.shape==shapes[k]
            v=rd_view(a)
            seen.add(k)
            if v is None:counts[day]["excluded_invalid_signal"]+=1;continue
            views[k]=v[0]
            errors=np.maximum(errors,v[2:4])
    assert seen==set(eligible)
    marked=set(baseline_events);chosen=[]
    for k in sorted(views,key=lambda v:(-eligible[v]["margin"],int(v))):
        r=eligible[k];ct=counts[r["day"]];events=r["events"]
        if events & baseline_events:ct["excluded_shared_with_singleton"]+=1;continue
        if events & marked:ct["excluded_shared_with_other_retained_bag"]+=1;continue
        marked.update(events);chosen.append(k)
        kind="mixed" if r["ship"] and r["nonship"] else "ship_only" if r["ship"] else "nonship_only"
        ct[kind+"_bags"]+=1;ct[kind+"_ship_events"]+=r["ship"];ct[kind+"_nonship_events"]+=r["nonship"]
    chosen.sort(key=lambda k:(eligible[k]["day"],int(k)))
    # Same-day four-corner overlap is distinct from sharing identified events.
    for d in DATES:
        new=[k for k in chosen if eligible[k]["day"]==d]
        for label,other in (("original",[k for k,r in single.items() if r["day"]==d]),("other_new",new)):
            pp=[polygons[k] for k in other];tree=STRtree(pp)
            for k in new:
                poly=polygons[k]
                overlaps=[poly.intersection(pp[j]) for j in tree.query(poly,predicate="intersects") if other[j]!=k]
                area=unary_union(overlaps).area if overlaps else 0.
                counts[d]["same_day_overlaps_1m2_"+label]+=int(area>1.)
                counts[d]["same_day_overlaps_half_area_"+label]+=int(area>poly.area/2)
    all_events=[e for k in chosen for e in eligible[k]["events"]]
    assert len(all_events)==len(set(all_events)) and not set(all_events)&baseline_events
    def col(v):return np.array([eligible[k][v] for k in chosen])
    np.savez_compressed(cache/"cohort.npz",key=np.array(chosen),day=col("day"),ships=col("ship"),
                        nonships=col("nonship"),swath=np.array([swaths[k] for k in chosen]),
                        x=np.stack([views[k] for k in chosen]) if chosen else np.empty((0,64,64),"f4"))
    save(HERE/"admission.json",dict(days={d:dict(counts[d]) for d in DATES},distinct_new_bags=len(chosen),
        original_single_objects=len(baseline_events),new_distinct_events=len(all_events),all_shared_events_removed=True,
        read_original_nonzero_vh_members=len(views),max_parseval_relative=float(errors[0]),
        max_direct_dft_relative=float(errors[1]),actual_original_train_archive_bytes=arc.total))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("data",type=Path)
    main(p.parse_args().data)

