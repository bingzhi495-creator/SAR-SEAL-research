"""Admit early multi-reference measured bags and quantify event and spatial reuse."""
import argparse
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
import re
import sys
import tarfile
from xml.etree import ElementTree as ET

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import transform, unary_union
from shapely.strtree import STRtree

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"native_rd_crop_classification"))
from prepare import DAYS, polygons_source, read, rd_view, native_locations, save


def main(study,data,cohort,cache,output):
    sys.path[:0]=[str(study/"denmark_sar_teacher/private/geodeps"),str(study)]
    from pyproj import Transformer
    from rc_geolocation import ChipGeometry
    from scan_publisher_nonship import Snapshot
    import zstandard
    tr=Transformer.from_crs(4326,6933,always_xy=True)
    early=set(DAYS[:5])
    with np.load(cohort,allow_pickle=False) as z:
        mask=np.isin(z["day"],list(early))
        old=dict(zip(z["key"][mask],z["y"][mask]))
    assert len(old)==298
    labels=study/"intake_local/full_labels/train"
    roster={k:v for k,v in read(labels/"patch_to_acquisition.json")["id_to_sar_product"].items() if v.split("_")[5][:8] in early}
    sources=polygons_source(study/"engineering_local/SLCvalidation.csv",set(roster.values()))
    upstream=read(study/"engineering_local/train_val_event_map.json")["events_by_product"]
    shapes={str(x["patch"]):tuple(x["native_shape"]) for x in read(study/"chart_detection/charts_private/train/index_private.json")
            if str(x["patch"]) in roster}
    summary=defaultdict(Counter);multi={};single={};geometry={};positions={};isknown={}
    for k,s in roster.items():
        day=s.split("_")[5][:8];ct=summary[day];ct["published"]+=1
        xml=ET.parse(labels/f"DB_OPENSAR_VD_{k}.xml").getroot()
        objs=xml.findall(".//List_of_ships/Ship")
        ct["xml_"+("empty" if not objs else "single" if len(objs)==1 else "multiple")]+=1
        if k not in old and len(objs)<2:continue
        assert xml.findtext("SARData/SARProduct")==s
        sw=xml.findtext("SARData/SLCSwath");geo=xml.find("ProcessingData/Corner_Coord")
        poly=Polygon(np.column_stack([np.fromstring(geo.findtext(t),sep=" ") for t in ["Longitude","Latitude"]]))
        assert poly.is_valid
        refs,ids,tree=sources[s,sw]
        events=[];classes=[];rc_centers=[];uncertain=False
        for obj in objs:
            c=obj.find("Centroid_Position")
            lat,lon=float(c.findtext("Latitude")),float(c.findtext("Longitude"))
            e=upstream[s][f"{lat:.7f},{lon:.7f}"]
            if e["is_vessel"] is None or e["confidence"] not in ("HIGH","MEDIUM"):
                uncertain=True;continue
            ident=e["detect_id"]; cls=bool(e["is_vessel"])
            assert refs[ident][2:]==(str(cls).lower(),e["confidence"])
            events.append(ident);classes.append(cls)
            positions[day,ident]=(lat,lon)
            isknown[day,ident]=cls
            rc_centers.append((float(c.findtext("Scene_Line"))-1, float(c.findtext("Scene_Sample"))-1))
        if uncertain:
            assert k not in old;ct["multiple_with_uncertain"]+=1;continue
        if len(set(events))!=len(objs):
            assert k not in old;ct["multiple_repeated_xml_event"]+=1;continue
        hit={ids[i] for i in tree.query(poly,predicate="covers")}
        if hit!=set(events):
            assert k not in old;ct["multiple_upstream_set_mismatch"]+=1;continue
        geom=ChipGeometry.from_metadata(xml,study/"engineering_local/safe_annotations",shapes[k])
        row,col=np.array(rc_centers).T
        if not geom.valid(geom.pulse(row),col).all():
            assert k not in old;ct["multiple_invalid_any_center"]+=1;continue
        geometry[k]=transform(tr.transform,poly)
        margin=float(np.min(np.column_stack((row,col,511-row,511-col))))
        row=dict(day=day,sw=sw,events=frozenset((day,e) for e in events),pos=sum(classes),neg=len(classes)-sum(classes),
                 label=int(any(classes)),margin=margin)
        if k in old:
            assert len(objs)==1 and row["label"]==old[k]
            single[k]=row
        else:
            multi[k]=row;ct["qualified_pre_signal_ship" if row["label"] else "qualified_pre_signal_nonship"]+=1
    assert set(single)==set(old)
    old_events={e for v in single.values() for e in v["events"]};assert len(old_events)==298
    local=native_locations(study,data)
    views={};needed=set(multi)
    def accept(k,a):
        assert a.shape==shapes[k]
        views[k]=rd_view(a)
    for k in needed&set(local):accept(k,np.load(local[k],mmap_mode="r",allow_pickle=False))
    missing=needed-set(views);archive_members=len(missing)
    if missing:
        snap=Snapshot(study/"intake_local/range_cache/train/range_compressed_rescaled")
        assert snap.total==snap.limit
        with zstandard.ZstdDecompressor().stream_reader(snap,closefd=False) as stream,tarfile.open(fileobj=stream,mode="r|") as tf:
            for m in tf:
                a=re.fullmatch(r"s1[ab]-iw-raw-s-vh-.*-VD_(\d+)_rescaled\.npy",Path(m.name).name)
                if a and a[1] in missing:
                    k=a[1];accept(k,np.load(BytesIO(tf.extractfile(m).read()),allow_pickle=False));missing.remove(k)
                    if not missing:break
    assert set(views)==needed
    candidates={k:v for k,v in multi.items() if views[k] is not None}
    for k,v in multi.items():
        if views[k] is None:summary[v["day"]]["invalid_signal"]+=1
    groups=Counter(v["events"] for v in candidates.values())
    total_ev=Counter(e for v in candidates.values() for e in v["events"])
    claimed=set(old_events);chosen=[]
    for k in sorted(candidates,key=lambda x:(-candidates[x]["margin"],int(x))):
        v=candidates[k];ev=v["events"];ct=summary[v["day"]]
        if ev&old_events:ct["discard_shared_with_original"]+=1;continue
        if ev&claimed:ct["discard_shared_with_earlier_retained_bag"]+=1;continue
        chosen.append(k);claimed.update(ev)
        cls="ship_only" if v["neg"]==0 else "mixed" if v["pos"] else "nonship_only"
        ct["admitted_"+cls+"_bags"]+=1;ct["new_ship_events"]+=v["pos"];ct["new_explicit_nonship_events"]+=v["neg"]
        ct["new_explicit_nonship_events_"+cls]+=v["neg"]
    chosen.sort(key=lambda k:(multi[k]["day"],int(k)))
    # Polygon overlap is distinct from sharing an identified reference.
    for d in DAYS[:5]:
        oldkeys=[k for k in single if single[k]["day"]==d];newkeys=[k for k in chosen if multi[k]["day"]==d]
        for kind,other in [("old",oldkeys),("another_new",newkeys)]:
            if not other:continue
            polys=[geometry[k] for k in other];idx=STRtree(polys)
            for k in newkeys:
                p=geometry[k]
                hits=[p.intersection(polys[j]) for j in idx.query(p,predicate="intersects") if other[j]!=k]
                area=unary_union(hits).area if hits else 0.
                if area>1:summary[d]["area_intersects_"+kind]+=1
                if area>p.area/2:summary[d]["area_over_half_"+kind]+=1
    feats=np.stack([views[k][0] for k in chosen]) if chosen else np.empty((0,64,64),"f4")
    events=[e for k in chosen for e in multi[k]["events"]]
    assert len(set(events))==len(events) and not set(events)&old_events
    np.savez_compressed(cache/"extra.npz",x=feats,day=np.array([multi[k]["day"] for k in chosen]),
        y=np.array([multi[k]["label"] for k in chosen]),swath=np.array([multi[k]["sw"] for k in chosen]),key=np.array(chosen),
        event_latlon=np.array([positions[e] for e in events]).reshape(-1,2))
    tested=[x for x in views.values() if x]
    before_new={e for e in total_ev if e not in old_events}
    save(output,dict(per_date={d:dict(summary[d]) for d in DAYS[:5]},original_singletons=len(single),
        qualified_multi_nonzero=len(candidates),qualified_multi_signal_reads=len(views),
        read_local_single_arrays=len(views)-archive_members,read_local_train_archive=archive_members,
        identical_event_set_duplicate_bags=sum(v-1 for v in groups.values()),candidate_events_repeated_in_multiple_bags=sum(n>1 for n in total_ev.values()),
        candidate_events_already_in_singletons=len(set(total_ev)&old_events),all_allowed_new_distinct_events=len(before_new),
        all_allowed_new_distinct_nonship=sum(not isknown[e] for e in before_new),retained_bags=len(chosen),
        new_distinct_events=len(events),new_distinct_nonship=sum(not isknown[e] for e in events),
        max_column_parseval_relative_rms=max(v[2] for v in tested),max_direct_dft_difference_over_column_norm=max(v[3] for v in tested)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ["study","data","cohort","cache","output"]:p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();a.cache.mkdir(parents=True,exist_ok=True)
    main(a.study,a.data,a.cohort,a.cache,a.output)
