"""Build matched train-event RD windows and July 6 RD-only event/blind windows."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
from shapely.geometry import Point,shape
from shapely.prepared import prep

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
PRIVATE=OUT/"private"
sys.path.insert(0,str(ROOT))
from build_source_event_map import collapse
from rc_geolocation import ChipGeometry


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def save(p,val):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(val,indent=2)+"\n",encoding="utf8")


def load_power(k,training):
    if training:
        folders=("rolling_origin/private/new_power_vh","power_rd_dual/private/packs_vh_train",
                 "third_development_signal/private/packs","third_development_signal/additional/20200514/private/packs")
        path=next((p for f in folders if (p:=ROOT/f/(k+".npz")).is_file()),None)
        if path is None:raise ValueError("Missing admitted power file "+k)
    else:
        path=ROOT/"third_development_signal/additional/20200706/private/packs"/(k+".npz")
    with np.load(path,allow_pickle=False) as d:
        powers=d["power"]
        centers=d["centers"]
        n=int(d["sample_count"])
        header=ET.fromstring(str(d["header"].item()))
    assert powers.shape==(len(centers),64,512) and np.array_equal(centers,np.arange(0,n,16))
    return powers,centers,ChipGeometry.from_metadata(header,ROOT/"engineering_local/safe_annotations",(n,512)),header


def window(powers,centers,g,y,x):
    t=float(g.pulse(y))
    if not g.valid(t,x) or y<12 or y>499:
        return None,"outside_safe_or_fixed_vertical_window"
    i=int(np.argmin(abs(centers-t)))
    c=int(np.rint(x))
    if i<2 or i+2>=len(centers) or c<24 or c+24>512:
        return None,"edge"
    v=powers[[i-2,i,i+2],:,c-24:c+24]
    if np.max(v)<=0 or not np.isfinite(v).all():
        return None,"no_measurement"
    db=10*np.log10(np.maximum(v,1e-30))
    norm=np.clip(db-np.median(db),-30,30)/15
    return norm.astype(np.float16),"ok"


def prepare():
    PRIVATE.mkdir(parents=True,exist_ok=True)
    tr=read(ROOT/"rolling_origin/private/train_records.json")
    training={r["id"]:r for r in tr}
    held=ROOT/"third_development_footprint/additional/20200706/private"
    held_ids=read(held/"selection.json")
    val_scene=held_ids["product"]
    water=prep(shape(read(held/"water_ne.geojson")["features"][0]["geometry"]))
    with (held/"source.csv").open(encoding="utf8",newline="") as f:
        records=defaultdict(list)
        for row in csv.DictReader(f):
            assert row["SLC_product_identifier"]==val_scene
            records[row["detect_id"]].append(row)
    primary={}
    lookup={}
    for event,rows in records.items():
        obj,_=collapse(rows)
        if obj["confidence"] not in ("MEDIUM","HIGH") or obj["is_vessel"] is None:continue
        lat,lon=float(rows[0]["detect_lat"]),float(rows[0]["detect_lon"])
        if not water.covers(Point(lon,lat)):continue
        primary[event]=int(obj["is_vessel"])
        lookup[(round(lat,7),round(lon,7))]=event
    assert Counter(primary.values())=={1:24,0:3}
    blind=read(ROOT/"rolling_proposals/expanded/20200706/private/zero100.json")
    assert set(blind)==set(held_ids["chart_ids"])
    report={"held_source_classes_before_window":dict(Counter(primary.values()))}
    for split,keys in (("train",training),("july06",held_ids["chart_ids"])):
        rows,features=[],[]
        used=set()
        observed=Counter()
        retained_by_scene=defaultdict(Counter)
        blind_windows,blind_indices=[],[]
        blind_reasons=Counter()
        offset=0
        for k in sorted(keys,key=int):
            power,centers,g,meta=load_power(k,split=="train")
            xp=ROOT/f"intake_local/full_labels/train/DB_OPENSAR_VD_{k}.xml"
            xml=ET.parse(xp).getroot()
            product=xml.findtext("SARData/SARProduct")
            assert product==meta.findtext("SARData/SARProduct") and xml.findtext("SARData/SLCSwath")==meta.findtext("SARData/SLCSwath")
            for name in ("SARData_Line","SARData_Sample","Latitude","Longitude"):
                assert np.array_equal(np.fromstring(xml.findtext("ProcessingData/Corner_Coord/"+name),sep=" "),
                                      np.fromstring(meta.findtext("ProcessingData/Corner_Coord/"+name),sep=" "))
            if split=="train":
                assert product==training[k]["scene"]
                assert (ROOT/f"slc_local/train/DB_OPENSAR_VD_{k}_SLC_VH.tiff").is_file()
                assert product.split("_")[6] < val_scene.split("_")[5]
            else:
                assert product==val_scene
            objects=xml.findall(".//List_of_ships/Ship")
            if split=="train":assert len(objects)==len(training[k]["objects"])
            for j,obj in enumerate(objects):
                c=obj.find("Centroid_Position")
                if split=="train":
                    known=training[k]["objects"][j]
                    if known["role"] not in ("ship","nonship"):continue
                    event,y=known["event"],int(known["role"]=="ship")
                else:
                    event=lookup.get((round(float(c.findtext("Latitude")),7),round(float(c.findtext("Longitude")),7)))
                    if event is None:continue
                    y=primary[event]
                row,col=float(c.findtext("Scene_Line"))-1,float(c.findtext("Scene_Sample"))-1
                if (product,event) in used:continue
                x,status=window(power,centers,g,row,col)
                observed[(status,y)]+=1
                if x is None:continue
                used.add((product,event))
                retained_by_scene[product][y]+=1
                rows.append(dict(chart=k,scene=product,event=event,y=y,row=row,col=col))
                features.append(x)
            if split=="july06":
                for i,b in enumerate(blind[k]["boxes"]):
                    x,status=window(power,centers,g,(b[1]+b[3])/2,(b[0]+b[2])/2)
                    blind_reasons[status]+=1
                    if x is not None:
                        blind_windows.append(x)
                        blind_indices.append(offset+i)
                offset+=len(blind[k]["boxes"])
        save(PRIVATE/(split+"_events.json"),rows)
        np.save(PRIVATE/(split+".npy"),np.stack(features),allow_pickle=False)
        report[split]=dict(charts_scanned=len(keys),retained_ship=sum(v["y"] for v in rows),
             retained_nonship=sum(1-v["y"] for v in rows),rows_by_scene=retained_by_scene,
             attempt_counts={f"{note}_{y}":v for (note,y),v in observed.items()})
        if split=="july06":
            np.save(PRIVATE/"blind_windows.npy",np.stack(blind_windows),allow_pickle=False)
            np.save(PRIVATE/"blind_indices.npy",np.array(blind_indices),allow_pickle=False)
            report["blind"]=dict(charts=len(keys),proposals=offset,valid=len(blind_indices),fallback=offset-len(blind_indices),
                                 reasons=dict(blind_reasons))
    save(OUT/"admission.json",report)
    print(report)


if __name__=="__main__":
    prepare()
