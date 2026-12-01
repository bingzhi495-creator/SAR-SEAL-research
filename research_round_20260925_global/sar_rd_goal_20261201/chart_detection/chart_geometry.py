"""Prepare nominal-box offsets, focused-source centres and valid grids, with no detector scores."""
import argparse
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rc_geolocation import ChipGeometry


def prepare_geometry(labels, annotations, output):
    for split, expected_count in (("train",2671),("val",311)):
        out = {}
        masks = {}
        for path in (labels/split).glob("DB_OPENSAR_VD_*.xml"):
            patch = path.stem.rsplit("_",1)[1]
            xml = ET.parse(path).getroot()
            geometry = ChipGeometry.from_metadata(xml,annotations,(100_000,512))
            objects = []
            for obj in xml.findall(".//List_of_ships/Ship"):
                row = float(obj.findtext("Centroid_Position/Scene_Line"))-1
                col = float(obj.findtext("Centroid_Position/Scene_Sample"))-1
                t = float(geometry.pulse(row))
                objects.append([t,col,bool(geometry.valid(t,col))])
            height = geometry.expected_height()
            grid = geometry.valid(np.arange((height+15)//16)[:,None]*16,np.arange(128)[None,:]*4+2)
            masks[patch] = np.packbits(grid,axis=1)
            out[patch] = {"height_untruncated_lower_edge":height,"delta":int(geometry.nominal_to_physical(0)),
                          "centers":objects}
        if len(out) != expected_count:
            raise ValueError(f"Incomplete {split} label scope")
        (output/split).mkdir(parents=True,exist_ok=True)
        (output/split/"geometry_private.json").write_text(json.dumps(out),encoding="utf8")
        np.savez_compressed(output/split/"valid_grid_private.npz",**masks)
        print(split,"geometries",len(out),"origin corrections",sum(v['delta']!=0 for v in out.values()),flush=True)


def align_record(record, geometry):
    h,w = record["native_shape"]
    if h > geometry["height_untruncated_lower_edge"] or len(record["objects"]) != len(geometry["centers"]):
        raise ValueError("Geometry-to-payload discrepancy")
    for obj,(t,c,valid) in zip(record["objects"],geometry["centers"]):
        obj["center"] = [t,c] if valid and 0<=t<h and 0<=c<w else None
        box = obj["box"]
        obj["box_status"] = "absent"
        if box is None:
            continue
        top,bot,left,right = box
        top += geometry["delta"]
        bot += geometry["delta"]
        if not (top<=bot and left<=right and (0<=(top+bot)/2<h) and (0<=(left+right)/2<w)):
            obj["box"] = None
            obj["box_status"] = "center_outside_or_reversed"
            continue
        obj["box"] = [max(0,top),min(h-1,bot),max(0,left),min(w-1,right)]
        obj["box_status"] = "uncensored" if obj["box"]==[top,bot,left,right] else "censored"
    return record


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("labels",type=Path)
    p.add_argument("annotations",type=Path)
    p.add_argument("output",type=Path)
    args = p.parse_args()
    prepare_geometry(args.labels,args.annotations,args.output)
