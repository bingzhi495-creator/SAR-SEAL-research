"""Audit pulse-to-ground registration against focused references without fitting a detector."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from pyproj import Geod, Transformer
from shapely.geometry import mapping
from shapely.ops import transform, unary_union

from audit_source_coverage import parse_patches
from rc_geolocation import ChipGeometry


GEOD = Geod(ellps="WGS84")
EQUAL_AREA = Transformer.from_crs(4326,6933,always_xy=True)


def stats(values):
    x=np.asarray(values,dtype=float)
    return {"n":len(values),"median":float(np.median(x)), "p90":float(np.percentile(x,90)),
            "p95":float(np.percentile(x,95)),"max":float(x.max())}


def box(obj, name):
    node = obj.find(name)
    if node is None:
        return None
    try:
        top,left,bottom,right = (float(node.findtext(k)) for k in ("Top","Left","Bottom","Right"))
    except (TypeError,ValueError):
        return None
    if not (np.isfinite([top,left,bottom,right]).all() and top<=bottom and left<=right):
        return None
    return np.array([(top+bottom)/2,(left+right)/2])


def geodesic(pair,lat2,lon2):
    lat,lon=pair
    return float(GEOD.inv(float(lon),float(lat),lon2,lat2)[2])


def register(obj, g):
    center=obj.find("Centroid_Position")
    cr,cc = [float(center.findtext("Scene_"+n))-1 for n in ("Line","Sample")]
    lat,lon = [float(center.findtext(n)) for n in ("Latitude","Longitude")]
    z={"known_focused_to_corner_grid_geo_m":geodesic(g.geo(cr,cc),lat,lon),
       "known_focused_to_safe_grid_geo_m":geodesic(g.safe_geo(cr,cc),lat,lon)}
    published=box(obj,"BoundingBox_RC_Local")
    original=box(obj,"BoundingBox")
    if published is None or original is None:
        return z
    t,x=published
    fr,fc=original-1
    nr,_=g.focused_label(t,x)
    r0,_=g.focused(t,x)
    physical=g.nominal_to_physical(t)
    r,_=g.focused(physical,x)
    z.update(nominal_midpoint_abs_focus_box_rows=float(abs(nr-fr)),abs_focus_box_columns=float(abs(x-fc)),
             corrected_midpoint_abs_focus_box_rows=float(abs(r-fr)),
             uncorrected_midpoint_abs_focus_box_rows=float(abs(r0-fr)),
             corrected_midpoint_abs_focus_centroid_rows=float(abs(r-cr)),
             corrected_midpoint_abs_focus_centroid_columns=float(abs(x-cc)),
             corrected_midpoint_to_reference_geo_m=geodesic(g.geo(r,x),lat,lon),
             uncorrected_midpoint_to_reference_geo_m=geodesic(g.geo(r0,x),lat,lon))
    return z


def run(args):
    paths={}
    for folder in args.rc_dirs:
        for p in folder.glob("*_rescaled.npy"):
            match=re.search(r"VD_(\d+)_rescaled",p.name,re.I)
            if match:
                paths[match[1]]=p
    if args.cohort:
        fixed=json.loads(args.cohort.read_text())["measured_patch_ids"]
        paths={str(i):paths[str(i)] for i in fixed}
    records=parse_patches((args.cache/(args.split+"_labels.tar.zst")).read_bytes())
    out, offsets, features = {},{},[]
    pooled=defaultdict(lambda:defaultdict(list))
    for product,patches in sorted(records.items()):
        counts=Counter()
        samples=defaultdict(lambda:defaultdict(list))
        scene_geometries=defaultdict(list)
        for patch in patches:
            idx=patch.findtext("Scene_Info/Scene_ID").split("_")[-1]
            measured=idx in paths
            shape=np.load(paths[idx],mmap_mode="r",allow_pickle=False).shape if measured else (1,512)
            g=ChipGeometry.from_metadata(patch,args.safe,shape)
            offsets[idx]=int(g.nominal_to_physical(0))
            flag="top_clipped" if g.clipped_origin else "uncropped_origin"
            counts["patches"]+=1
            counts[flag+"_patches"]+=1
            if measured:
                counts["height_measured"]+=1
                samples["all"]["height_abs_error_pulses"].append(abs(g.expected_height()-g.rc_height))
                geom=unary_union(g.searchable_polygons())
                if not geom.is_empty:
                    scene_geometries[flag].append(geom)
                    if args.features_local:
                        features.append({"type":"Feature","geometry":mapping(geom),
                                         "properties":{"product":product,"id":idx,"origin":flag}})
            elif args.split=="val":
                raise ValueError("Validation requires all 311 measured pulse array shapes")
            for obj in patch.findall(".//List_of_ships/Ship"):
                z=register(obj,g)
                for group in ("all",flag):
                    for k,v in z.items():
                        samples[group][k].append(v)
        def area(polys):
            return transform(EQUAL_AREA.transform,unary_union(polys)).area/1e6
        all_shapes=scene_geometries["uncropped_origin"]+scene_geometries["top_clipped"]
        out[product]={"counts":dict(counts),"residuals":{f:{k:stats(v) for k,v in d.items()} for f,d in samples.items()},
                      "safe_vh_sha256":{f"IW{i}":hashlib.sha256((args.safe/product/f"IW{i}.xml").read_bytes()).hexdigest() for i in (1,2,3)},
                      "pre_coast_search_center_area_km2":{"all_measured":area(all_shapes),
                       "uncropped_origin":area(scene_geometries["uncropped_origin"])}}
        for group, d in samples.items():
            for k,v in d.items():
                pooled[group][k].extend(v)
    payload={"split":args.split,"scenes":out,"focus_pixels":"0-based zero-Doppler chip pixels",
             "pooled":{f:{k:stats(v) for k,v in d.items()} for f,d in pooled.items()},
             "measured_patch_ids": sorted(int(idx) for idx in offsets if idx in paths),
             "report_only":"geometry and source label consistency; no predictions or object scores"}
    if args.features_local:
        args.features_local.write_text(json.dumps({"type":"FeatureCollection","features":features}),encoding="utf8")
    if args.offsets_local:
        args.offsets_local.write_text(json.dumps(offsets),encoding="utf8")
    args.summary.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n",encoding="utf8")


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--split",choices=["train","val"],required=True)
    cli.add_argument("--cache",type=Path,required=True)
    cli.add_argument("--safe",type=Path,required=True)
    cli.add_argument("--rc-dirs",type=Path,nargs="+",required=True)
    cli.add_argument("--summary",type=Path,required=True)
    cli.add_argument("--cohort",type=Path,help="Use the measured RC patch IDs in an existing audit")
    cli.add_argument("--features-local",type=Path)
    cli.add_argument("--offsets-local",type=Path)
    run(cli.parse_args())
