"""Sample measured historic focused radar sea windows independent of image brightness."""
import argparse
import csv
from functools import lru_cache
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree
from shapely.geometry import Point,box
from shapely.ops import transform
import tifffile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
LOCAL=HERE/"private"
sys.path.insert(0,str(ROOT/"denmark_source_transfer"))
from prepare_source import samples, dump
from source_audit import approx_epsg, sphere, gshhg_layer, TO_DEGREES, water_mask
from pyproj import Geod, Transformer

GEOD=Geod(ellps="WGS84")


def reference_locations(products):
    locations=set()
    with (ROOT/"engineering_local/SLCvalidation.csv").open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            if r["SLC_product_identifier"] in products:
                locations.add((float(r["detect_lon"]),float(r["detect_lat"])))
    return np.array(sorted(locations))


def mapper(annotation):
    xml=ET.parse(annotation)
    pts=sorted((int(p.findtext("line")),int(p.findtext("pixel")),float(p.findtext("longitude")),
                float(p.findtext("latitude"))) for p in xml.findall(".//geolocationGridPoint"))
    a=np.asarray(pts)
    axes=[np.unique(a[:,i]) for i in (0,1)]
    return RegularGridInterpolator(axes,a[:,2:].reshape(len(axes[0]),len(axes[1]),2))


def candidates(scene, native, page, folder):
    ny,nx=page.shape
    sy,sx=page.tilelength,page.tilewidth
    cols=(nx+sx-1)//sx
    rc=[]
    for file in folder.glob("*.deflate"):
        idx=int(file.stem)
        tile_y,tile_x=divmod(idx,cols)
        y0,x0=tile_y*sy,tile_x*sx
        y1,x1=min(y0+sy,ny),min(x0+sx,nx)
        for y in range(((y0+24+71)//72)*72,y1-24,72):
            for x in range(((x0+24+71)//72)*72,x1-24,72):
                rc.append((y,x))
    rc=np.array(sorted(rc,key=lambda p:hashlib.sha256(f"sea-background-v1/{scene}/{p[0]}/{p[1]}".encode()).digest()))
    ll=native(rc)
    pitches=np.column_stack([GEOD.inv(ll[:,0],ll[:,1],*native(rc+step).T)[2] for step in ((12,0),(0,12))])
    return rc,ll,pitches


def scene_background(row, folder, shore, all_ref, tree):
    native=mapper(folder/"vh.xml")
    with tifffile.TiffFile(BytesIO((folder/"tiff_head.bin").read_bytes())) as t:
        page=t.pages[0]
        rc,ll,pitch=candidates(row["slc"],native,page,folder)
        epsg=approx_epsg(ll)
        proj=Transformer.from_crs(4326,epsg,always_xy=True)
        e,n=proj.transform(*ll.T)
        bounds=(*list(ll.min(axis=0)-[.06,.04]),*list(ll.max(axis=0)+[.06,.04]))
        ne=transform(proj.transform,water_mask(bounds).context)
        gf=transform(proj.transform,transform(TO_DEGREES,gshhg_layer(shore,"f",1,box(*bounds))))
        near,index=tree.query(sphere(ll),k=min(8,len(all_ref)))
        powers=[]; chosen=[]; refdist=[]; coastdist=[]
        cursor=0
        while len(chosen)<64 and cursor<len(rc):
            qualified=[]
            while cursor<len(rc) and len(qualified)<80:
                i=cursor;cursor+=1
                if (pitch[i]<108).any() or (pitch[i]>132).any() or near[i,0]<1200:
                    continue
                neighbors=all_ref[index[i]]
                radii=GEOD.inv(np.full(len(neighbors),ll[i,0]),np.full(len(neighbors),ll[i,1]),
                               neighbors[:,0],neighbors[:,1])[2]
                if min(radii)<1200:
                    continue
                point=Point(e[i],n[i])
                ds=[land.distance(point) if not land.is_empty else np.inf for land in (ne,gf)]
                if min(ds)<=400:
                    continue
                qualified.append((i,min(radii),min(ds)))
            if not qualified:
                break
            vals, good=samples(page,folder,t.byteorder,rc[[x[0] for x in qualified]])
            for val,j in zip(vals,good):
                i,dist,coast=qualified[j]
                if chosen:
                    other=ll[chosen]
                    between=GEOD.inv(np.full(len(other),ll[i,0]),np.full(len(other),ll[i,1]),*other.T)[2]
                    if np.min(between)<600:continue
                chosen.append(i);powers.append(val);refdist.append(dist);coastdist.append(coast)
                if len(chosen)==64:break
    return np.asarray(powers),ll[chosen],pitch[chosen],dict(grid_candidates=len(rc), inspected_in_fixed_order=cursor,
        kept=len(chosen), min_geodesic_to_known_reference_m=min(refdist) if refdist else None,
        smallest_finite_distance_to_both_coasts_m=min((d for d in coastdist if np.isfinite(d)),default=None))


def run(cache):
    LOCAL.mkdir(exist_ok=True)
    roster=sorted(json.loads((ROOT/"external_focused_objects/admission.json").read_text()),key=lambda r:(r["date"],r["slc"]))
    all_ref=reference_locations({r["slc"] for r in roster})
    tree=cKDTree(sphere(all_ref))
    powers=[];loc=[];scenes=[];held=[];pitch=[];summary=[]
    with ZipFile(ROOT/"engineering_local/gshhg-shp-2.3.7.zip") as shore:
        for i,row in enumerate(roster):
            a,ll,delta,rec=scene_background(row,cache/row["grd_measured"],shore,all_ref,tree)
            powers.append(a);loc.append(ll);pitch.append(delta)
            scenes.extend([i]*len(a));held.extend([row["source_holdout"]]*len(a))
            summary.append(dict(day=row["date"], held=row["source_holdout"], **rec))
    power=np.concatenate(powers);ll=np.concatenate(loc);h=np.array(held)
    # Keep local source coordinates only for independent geographic checks.
    np.savez_compressed(LOCAL/"weak.npz",power=power.astype(np.float32),ll=ll,scene=np.array(scenes),held=h)
    close=cKDTree(sphere(ll[~h])).query(sphere(ll[h]))[0]
    dump(HERE/"admission.json",dict(scene_records=summary, all_known_reference_locations=len(all_ref),
        train_windows=int((~h).sum()),held_windows=int(h.sum()), nearest_weak_train_to_weak_holdout_m=float(close.min()),
        held_weak_with_train_within_600m=int((close<=600).sum()),
        observed_spacing_m_min_median_max={k:np.percentile(np.concatenate(pitch)[:,j],[0,50,100]).tolist()
                                          for j,k in enumerate(("row","column"))}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache",type=Path)
    run(parser.parse_args().cache)
