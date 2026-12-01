"""Associate dataset geometry with independently reconstructed April survey support."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timedelta
import argparse,csv,re,sys
from io import BytesIO,StringIO
from pathlib import Path

import numpy as np
from scipy import ndimage
from shapely import make_valid,segmentize
from shapely.geometry import Point,Polygon,box,shape
from shapely.ops import transform,unary_union
import tifffile
from archives import HERE,STUDY,Directory,fetch,json,zen_record,write_atomic

sys.path.insert(0,str(STUDY/"denmark_rd_blind_search"))
sys.path.insert(0,str(STUDY/"tools_local"))
from pyproj import Transformer
from search import domain_geometry,ring_sum

DATE="20240403"
SELECTED=("20240403T052438","20240403T052503")
CDSE="https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
# The upstream sea-grid writer stores UTM 33N coordinates in xy.
TO=Transformer.from_crs(4326,32633,always_xy=True).transform
stamp=lambda s:datetime.strptime(s,"%Y%m%dT%H%M%S")


def rebuild_domains(cache):
    base=STUDY/"denmark_iw3_repeat"
    groups={}
    for i in range(7,35,3):
        conf=json.loads((base/f"blind_{i}_120.json").read_bytes())
        assert conf["group"]==i and not conf["used_ais"]
        parts=[]
        for r in conf["parts"]:
            with np.load(base/"private"/str(i)/("sea_"+r["suffix"]+".npz"),allow_pickle=False) as grid:
                mask=grid["mask"]
                xy=np.full((*mask.shape,2),np.nan);xy[mask]=grid["xy"]
                rd,focused=grid["power"],grid["reference"]
            valid=mask & np.isfinite(rd) & (rd>0) & np.isfinite(focused) & (focused>0)
            core=ndimage.binary_erosion(valid,structure=np.ones((3,3)),border_value=0)&(ring_sum(valid.astype(np.int32))>=100)
            poly,_=domain_geometry(xy,core);parts.append(poly)
        groups[i]=unary_union(parts)
    union=unary_union(list(groups.values()))
    check=json.loads((STUDY/"denmark_rd_blind_search/blind_search.json").read_bytes())
    assert abs(union.area/1e6-check["combined_exposure_km2"])<1e-4
    return groups,union


def make_key(name):
    b=Path(name).name
    pat=r"(S1[ABC])_(\d{8}T\d{6})_TC_?sub(\d+)_crop(\d+).*?(\d{9})(?:_coco)?\."
    m=re.search(pat,b,re.I)
    if not m:raise ValueError("Unresolved selected member naming convention")
    return m.group(1).upper(),m.group(2).upper(),int(m.group(3)),int(m.group(4)),m.group(5)


def grds(cache):
    from urllib.parse import urlencode
    url=CDSE+"?"+urlencode({"$filter":"startswith(Name,'S1A_IW_GRDH_1SDV_20240403T052') and contains(Name,'_053265_0674B9_')",
                             "$select":"Name,ContentDate,GeoFootprint","$top":1000})
    dst=cache/"UE_agency_grds.json"
    if not dst.is_file():write_atomic(dst,fetch(url))
    items=json.loads(dst.read_bytes())["value"]
    result={}
    for d in SELECTED:
        rec,=[r for r in items if d in r["Name"].split("_")[-5] and "_COG" not in r["Name"]]
        assert rec["Name"].split("_")[-3:-1]==["053265","0674B9"]
        result[d]=rec
    return result


def run_crs(cache,crs):
    from sys import path
    path.insert(0,str(STUDY/"alternative_reference_coverage"))
    from coverage import footprints
    TO=Transformer.from_crs(4326,crs,always_xy=True).transform
    z=Directory(cache,zen_record(cache,18391027),"UEIKAP_SAR.zip")
    raw=footprints(cache.parent/"independent_pass_inventory"/"catalog_cache")
    radar,=[r for r in raw if r["slug"].startswith("s1a-") and "-053265-0674b9." in r["slug"]]
    b,e=stamp(radar["start"]),stamp(radar["end"])
    raw_geo=transform(TO,segmentize(radar["geometry"],.01))
    files=defaultdict(dict)
    season={}
    all_images=[f for f in z.files if "/images_tifs/" in f.filename and f.filename.lower().endswith(".tif")]
    times={(m[1].upper(),m[2].upper()) for f in all_images if (m:=re.search(r"(S1[ABC])_(\d{8}T\d{6})",f.filename,re.I))}
    for f in z.files:
        if not any(t in f.filename.upper() for t in SELECTED):continue
        pick=next((k for k in ("images_tifs","labels_jsons","AIS_interpolated_SAR_UEIKAP") if "/"+k+"/" in f.filename),None)
        if not pick:continue
        key=make_key(f.filename);assert pick not in files[key];files[key][pick]=f
    assert all(len(g)==3 for g in files.values())
    products=grds(cache)
    groups,native_domain=rebuild_domains(cache)
    domain=native_domain if crs==32633 else transform(Transformer.from_crs(32633,crs,always_xy=True).transform,native_domain)
    official=json.loads((STUDY/"public_segment_geometry/private/matched_bursts.geojson").read_bytes())["features"]
    assert len(official)==36
    burst_union=unary_union([transform(TO,segmentize(shape(f["geometry"]),.01)) for f in official])
    iw3=unary_union([transform(TO,segmentize(shape(f["geometry"]),.01)) for f in official if f["properties"]["index"] in groups])
    assert iw3.buffer(1000).intersection(domain).area/domain.area>.99
    def one(key):
        f=files[key];date=key[1]
        img=z.member(f["images_tifs"]);ann=json.loads(z.member(f["labels_jsons"]))
        csvrows=list(csv.DictReader(StringIO(z.member(f["AIS_interpolated_SAR_UEIKAP"]).decode("utf-8-sig"))))
        assert len(csvrows)==1 and re.fullmatch(re.escape(key[-1])+r"(?:_V[HV])?",csvrows[0]["MMSI"].strip(),flags=re.I)
        assert {cat["name"].lower() for cat in ann["categories"]}=={"wake"} and len(ann["images"])==1
        with tifffile.TiffFile(BytesIO(img)) as tf:
            page=tf.pages[0]
            assert page.shape==(512,512,3) and page.dtype==np.float32
            geo=page.tags[34735].value
            assert (2048,0,1,4326) in [geo[i:i+4] for i in range(4,len(geo),4)]
            assert (1025,0,1,1) in [geo[i:i+4] for i in range(4,len(geo),4)]
            px,py,_=page.tags[33550].value
            c0,r0,_,lon,lat,_=page.tags[33922].value
            assert c0==r0==0 and px>0 and py>0
            assert np.isfinite(page.asarray()[::32,::32]).all()
        frame=transform(TO,segmentize(box(lon,lat-512*py,lon+512*px,lat),.002))
        band=shape(products[date]["GeoFootprint"])
        zone=transform(TO,segmentize(band,.01));assert zone.buffer(30).covers(frame)
        wakes=[]
        for obj in ann["annotations"]:
            assert obj["category_id"]==ann["categories"][0]["id"]
            for seg in obj["segmentation"]:
                arr=np.array(seg,dtype=float).reshape(-1,2)
                assert np.isfinite(arr).all() and np.min(arr)>=-1 and np.max(arr)<=513
                poly=make_valid(Polygon(np.c_[lon+px*arr[:,0],lat-py*arr[:,1]]))
                wakes.append(transform(TO,segmentize(poly,.001)))
        assoc=csvrows[0]
        pt=Point(TO(float(assoc["Longitude"]),float(assoc["Latitude"])))
        ts=datetime.fromisoformat(assoc["# Timestamp"])
        return dict(key=key,frame=frame,wake=unary_union(wakes),point=pt,polygons=len(wakes),
                    date=date,offset=abs((ts-stamp(date)).total_seconds()))
    with ThreadPoolExecutor(5) as pool:res=list(pool.map(one,sorted(files)))
    def count(geom):
        a=[r for r in res if geom.intersection(r["frame"]).area>0]
        w=[r for r in res if geom.intersection(r["wake"]).area>0]
        p=[r for r in res if geom.covers(r["point"])]
        frames=unary_union([r["frame"] for r in res])
        labels=unary_union([r["wake"] for r in res])
        return dict(scope_area_km2=geom.area/1e6,overlap_with_chip_union_km2=geom.intersection(frames).area/1e6,
                    overlap_with_wake_union_km2=geom.intersection(labels).area/1e6,
                    chips_fully_covered_99_9pct=sum(geom.intersection(r["frame"]).area>=.999*r["frame"].area for r in a),
                    wakes_fully_covered_99_9pct=sum(geom.intersection(r["wake"]).area>=.999*r["wake"].area for r in w),
                    geoTIFFs_positive_area=len(a),distinct_geoTIFF_footprints=len({r["frame"].wkb for r in a}),
                    wake_label_files_with_positive_area=len(w),single_interpolated_reference_points_inside=len(p),
                    unique_anonymous_keys_of_inside_points=len({r["key"][-1] for r in p}))
    near=[(r,ts) for r in raw for sat,ts in times if r["slug"][:3].upper()==sat and
          stamp(r["start"])-timedelta(minutes=2)<=stamp(ts)<=stamp(r["end"])+timedelta(minutes=2)]
    area=unary_union([r["frame"] for r in res])
    report=dict(source_geotiff_chips=len(all_images),source_distinct_satellite_timestamps=len(times),
       source_distinct_days=len({t[:8] for s,t in times}),RFInject_arrays_screened=len(raw),temporal_2min_candidate_pairs=len(near),
       raw_products_with_candidate=len({r["slug"] for r,ts in near}),confirmed_matching_focused_GRDH_parents=[r["Name"] for r in products.values()],
       selected_source_chip_files=len(res),unique_across_selected_interpolated_keys=len({r["key"][-1] for r in res}),
       observed_annotations=sum(r["polygons"] for r in res),declared_COCO_category="wake",AIS_rows_per_member=1,
       AIS_time_offset_from_GRDH_start_seconds_range=[min(r["offset"] for r in res),max(r["offset"] for r in res)],
       phase_or_complex_echo_in_UEIKAP=False,author_image_axes="geocoded WGS84",
       common_intersection_crs=f"EPSG:{crs}",actual_common_searched_area_april_km2=domain.area/1e6,
       chip_footprint_intersection_with_searched_area_km2=domain.intersection(area).area/1e6,
       geometry_coverage={"whole_RAW_catalogue":count(raw_geo),"all_36_focused_bursts":count(burst_union),
                          "ten_IW3_nominal_footprints":count(iw3),"ten_actual_joint_support":count(domain)},
       scored_ship_detection=False,scoreable_independent_new_acquisitions=0)
    return report

def run(cache,output):
    report=run_crs(cache,32633)
    independent=run_crs(cache,3035)
    counts=("geoTIFFs_positive_area","wake_label_files_with_positive_area","single_interpolated_reference_points_inside",
            "chips_fully_covered_99_9pct","wakes_fully_covered_99_9pct")
    for scope,row in report["geometry_coverage"].items():
        assert all(row[k]==independent["geometry_coverage"][scope][k] for k in counts)
    report["independent_equal_area_check"]={"common_crs":independent["common_intersection_crs"],
                                            "geometry_coverage":independent["geometry_coverage"],
                                            "all_intersection_and_full_coverage_counts_agree":True}
    write_atomic(output/"wake_geometry.json",(json.dumps(report,indent=2)+"\n").encode())


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--cache",required=True,type=Path);ap.add_argument("--output",required=True,type=Path)
    opt=ap.parse_args();run(opt.cache.resolve(),opt.output.resolve())
