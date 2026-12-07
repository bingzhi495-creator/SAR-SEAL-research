"""Clip official sea and fairway geometry to 311802 and audit anonymous AIS coverage."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
import json
from math import cos, radians, sin, sqrt, tan
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from PIL import Image
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import transform, unary_union

ROOT = Path(__file__).resolve().parent.parent
INTERFACE = ROOT / "horten_moss_iw311802_position_interface" / "position_interface.py"
N50 = "https://nedlasting.geonorge.no/geonorge/Basisdata/N50Kartdata/GML/Basisdata_"
FARLED = "https://wfs.geonorge.no/skwms1/wfs.farled"
FKB = "https://wms.geonorge.no/skwms1/wms.fkb"
GML = "{http://www.opengis.net/gml/3.2}"
SHORE_BUFFER = 25
BRACKET_MAX_GAP_S = 20


def importer():
    spec = spec_from_file_location("civil_position_reference", INTERFACE)
    obj = module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def utm32(lon, lat):
    # EPSG:25832 GRS80 Transverse Mercator, scalar Snyder series sufficient inside this box.
    if not isinstance(lon, (float, int)):
        return tuple(zip(*(utm32(x,y) for x,y in zip(lon,lat))))
    a = 6378137.0
    e2 = 0.006694380022900787
    prime = e2/(1-e2)
    p = radians(lat)
    n = a/sqrt(1-e2*sin(p)**2)
    t = tan(p)**2
    c = prime*cos(p)**2
    u = radians(lon-9)*cos(p)
    meridian = a*((1-e2/4-3*e2**2/64-5*e2**3/256)*p
                  -(3*e2/8+3*e2**2/32+45*e2**3/1024)*sin(2*p)
                  +(15*e2**2/256+45*e2**3/1024)*sin(4*p)
                  -35*e2**3/3072*sin(6*p))
    scale = 0.9996
    east = 500000 + scale*n*(u+(1-t+c)*u**3/6+(5-18*t+t*t+72*c-58*prime)*u**5/120)
    north = scale*(meridian+n*tan(p)*(u*u/2+(5-t+9*c+4*c*c)*u**4/24
                                    +(61-58*t+t*t+600*c-330*prime)*u**6/720))
    return east, north


def _ring(r, swapped):
    coords = r.findtext(".//" + GML + "posList")
    if coords is None:
        nodes = r.findall(".//" + GML + "pos")
        coords = " ".join(n.text for n in nodes)
    vals = list(map(float, coords.split()))
    assert len(vals) >= 8 and len(vals) % 2 == 0
    xy = list(zip(vals[::2], vals[1::2]))
    return [(y,x) for x,y in xy] if swapped else xy


def polygon_elements(tree, swapped=False):
    elements = [n for n in tree.iter() if n.tag in (GML+"PolygonPatch", GML+"Polygon")]
    result=[]
    for node in elements:
        ext = node.find("./" + GML + "exterior")
        if ext is None:
            continue
        holes = [_ring(r, swapped) for r in node.findall("./" + GML + "interior")]
        shape = Polygon(_ring(ext, swapped), holes)
        if shape.is_empty:
            continue
        result.append(shape if shape.is_valid else shape.buffer(0))
    return result


def sea(location, api):
    url = N50+location+"_25832_N50Kartdata_GML.zip"
    meta,data = api.fetch(url, limit=2_600_000)
    assert meta["http"] == 200
    with ZipFile(BytesIO(data)) as archive:
        member, = [i for i in archive.infolist()
                   if "Arealdekke" in i.filename and i.filename.endswith(".gml")]
        assert member.file_size <= 7_000_000
        gml = archive.read(member)
    seas = ET.fromstring(gml).findall(".//{*}Havflate")
    parts = [p for n in seas for p in polygon_elements(n)]
    return meta | {"member":member.filename,"member_bytes":len(gml),
                   "member_sha256":sha256(gml).hexdigest(),
                   "marine_features":len(seas), "polygon_patches":len(parts)}, unary_union(parts)


def fairways(api):
    p = {"SERVICE":"WFS","REQUEST":"GetFeature","VERSION":"2.0.0",
         "typeNames":"app:HovedledOgBiledAreal",
         "bbox":"59.405,10.480,59.440,10.667,urn:ogc:def:crs:EPSG::4258","count":40}
    meta,data = api.fetch(FARLED,params=p,limit=900_000)
    assert meta["http"] == 200
    doc = ET.fromstring(data)
    members = doc.findall("./{*}member")
    parts = polygon_elements(doc,swapped=True)
    assert members and parts and len(members) < 40
    return meta | {"reported_number_returned":doc.attrib.get("numberReturned"),
                   "decoded_features":len(members),"decoded_polygons":len(parts)},            transform(utm32,unary_union(parts))


def high_resolution_shore(api, station):
    name, row = station
    x, y = utm32(row["longitude"], row["latitude"])
    bounds = tuple(round(a, 2) for a in (x-500, y-500, x+500, y+500))
    params = {"SERVICE": "WMS", "REQUEST": "GetMap", "VERSION": "1.3.0",
              "LAYERS": "vann_omrade", "STYLES": "", "CRS": "EPSG:25832",
              "BBOX": ",".join(map(str, bounds)), "WIDTH": 1000, "HEIGHT": 1000,
              "FORMAT": "image/png", "TRANSPARENT": "TRUE"}
    meta, data = api.fetch(FKB, params=params, limit=120_000)
    assert meta["http"] == 200
    im = np.asarray(Image.open(BytesIO(data)).convert("RGBA"))
    assert im.shape == (1000, 1000, 4)
    water = np.all(im == [224, 255, 255, 255], axis=2)
    assert water.any() and not water.all()
    return name, (meta | {"raster_width": 1000, "raster_height": 1000,
                         "full_water_fill_pixels": int(water.sum()),
                         "map_plane_m2_per_pixel": 1}, water, bounds)


def coastal_crosscheck(timing, tracks, candidates, known, wet, high_res):
    info = {}
    for shoreline, (_, water, (xmin, ymin, xmax, ymax)) in high_res.items():
        def painted(p):
            x, y = p.x, p.y
            return xmin <= x < xmax and ymin < y <= ymax and bool(water[int(ymax-y), int(x-xmin)])

        direct_count, local_short_brackets = 0, 0
        for key, direct, bracket, _ in candidates:
            if key in known:
                continue
            direct_count += int(any(painted(p) for p in direct if wet.covers(p)))
            if bracket and all(wet.covers(p) for p in bracket):
                before = max(r for r in tracks[key] if r[0] < timing.START)
                after = min(r for r in tracks[key] if r[0] > timing.END)
                points = [bracket[0], *[Point(utm32(*r[1])) for r in (before,after)]]
                local_short_brackets += int(all(painted(p) for p in points))
        info[shoreline] = {"other_direct_keys_in_water_fill": direct_count,
                           "other_bracket_keys_with_three_points_in_water_fill": local_short_brackets}
    return info


def water_areas(burst_masks, wet, fair, box_scope):
    shared = burst_masks[0].intersection(burst_masks[1]).intersection(box_scope)
    scope = shared.intersection(wet)
    safe = wet.buffer(-SHORE_BUFFER).intersection(shared)
    return {"bbox":box_scope, "dual_pol":shared, "N50_water":scope,
            "N50_25m_interior":safe, "N50_fairway":scope.intersection(fair),
            "N50_not_fairway":scope.difference(fair)}


def ferry_keys(api, timing, tracks, trip_refs, quays):
    keys = set()
    for trip in trip_refs:
        dep,arr = (quays[d] for d in trip["direction"])
        start = timing.START-timedelta(seconds=trip["lower_margin_s"])
        end = timing.END+timedelta(seconds=trip["upper_margin_s"])
        match, = api.pick_candidates(tracks,start,end,dep,arr,90,350)
        keys.add(match[0])
    assert len(keys) == 3
    return keys


def recent_candidates(api, timing, tracks):
    midpoint=timing.START+(timing.END-timing.START)/2
    for key,track in tracks.items():
        inside=[(a,b) for a,b in track if timing.START<=a<=timing.END]
        if inside:
            yield key, [Point(utm32(*p)) for _,p in inside], None, None
            continue
        before=max((r for r in track if r[0]<timing.START),default=None)
        after=min((r for r in track if r[0]>timing.END),default=None)
        if before is None or after is None:
            continue
        gap=(after[0]-before[0]).total_seconds()
        if not 0 < gap <= BRACKET_MAX_GAP_S:
            continue
        endpts = [utm32(*p) for _,p in (before,after)]
        segment = (Point(endpts[0]) if endpts[0]==endpts[1] else LineString(endpts))
        ratio=(midpoint-before[0]).total_seconds()/gap
        p = api.interpolate(before[1],after[1],ratio)
        yield key, [], (Point(utm32(*p)),segment), gap


def counts(candidates, known, scope):
    overlap={"verified_ferry_service": {"direct":0,"short_full_window_bracket":0},
             "other_public_AIS_key": {"direct":0,"short_full_window_bracket":0}}
    gaps = []
    for key, direct, bracket, gap in candidates:
        k = "verified_ferry_service" if key in known else "other_public_AIS_key"
        if any(scope.covers(p) for p in direct):
            overlap[k]["direct"]+=1
        if bracket and all(scope.covers(p) for p in bracket):
            overlap[k]["short_full_window_bracket"]+=1
            if key not in known:
                gaps.append(gap)
    return overlap | {"other_short_bracket_gap_s_min_max":[min(gaps),max(gaps)] if gaps else None}


def run():
    timing=importer()
    api=timing._readers()
    frozen_et=timing._load_json(timing.ET_DIR/"receipt.json",timing.ET_SHA)
    frozen_ais=timing._load_json(timing.AIS_DIR/"receipt.json",timing.AIS_SHA)["scans"][timing.TAKE]
    burst=next(b for b in frozen_et["official_radar_and_aggregate_matches"][timing.TAKE]["records"]
               if {r["id"] for r in b["concepts"]}==timing.CMR_IDS)
    quays={k:[(q["longitude"],q["latitude"]) for q in v["quays"]]
           for k,v in frozen_et["quays"].items()}
    with ThreadPoolExecutor(max_workers=7) as e:
        shore=[e.submit(sea,x,api) for x in ("3103_Moss","3901_Horten")]
        far=e.submit(fairways,api)
        aq=e.submit(api.kyst,(timing.TAKE,api.QUERIES[timing.TAKE]))
        cmr=[e.submit(api.polygons,c["id"]) for c in burst["concepts"]]
        fkb=[e.submit(high_resolution_shore,api,station) for station in frozen_et["quays"].items()]
        data=[x.result() for x in shore]
        fair_meta,fair=far.result()
        _,(ais_meta,tracks)=aq.result()
        official=[c.result() for c in cmr]
        patches=dict(x.result() for x in fkb)
    coast=[polys for _,polys in official]
    assert api.inspect_burst(burst,coast,tracks,quays)==frozen_ais["result"]
    known = ferry_keys(api,timing,tracks,burst["brackets"]["actual_two_endpoint_crossing"],quays)
    wet=unary_union([geom for _,geom in data])
    scope_box=transform(utm32,box(*map(float,api.BOX.split(","))))
    masks=[transform(utm32,unary_union(g)) for g in coast]
    scopes=water_areas(masks,wet,fair,scope_box)
    cands=list(recent_candidates(api,timing,tracks))
    patch_checks=coastal_crosscheck(timing,tracks,cands,known,scopes["N50_water"],patches)
    results={name:{"area_km2":round(geom.area/1_000_000,6), "track_counts":counts(cands,known,geom)}
             for name,geom in scopes.items()}
    assert results["N50_water"]["area_km2"] > 0
    assert abs(results["N50_fairway"]["area_km2"]+results["N50_not_fairway"]["area_km2"]-
               results["N50_water"]["area_km2"]) < .000003
    return {"raw_parent_directory_ids":sorted(timing.VALID_PARENTS),
            "official_burst_utc":[timing.START.isoformat(),timing.END.isoformat()],
            "sources":{"kartverket_n50_shore":[m for m,_ in data],
                       "kartverket_fkb_water_fill_controls":{k:v[0] for k,v in patches.items()},
                       "kystverket_fairway":fair_meta,
                       "official_ais":ais_meta,"official_cmr":[i[0] for i in official]},
            "inputs":{"study_public_bbox":api.BOX,
                      "crs_area_meters":"EPSG:25832 (GRS80 scalar series)",
                      "shore_exclusion_m":SHORE_BUFFER,"full_burst_bracket_max_gap_s":BRACKET_MAX_GAP_S},
            "scopes":results,"fkb_quay_patch_membership_aggregate":patch_checks,
            "other_keys_in_entire_query":len(tracks)-len(known),
            "new_independently_scoreable_water_km2":0,"no_broadcast_reference_area_km2":0}


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    args.output.write_text(json.dumps(run(),indent=2)+"\n",encoding="utf-8")
