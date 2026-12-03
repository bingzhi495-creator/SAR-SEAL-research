"""Resolve six documented civil fixed aids, returning coordinates in memory only."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import time

import requests
from shapely.geometry import Point, shape
from shapely.ops import transform

HERE = Path(__file__).resolve().parent
INTAKE = HERE.parent / "capella_civil_ais_intake" / "native_clock.json"
NOAA = "https://gis.charttools.noaa.gov/arcgis/rest/services/encdirect/enc_harbour/MapServer"
HISTORICAL = ("https://www.navcen.uscg.gov/sites/default/files/pdf/lightLists/LightList_V3_2024.pdf#page=82",
              "https://www.navcen.uscg.gov/sites/default/files/pdf/lightLists/LightList_V3_2025.pdf#page=22")
MAX_BYTES = 64 << 10
GROUP_COUNTS = {"civil_lateral_dike_tower": 1, "civil_private_dike_aids": 3, "civil_range_towers": 2}


def query(url, params=None):
    error = None
    for proxy in (False, True):
        with requests.Session() as session:
            session.trust_env = proxy
            session.auth = lambda request: request
            try:
                with session.get(url, params=params, stream=True, timeout=(6, 10)) as response:
                    response.raise_for_status()
                    data = response.raw.read(MAX_BYTES+1, decode_content=True)
                break
            except requests.RequestException as problem:
                error = problem
    else:
        raise error
    if len(data)>MAX_BYTES:
        raise ValueError("Public metadata exceeded the response byte cap")
    result=json.loads(data)
    if "error" in result or result.get("exceededTransferLimit"):
        raise ValueError("The official feature query failed or was incomplete")
    return result, len(data)


def civil_role(layer, att):
    name=str(att.get("OBJNAM","")).casefold()
    structural=str(att.get("INFORM","")).casefold()
    source=str(att.get("SORIND","")).casefold()
    day=str(att.get("SORDAT",""))
    if not re.fullmatch(r"\d{4}(?:\d{2})?(?:\d{2})?",day):
        return None
    conservative_latest=day + {4:"1231",6:"31",8:""}[len(day)]
    if conservative_latest>="20240906" or any(word in name+" "+structural for word in
                                                       ("navy","naval","coast guard","military","ammunition")):
        return None
    if layer==1:
        if day=="20020101" and "lnm 1/02" in source and "river dike light" in name:
            return "civil_lateral_dike_tower"
    elif "mounted on dike" in structural and "river" in name and "dike light" in name:
        return "civil_private_dike_aids"
    elif day=="20110614" and "lnm 24/11" in source and "range" in name and "light" in name:
        return "civil_range_towers"
    return None


def read_eligible():
    """Return [(longitude, latitude), ...], plus an aggregate provenance receipt."""
    from pyproj import Geod, Transformer
    records=json.loads(INTAKE.read_bytes())
    scene, = [v for v in records if "20240906142501" in v["product_id"]]
    with ThreadPoolExecutor(max_workers=4) as pool:
        entries=list(pool.map(query,(scene["cphd_stac"],scene["gec_stac"])))
    foot=shape(entries[0][0]["geometry"]).intersection(shape(entries[1][0]["geometry"]))
    g=Geod(ellps="WGS84")
    area=abs(g.geometry_area_perimeter(foot)[0])/1e6
    if abs(area-42.619464)>1e-5:
        raise ValueError("Afternoon common-footprint area mismatched")
    geometry=','.join(str(v) for v in foot.bounds)
    shared=dict(f="json",where="1=1",geometry=geometry,geometryType="esriGeometryEnvelope",inSR="4326",
                outSR="4326",spatialRel="esriSpatialRelIntersects",returnGeometry="true",outFields="*")
    roles={k:[] for k in GROUP_COUNTS}
    bytes_total=sum(q[1] for q in entries)
    by_layer={}
    for layer in (1,3):
        j,n=query(f"{NOAA}/{layer}/query",shared)
        bytes_total+=n
        by_layer[str(layer)]={"num_in_bounding_box":len(j["features"]),"bytes":n}
        for feature in j["features"]:
            attributes=feature["attributes"]
            role=civil_role(layer,attributes)
            if role is None:
                continue
            pos=feature["geometry"]
            point=Point(pos["x"],pos["y"])
            if foot.covers(point):
                roles[role].append((point.x,point.y))
    actual={k:len(v) for k,v in roles.items()}
    if actual != GROUP_COUNTS:
        raise ValueError("Civil chart class counts differ from the historic admission")
    points=[p for group in roles.values() for p in sorted(group)]
    if len(set(points))!=len(points):
        raise ValueError("Coincident aids must be deduplicated before use")
    work=Transformer.from_crs(4326,32617,always_xy=True).transform
    boundary=transform(work,foot.boundary)
    margins=[boundary.distance(transform(work,Point(*q))) for q in points]
    closest=min(g.inv(*p,*q)[2] for i,p in enumerate(points) for q in points[i+1:])
    evidence=dict(fixed_civil_count=len(points),per_structure_group=actual, common_nominal_footprint_km2=area,
                  scene_source_sha256=sha256(INTAKE.read_bytes()).hexdigest(),
                  cphd_stac=scene["cphd_stac"],gec_stac=scene["gec_stac"],
                  nautical_chart_source=NOAA,light_list_publication_bracket=HISTORICAL,
                  closest_interior_boundary_margin_m=float(min(margins)),pair_minimum_separation_m=float(closest),
                  queried_harbour_layers=by_layer,bounded_public_metadata_bytes=bytes_total,
                  locations_saved_or_printed=False,waveform_bytes=0)
    return points,evidence


if __name__=="__main__":
    # In a detector workflow call read_eligible() directly and keep its first result in memory.
    import sys
    sys.path.insert(0,"E:/SAR/seal/research_notes/sar_rd_goal_20261201/tools_local")
    _, provenance=read_eligible()
    print(json.dumps(provenance,indent=2,allow_nan=False))

