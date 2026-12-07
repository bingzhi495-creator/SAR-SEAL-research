"""Repeat bounded DOP20 requests and compute independently drawn map/image regions."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from xml.etree import ElementTree as ET

from PIL import Image
import requests
from shapely.geometry import Polygon

SERVICE="https://dienste.gdi-sh.de/WMS_SH_DOP20col_OpenGBD"
BBOX=(10.134,54.311,10.163,54.334)
SIZE=(1450,1150)
MAP_ROI=((366,751),(417,726),(480,708),(512,725),(474,745),(411,767))
PHOTO_ROI=((170,431),(260,427),(382,418),(485,417),(511,419),(479,424),(391,429),(279,430),(177,439))
PORT_MAP="https://www.portofkiel.com/files/pok/Downloads/Hafenskizzen/Norwegenkai.pdf"
LOCAL=Path(__file__).resolve().parent.parent/"kiel_july14_unstitched_daylight_time"/"clock_review.json"


def get(url,maximum,parameters=None):
    with requests.Session() as session:
        session.auth=lambda request:request
        with session.get(url,params=parameters,timeout=(6,12),stream=True) as r:
            b=r.raw.read(maximum+1,decode_content=True)
            assert r.status_code==200 and len(b)<=maximum
            return b,{"url":r.url,"status":r.status_code,"bytes":len(b),"sha256":sha256(b).hexdigest()}


def lng_lat(x,y):
    w,s,e,n=BBOX
    return w+(x+.5)*(e-w)/SIZE[0],n-(y+.5)*(n-s)/SIZE[1]


def run():
    base={"SERVICE":"WMS","VERSION":"1.1.1"}
    cap,c=get(SERVICE,25_000,base|{"REQUEST":"GetCapabilities"})
    layers=[x.findtext("{*}Name") for x in ET.fromstring(cap).findall(".//{*}Layer")]
    assert "sh_dop20_rgb" in layers
    image,rec=get(SERVICE,800_000,base|{"REQUEST":"GetMap","LAYERS":"sh_dop20_rgb",
        "STYLES":"","SRS":"EPSG:4326","BBOX":",".join(map(str,BBOX)),
        "WIDTH":SIZE[0],"HEIGHT":SIZE[1],"FORMAT":"image/jpeg"})
    with Image.open(BytesIO(image)) as raster:
        assert raster.size==SIZE and raster.format=="JPEG"
    port,p=get(PORT_MAP,950_000)
    assert port.startswith(b"%PDF")
    map_roi,photo_roi=map(Polygon,(MAP_ROI,PHOTO_ROI))
    assert map_roi.is_valid and photo_roi.is_valid
    approx_area=map_roi.area*(.00002*111200)**2*math.cos(math.radians(54.32))
    prior=json.loads(LOCAL.read_text(encoding="utf8"))
    assert any(v["sample"]==10713 and v["readings"]["st-nikolai"]["point_in_CDSE_clock"]
        for v in prior["manual_exposure_clock_review"])
    return {"DOP20_capabilities":c,"DOP20_orthophoto":rec|{"bbox_lon_lat":BBOX,"size":SIZE},
        "Norwegenkai_official_map":p,
        "visual_interest_geometry_DOP20_only":{
            "vertices_xy":MAP_ROI,"vertices_lon_lat":[lng_lat(*q) for q in MAP_ROI],
            "centroid_lon_lat":lng_lat(map_roi.centroid.x,map_roi.centroid.y),
            "approx_km2":approx_area/1e6},
        "separately_outlined_10713_visual_candidate_only":{
            "source":"NikolaiKam","frame_size":(1920,1080),"manual_display_size":(1000,563),
            "sample":10713,"vertices_display_xy":PHOTO_ROI,"area_display_px2":photo_roi.area,
            "approx_area_sensor_px2":photo_roi.area*(1920/1000)*(1080/563)},
        "map_image_reprojection_control_points_verified":0,
        "map_roi_confirmed_camera_visible_km2":0,
        "red_shape_search_grade":"boat-shaped quayside candidate, civilian status not resolved",
        "independent_score_area_km2":0}


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("receipt",type=Path)
    a=cli.parse_args()
    a.receipt.write_text(json.dumps(run(),indent=2)+chr(10),encoding="utf8")
