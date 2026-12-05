"""Read the exact same-day Danish Sentinel-2 scene-classification raster in memory."""
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
from PIL import Image
from pyproj import Transformer
import requests
from shapely import contains_xy
from shapely.ops import transform
import tifffile

from query import EARTH, SCENES, denmark_registered_water, request, stamp

HERE = Path(__file__).resolve().parent
PILOT = "Denmark_0674B9"
SAFE = "S2A_MSIL2A_20240403T103021_N0510_R108_T33UUB_20240403T161451"
CAP = 1_250_000
CLASSES = {0:"no_data",1:"saturated_or_defective",2:"dark_or_topographic_shadow",3:"cloud_shadow",
           4:"vegetation",5:"not_vegetated",6:"water",7:"unclassified",8:"medium_cloud",
           9:"high_cloud",10:"thin_cirrus",11:"snow_ice"}


def read_raster(url):
    parts = urlparse(url)
    if (parts.netloc != "sentinel-cogs.s3.us-west-2.amazonaws.com" or parts.scheme != "https"
            or parts.query or not parts.path.endswith("/SCL.tif")):
        raise ValueError("Expected a plain unsigned public Sentinel COG scene classification URL")
    with requests.get(url, stream=True, allow_redirects=False, headers={"Accept-Encoding": "identity"},
                      timeout=(8, 20), auth=lambda req: req) as response:
        if response.status_code != 200 or not 0 < int(response.headers["Content-Length"]) <= CAP:
            raise ValueError("Public SCL product exceeds the bounded complete-raster read")
        body = response.raw.read(CAP + 1, decode_content=True)
        if len(body) != int(response.headers["Content-Length"]):
            raise ValueError("Complete bounded SCL response did not match advertised byte length")
        receipt = dict(url=url,http=response.status_code,bytes=len(body),sha256=sha256(body).hexdigest(),
                       etag=response.headers.get("ETag"))
    with tifffile.TiffFile(BytesIO(body)) as tif:
        page = tif.pages[0]
        keys = np.asarray(page.tags["GeoKeyDirectoryTag"].value).reshape(-1,4)[1:]
        (epsg,) = [int(x[3]) for x in keys if x[0] == 3072 and x[1] == 0 and x[2] == 1]
        sx, sy, _ = page.tags["ModelPixelScaleTag"].value
        a,b,_,west,north,_ = page.tags["ModelTiepointTag"].value
        if (a,b,sx,sy,epsg) != (0,0,20,20,32633):
            raise ValueError("The registered SCL must use the native 20 m UTM grid")
    with Image.open(BytesIO(body)) as image:
        pixels = np.array(image)
    return pixels, west, north, receipt


def count_classes(water, pixels, west, north):
    rows_n, cols_n = pixels.shape
    total = Counter()
    search = [water] if water.geom_type == "Polygon" else list(water.geoms)
    for geom in search:
        left,bottom,right,top=geom.bounds
        c = np.arange(max(0,int((left-west)//20)-1), min(cols_n,int((right-west)//20)+2))
        r = np.arange(max(0,int((north-top)//20)-1), min(rows_n,int((north-bottom)//20)+2))
        wanted = contains_xy(geom, west + (c[None,:]+.5)*20, north - (r[:,None]+.5)*20)
        total.update(int(code) for code in pixels[np.ix_(r,c)][wanted])
    if any(code not in CLASSES for code in total):
        raise ValueError("Scene-classification data contain unexpected code")
    return total


def main():
    before = (HERE/"receipt.json").read_bytes()
    previous = json.loads(before)
    scene = previous["scenes"][PILOT]
    cdse, = [row for row in scene["routes"]["CDSE_Sentinel_2"]["metadata_candidates"] if row["record"]==SAFE]
    payload = {"collections": ["sentinel-2-l2a"], "bbox": scene["search_bounds_wgs84"], "limit": 12,
               "datetime": "2024-04-03T00:00:00Z/2024-04-03T23:59:59Z"}
    doc, stac = request(EARTH,"POST",payload=payload)
    selected, = [q for q in doc["features"] if q["properties"].get("s2:product_uri")==SAFE+".SAFE"]
    tile_time = selected["properties"]["datetime"]
    delay = min(stamp(tile_time)-stamp(t) for t in SCENES[PILOT]["nominal_receiver_reference_times_utc"])
    raster, west, north, source = read_raster(selected["assets"]["scl"]["href"])
    to_raster = Transformer.from_crs(4326,32633,always_xy=True)
    geom = transform(to_raster.transform,denmark_registered_water())
    codes = count_classes(geom,raster,west,north)
    total = sum(codes.values())
    if total < 26_000 or total > 26_500:
        raise ValueError("The complete 10.5 km2 registered Danish water grid is not covered")
    classes = {CLASSES[k]:int(codes[k]) for k in sorted(codes)}
    covered_codes = sum(codes[i] for i in (3,8,9,10))
    out = dict(catalogue_baseline_sha256=sha256(before).hexdigest(), earth_search_receipt=stac,
               public_scene_classification_raster_receipt=source, cdse_product_id=SAFE,
               earth_search_tile_item=selected["id"], cdse_product_sensing_time=cdse["optical_start_utc"],
               earth_search_tile_time=tile_time, minimum_tile_gap_to_prior_Radar_times_s=delay,
               physical_grid_km2=scene["exact_wet_grid_km2"], measured_20m_pixel_centres=total,
               class_counts=classes, classified_water_count=codes[6],
               cloud_or_cloud_shadow_count=covered_codes, cloud_or_cloud_shadow_fraction=covered_codes/total,
               vessel_image_pixels_read=False, same_time_label_population=None,
               original_raster_saved=False, formal_confirmation_scored=False)
    with (HERE/"danish_scl.json").open("x",encoding="utf8") as f:
        json.dump(out,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")
    print(json.dumps(out),flush=True)


if __name__ == "__main__":
    main()
