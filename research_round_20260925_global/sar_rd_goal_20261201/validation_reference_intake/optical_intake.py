"""Catalogue and optical QA-mask admission on two fixed public validation sea regions."""
from collections import defaultdict
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
import shapely
from shapely.geometry import Point, shape
from shapely.ops import transform, unary_union
import tifffile
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from fixed_reference import PublicSession, regions
from pyproj import Transformer

ENDPOINTS = {
    "S2": ("https://earth-search.aws.element84.com/v1/search", "sentinel-2-l2a"),
    "Landsat": ("https://landsatlook.usgs.gov/stac-server/search", "landsat-c2l2-sr"),
}
TO_M = Transformer.from_crs(4326, 6933, always_xy=True).transform
TO_LL = Transformer.from_crs(6933, 4326, always_xy=True).transform
GRID = 100
CATEGORIES = ("no_valid_data", "other_or_uncertain", "cloud_or_shadow", "clear_nonwater", "clear_water")


def utc(t):
    return datetime.fromisoformat(t.replace("Z", "+00:00"))


def search(session, source, geom, center):
    endpoint, collection = ENDPOINTS[source]
    lo = (center.date() - timedelta(days=4)).isoformat() + "T00:00:00Z"
    hi = (center.date() + timedelta(days=4)).isoformat() + "T23:59:59Z"
    q = dict(collections=collection, bbox=",".join(str(x) for x in geom.bounds),
             datetime=lo + "/" + hi, limit=100)
    features = []
    url = endpoint
    seen = set()
    while url:
        r = session.get(url, params=q, timeout=45)
        r.raise_for_status()
        if r.url in seen:
            raise ValueError("Catalogue pagination cycle")
        seen.add(r.url)
        page = r.json()
        features.extend(page["features"])
        url = next((v["href"] for v in page["links"] if v["rel"] == "next"), None) if page["features"] else None
        q = None
    tiles = {}
    for f in features:
        if transform(TO_M, geom.intersection(shape(f["geometry"]))).area < 10000:
            continue
        p = f["properties"]
        key = ((p["platform"], p["datetime"][:13], p["grid:code"]) if source == "S2" else f["id"])
        if key not in tiles or (p.get("s2:processing_baseline", ""), f["id"]) > (
                tiles[key]["properties"].get("s2:processing_baseline", ""), tiles[key]["id"]):
            tiles[key] = f
    return tiles.values()


def lattice(geom):
    metric = transform(TO_M, geom)
    shapely.prepare(metric)
    x0, y0, x1, y1 = metric.bounds
    xs = np.arange(np.floor(x0 / GRID), np.ceil(x1 / GRID)) * GRID + GRID / 2
    ys = np.arange(np.floor(y0 / GRID), np.ceil(y1 / GRID)) * GRID + GRID / 2
    x, y = np.meshgrid(xs, ys)
    keep = shapely.contains_xy(metric, x, y)
    return TO_LL(x[keep], y[keep])


def africa(url):
    return url.replace("https://landsatlook.usgs.gov/data/", "https://deafrica-landsat.s3.af-south-1.amazonaws.com/")


def header(session, url):
    with session.get(url, headers={"Range": "bytes=0-15", "Accept-Encoding": "identity"},
                     stream=True, timeout=(12, 35)) as r:
        head = r.raw.read(16) if r.status_code in (200, 206) else b""
        return {"http": r.status_code, "geotiff_header": head[:4] in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")}


def quality(session, f, source, lon, lat):
    assets = f["assets"]
    if source == "S2":
        qa, red = assets["scl"]["href"], assets["red"]["href"]
    else:
        qa, red = africa(assets["qa_pixel"]["href"]), africa(assets["red"]["href"])
    check = header(session, red)
    r = session.get(qa, timeout=70)
    record = dict(id=f["id"], utc=f["properties"]["datetime"], scene_cloud_pct=f["properties"]["eo:cloud_cover"],
                  qa_url=qa, qa_http=r.status_code, red_band_header=check)
    if r.status_code in (403, 404):
        return np.zeros(len(lon), dtype="uint8"), record
    r.raise_for_status()
    with tifffile.TiffFile(io.BytesIO(r.content)) as tif:
        page = tif.pages[0]
        g = page.geotiff_tags
        epsg = int(g["ProjectedCSTypeGeoKey"])
        dx, dy = g["ModelPixelScale"][:2]
        i0, j0, _, x0, y0, _ = g["ModelTiepoint"]
        x, y = Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat)
        # PixelIsPoint marks the first pixel centre, PixelIsArea its corner.
        shift = 0.5 if int(g["GTRasterTypeGeoKey"]) == 2 else 0.0
        ix = np.floor((x - x0) / dx + i0 + shift).astype(int)
        iy = np.floor((y0 - y) / dy + j0 + shift).astype(int)
        inside = (ix >= 0) & (iy >= 0) & (ix < page.shape[1]) & (iy < page.shape[0])
        try:
            bands = page.asarray()
        except ValueError:
            with Image.open(io.BytesIO(r.content)) as im:
                bands = np.asarray(im)
        values = bands[iy[inside], ix[inside]]
    if source == "S2":
        lookup = np.array([0, 0, 1, 2, 3, 3, 4, 1, 2, 2, 2, 1], dtype="uint8")
        classes = lookup[values]
    else:
        # QA_PIXEL (USGS C2) bit 0 fill; 1 dilated cloud; 2 cirrus (L8);
        # 3 cloud; 4 shadow; 5 snow; 6 clear; 7 water. L7 bit 2 is unused.
        classes = np.ones(len(values), dtype="uint8")
        clear = ((values & (1 << 6)) != 0) & ((values & (1 << 5)) == 0)
        classes[clear] = 3
        classes[clear & ((values & (1 << 7)) != 0)] = 4
        classes[(values & 30) != 0] = 2
        classes[(values & 1) != 0] = 0
    observed = np.zeros(len(lon), dtype="uint8")
    if check["geotiff_header"]:
        observed[inside] = classes
    record.update(qa_bytes=len(r.content), qa_pixel_m=float(dx))
    return observed, record


def audit_source(session, source, geom, center, lon, lat):
    days = defaultdict(list)
    for f in search(session, source, geom, center):
        days[f["properties"]["datetime"][:10]].append(f)
    inventory = {}
    for day, fs in sorted(days.items()):
        times = [utc(f["properties"]["datetime"]) for f in fs]
        h = [(t - center).total_seconds() / 3600 for t in times]
        covered = geom.intersection(unary_union([shape(f["geometry"]) for f in fs]))
        inventory[day] = dict(tiles=len(fs), hours_relative_to_radar=[round(min(h), 4), round(max(h), 4)],
                              area_intersect_km2=round(transform(TO_M, covered).area / 1e6, 3))
    by_gap = sorted(inventory, key=lambda day: min(abs(v) for v in inventory[day]["hours_relative_to_radar"]))
    close = [by_gap[0]] if by_gap else []
    if source == "S2" and center.date().isoformat() not in days:
        for sign in (-1, 1):
            alternate = next((d for d in by_gap if sign * inventory[d]["hours_relative_to_radar"][0] > 0), None)
            if alternate and alternate not in close:
                close.append(alternate)
    for day in close:
        mosaic = np.zeros(len(lon), dtype="uint8")
        metadata = []
        for f in sorted(days[day], key=lambda item: item["id"]):
            values, meta = quality(session, f, source, lon, lat)
            np.maximum(mosaic, values, out=mosaic)
            metadata.append(meta)
        counts = np.bincount(mosaic, minlength=len(CATEGORIES))
        inventory[day]["quality_km2"] = {k:round(int(v)*GRID**2/1e6, 3) for k, v in zip(CATEGORIES, counts)}
        inventory[day]["assets"] = metadata
    return inventory


def marine_reports(session, geom, center):
    w, s, e, n = geom.bounds
    day = center.date().isoformat()
    q = dict(dataset="global-marine", startDate=day, endDate=day, boundingBox=f"{n},{w},{s},{e}",
             format="json", includeStationLocation="true")
    r = session.get("https://www.ncei.noaa.gov/access/services/data/v1", params=q, timeout=35)
    r.raise_for_status()
    rows = r.json()
    reports = [i for i in rows if geom.covers(Point(float(i["LONGITUDE"]), float(i["LATITUDE"])))]
    times = [abs((utc(v["DATE"]).replace(tzinfo=timezone.utc)-center).total_seconds()) for v in reports]
    return dict(url=r.url, http=r.status_code, bbox_reports=len(rows), exact_domain_reports=len(reports),
                within_five_minutes=sum(d <= 300 for d in times),
                nearest_abs_hours=round(min(times)/3600, 3) if times else None)


def main():
    out = {}
    for scene, geom in regions().items():
        t0, t1 = [datetime.strptime(s, "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc) for s in scene.split("_")[5:7]]
        center = t0 + (t1-t0)/2
        lon, lat = lattice(geom)
        reference_area = transform(TO_M, geom).area / 1e6
        with PublicSession() as session:
            session.mount("https://", HTTPAdapter(max_retries=Retry(total=3, backoff_factor=0.5,
                          status_forcelist=(429, 500, 502, 503, 504))))
            out[scene] = dict(radar_midpoint_utc=center.isoformat(), area_km2=round(reference_area, 3),
                sample_area_km2=round(len(lon)*GRID**2/1e6, 3), grid_m=GRID,
                sources={s:audit_source(session, s, geom, center, lon, lat) for s in ENDPOINTS},
                marine_reports=marine_reports(session, geom, center))
        print(f"Verified {scene} assets and sea domain", flush=True)
    Path(__file__).with_name("optical_intake.json").write_text(json.dumps(out, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
