"""Retrospective inventory overlap with known validation labels, without predictions."""
import hashlib
import io
import json
import sqlite3
import sys
import tempfile
import zipfile
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from scipy.spatial import cKDTree
from shapely.geometry import Point, shape

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "tools_local"))
sys.path.insert(0, str(BASE))
from acquire_positive import PublicSession
from score_ground import reference_by_product, xyz

PLATFORMS = "https://zenodo.org/api/records/18350974/files/OOGPs_v1.0.0.zip/content"
FLARE = "https://eogdata.mines.edu/global_flare_data/VIIRS_Global_flaring_d.7_slope_0.029353_"
GOGI = "https://prod.arcgis.netl.doe.gov/server/rest/services/Hosted/Platforms_and_Well_Pads/FeatureServer/0/query"
SCENES = {
    "S1A_IW_SLC__1SDV_20200503T051344_20200503T051413_032396_03C03F_CD9E",
    "S1A_IW_SLC__1SDV_20201121T175319_20201121T175346_035350_04214D_710B",
}


def regions():
    data = json.loads((BASE / "engineering_local" / "val_searchable_water.geojson").read_text())
    areas = {f["properties"]["product"]: shape(f["geometry"]) for f in data["features"]}
    if set(areas) != SCENES:
        raise ValueError("Expected exactly the two public development acquisitions")
    return areas


def platform_records(session):
    r = session.get(PLATFORMS, timeout=45)
    r.raise_for_status()
    if hashlib.md5(r.content).hexdigest() != "97bb95ccfa2e4fda7c3089655a81ac8d":
        raise ValueError("Unexpected OOGP archive")
    with zipfile.ZipFile(io.BytesIO(r.content)) as z, tempfile.TemporaryDirectory() as d:
        p = Path(d) / "temporary_inventory.gpkg"
        p.write_bytes(z.read("OOGPs_all_v1.0.0.gpkg"))
        with closing(sqlite3.connect(p)) as db:
            rows = db.execute("SELECT Longitude,Latitude,Year_label FROM platforms").fetchall()
    return {year: [(lon, lat) for lon, lat, years in rows if str(year) in (years or "").split(", ")]
            for year in (2018, 2019, 2020)}


def flare_records(session, y):
    url = FLARE + ("2018_web.xlsx" if y == 2018 else "2019_web_v20201114.xlsx")
    r = session.get(url, timeout=45)
    r.raise_for_status()
    wb = load_workbook(io.BytesIO(r.content), read_only=True, data_only=True)
    sheets = ["all flares"] if y == 2019 else [s for s in wb.sheetnames if s.startswith("flares ")]
    coordinates = set()
    for sheet in sheets:
        rows = iter(wb[sheet].values)
        columns = next(rows)
        for row in rows:
            lon, lat = row[columns.index("Longitude")], row[columns.index("Latitude")]
            if isinstance(lon, (float, int)) and isinstance(lat, (float, int)):
                coordinates.add((lon, lat))
    meta = dict(url=url, http=r.status_code, sha256=hashlib.sha256(r.content).hexdigest(),
                file_internal_modified=wb.properties.modified.isoformat(), response_last_modified=r.headers.get("Last-Modified"))
    wb.close()
    return list(coordinates), meta


def gogi_records(session, areas):
    from shapely.ops import unary_union
    q = dict(f="json", where="1=1", geometry=",".join(map(str, unary_union(list(areas.values())).bounds)),
             geometryType="esriGeometryEnvelope", inSR=4326, outSR=4326, spatialRel="esriSpatialRelIntersects",
             returnGeometry="true", outFields="md_country,md_source_,md_source,onshore_of,type")
    r = session.get(GOGI, params=q, timeout=35)
    r.raise_for_status()
    j = r.json()
    if j.get("error") or j.get("exceededTransferLimit"):
        raise ValueError("Incomplete GOGI catalogue response")
    points = [(f["geometry"]["x"], f["geometry"]["y"]) for f in j["features"]]
    types = Counter(f["attributes"]["type"] for f in j["features"])
    return points, dict(url=GOGI, http=r.status_code, feature_count_joint_envelope=len(points),
                        source_classes=dict(types))


def coverage(points, area, events):
    sites = [xyz(lat, lon) for lon, lat in points if area.covers(Point(lon, lat))]
    tree = cKDTree(np.asarray(sites).reshape(-1, 3))
    dist = [tree.query(p)[0] for _, p in events]
    return dict(sites_inside=len(sites),
                reference_within_m={str(radius): {role:sum(float(d) <= radius and e[0] == role for e, d in zip(events, dist))
                    for role in ("ship", "nonship", "uncertain")} for radius in (100, 200)})


def main():
    areas = regions()
    truth = reference_by_product(BASE / "engineering_local" / "SLCvalidation.csv", areas)
    sources = {}
    candidates = {}
    with PublicSession() as session:
        candidates["NETL_GOGI"], gogi_meta = gogi_records(session, areas)
        for y, pts in platform_records(session).items():
            candidates["OOGP_" + str(y)] = pts
        for y in (2018, 2019):
            pts, meta = flare_records(session, y)
            candidates["VIIRS_" + str(y)] = pts
            sources["VIIRS_" + str(y)] = meta
    scenes = {}
    for product, region in areas.items():
        scenes[product] = dict(reference_counts=dict(Counter(role for role, _ in truth[product])),
            inventories={label:coverage(points, region, truth[product]) for label, points in candidates.items()})
    out = dict(scope="Every admitted validation water polygon; reference proximity only; no detections loaded",
               platform_source=PLATFORMS, platform_dataset_published="2026-01-23",
               gogi=gogi_meta, flare_sources=sources, scenes=scenes)
    Path(__file__).with_name("fixed_reference.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
