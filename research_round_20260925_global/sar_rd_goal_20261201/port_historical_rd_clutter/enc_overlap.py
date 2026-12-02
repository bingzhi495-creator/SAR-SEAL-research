"""Retrospectively compare repeat alarms with publicly charted point records."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
from pyproj import Transformer
import requests
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from lock import audit, HERE, write
from score import cardinality, GATES

SOURCE = "https://encdirect.noaa.gov/arcgis/rest/services/encdirect/enc_harbour/MapServer"
EXTENT = dict(xmin=-74.20, ymin=40.60, xmax=-74.10, ymax=40.71, spatialReference={"wkid":4326})
LAYERS = {18: "SORDAT,CATSLC,WATLEV", 33: "SORDAT,CATOBS,WATLEV",
          56: "SORDAT,CATMOR,WATLEV", 58:"SORDAT,CATPLE"}
EQUIPMENT = {"1","2","3","4","5","dolphin","deviation dolphin","bollard","tie-up wall","post or pile"}
ORDINARY = ("newark_january_search", "newark_jan28_search")
KINDS = ("rd__cap20", "focused__cap20", "focused__z4")


def fetch(layer, fields):
    params = dict(f="json", where="1=1", geometryType="esriGeometryEnvelope",
                  geometry=json.dumps(EXTENT, separators=(",",":")), inSR=4326, outSR=4326,
                  spatialRel="esriSpatialRelIntersects", returnGeometry="true", outFields=fields)
    with requests.Session() as session:
        session.auth = lambda req: req
        response = session.get(f"{SOURCE}/{layer}/query", params=params, timeout=(10,30))
        response.raise_for_status()
        obj = response.json()
    assert "error" not in obj and not obj.get("exceededTransferLimit")
    result = []
    for f in obj.get("features", []):
        a, g = f["attributes"], f.get("geometry")
        date = str(a.get("SORDAT") or "")
        if not g or len(date)!=8 or not date.isdigit() or not "19000000"<date<"20250123":
            continue
        if layer==33 and str(a.get("WATLEV")).lower() not in ("2","always dry"):
            continue
        if layer==56 and str(a.get("CATMOR")).lower() not in EQUIPMENT:
            continue
        result.append((g["x"],g["y"]))
    return layer, result


def run(data):
    with ThreadPoolExecutor(max_workers=4) as pool:
        files = dict(pool.map(lambda p: fetch(*p), LAYERS.items()))
    points = np.asarray([p for coords in files.values() for p in coords])
    transformer = Transformer.from_crs(4326,32618,always_xy=True)
    known = np.column_stack(transformer.transform(*points.T))
    alarms, grids = [], []
    for name in ORDINARY:
        with np.load(audit.ordinary(data/name/"water_blind.npz"),allow_pickle=False) as z:
            alarms.append({key:z[key][:,1:] for key in KINDS})
        with np.load(audit.ordinary(data/name/"water_domain.npz"),allow_pickle=False) as z:
            active=z["scoreable"]
            grids.append(cKDTree(np.column_stack((z["center_x"][active],z["center_y"][active]))))
    report = {}
    for key in KINDS:
        full = [a[key] for a in alarms]
        near = [cdist(a,known) for a in full]
        support = [tree.query(a)[0]<=17. for a,tree in zip(full,grids[::-1],strict=True)]
        a,b = [x[m] for x,m in zip(full,support,strict=True)]
        n1,n2 = [x[m] for x,m in zip(near,support,strict=True)]
        links = cdist(a,b)
        pairs = {}
        for g in GATES:
            ok = links <= g
            pairs[str(g)] = dict(all_shared_pairs=cardinality(ok), with_a_common_ENC_record={})
            for radius in GATES:
                same = (n1 <= radius).astype(np.int32) @ (n2 <= radius).astype(np.int32).T > 0
                pairs[str(g)]["with_a_common_ENC_record"][str(radius)] = cardinality(ok & same)
        report[key] = dict(common_approximate_support_counts=[int(m.sum()) for m in support],
                           full_list_alerts_with_any_ENC_record=[
                               {str(g):int((ad <= g).any(axis=1).sum()) for g in GATES} for ad in near],
                           one_to_one_repeat_pairs=pairs)
    return dict(endpoint=SOURCE, compilation="live ENC records with an earlier SOURCE_DATE field",
                source_date_requires_full_day=True, record_count_by_layer={str(k):len(v) for k,v in files.items()},
                exact_near_integer_cell_radius_m=17, results=report, formal_confirmation_scored=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    a=p.parse_args()
    write(HERE/"enc_overlap.json",run(a.data))

