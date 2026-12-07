"""Bounded same-acquisition dual-polarization GRD and official Klaipeda berth lines."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import runpy
from xml.etree import ElementTree

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import label
from shapely import contains_xy, distance, points
from shapely.geometry import shape
from shapely.ops import transform, unary_union
from pyproj import Transformer
import tifffile


HERE = Path(__file__).resolve().parent
READ = runpy.run_path(str(HERE.parent / "ballard_lock_coincident_grd_tiles" / "probe.py"))["read"]
SLICE = ("https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2025/7/24/IW/DV/"
         "S1A_IW_GRDH_1SDV_20250724T045959_20250724T050024_060221_077BCD_6B29/")
RAW = "S1A_IW_RAW__0SDV_20250724T045956_20250724T050028_060221_077BCD_5996"
SOURCE = "https://services7.arcgis.com/EqBbUyhxyibIMBG1/arcgis/rest/services/Uosto_planas/FeatureServer/"
DASH = "https://www.arcgis.com/sharing/rest/content/items/cbf4ed90e0884d6885c8a7e2ed06067a/data"
POINTS = "https://www.klaipedatraffic.lt/overlays/berth_numbers.geojson"
EARTH_SEARCH = "https://earth-search.aws.element84.com/v1/search"
KEYS = ("3", "80a", "100", "143")
BOUNDING_BOX = "21.04,55.61,21.18,55.78"
TO_METERS = Transformer.from_crs(4326, 32634, always_xy=True)
HEAD_BYTES = 85_000
SCIENTIFIC_BUDGET = 9_000_000


def load(url, params=None, cap=100_000):
    data, record = READ(url, cap, params=params)
    parsed = json.loads(data)
    if "error" in parsed:
        raise ValueError(f"Data provider error {parsed['error'].get('code')} for {url}")
    return parsed, record


def geometry():
    map_info, index = load(DASH, {"f": "json"})
    def nested(layers):
        for row in layers:
            if row.get("url"):
                yield row["url"]
            yield from nested(row.get("layers", []))
    assert {SOURCE+"0", SOURCE+"2"} <= set(nested(map_info["operationalLayers"]))
    cfg = {"f": "geojson", "outSR": 4326, "returnGeometry": "true"}
    with ThreadPoolExecutor(4) as pool:
        shapes = pool.submit(load, SOURCE+"0/query", cfg | {
            "where": "KRANTINES_NR IN ('3','80a','80A','100','143')",
            "outFields": "KRANTINES_NR,CREATED_DATE,LAST_EDITED_DATE,GALIOJA"})
        soundings = pool.submit(load, SOURCE+"2/query", cfg | {
            "where": "1=1", "geometry": "20.97,55.61,21.21,55.80", "geometryType": "esriGeometryEnvelope",
            "inSR": 4326, "spatialRel": "esriSpatialRelIntersects", "outFields": "GYLIS"})
        community = pool.submit(load, POINTS)
        metadata = pool.submit(load, SOURCE+"0", {"f": "json"})
        (berths, berths_receipt), (depth, depth_receipt), (anchors, anchors_receipt), (meta, meta_receipt) = [
            task.result() for task in (shapes, soundings, community, metadata)]
    lines = {str(f["properties"]["KRANTINES_NR"]).strip().lower(): transform(TO_METERS.transform, shape(f["geometry"]))
             for f in berths["features"] if f["properties"]["GALIOJA"] == 1}
    assert set(lines) == set(KEYS) and len(berths["features"]) == 4
    negatives = [transform(TO_METERS.transform, shape(f["geometry"])) for f in depth["features"]
                 if f["properties"]["GYLIS"] is not None and f["properties"]["GYLIS"] <= -3]
    wet = unary_union(negatives)
    ref = {str(f["properties"]["number"]).strip().lower(): transform(TO_METERS.transform, shape(f["geometry"]))
           for f in anchors["features"] if str(f["properties"]["number"]).strip().lower() in KEYS}
    delta = {k: round(lines[k].distance(ref[k]), 3) for k in KEYS}
    valid_date = max(f["properties"]["LAST_EDITED_DATE"] for f in berths["features"])
    assert valid_date == meta["editingInfo"]["lastEditDate"] or valid_date < meta["editingInfo"]["lastEditDate"]
    return lines, wet, dict(berth_geometry_receipts=[index, meta_receipt, berths_receipt, depth_receipt, anchors_receipt],
                            official_bathy_negative_depth_polygons=len(negatives),
                            published_berth_layer_edited_utc=datetime.fromtimestamp(
                                meta["editingInfo"]["lastEditDate"]/1000, timezone.utc).isoformat(),
                            official_berth_line_lengths_m={k: round(lines[k].length, 3) for k in KEYS},
                            community_point_offset_to_official_berth_m=delta)


def manifest():
    data, rec = READ(SLICE+"manifest.safe", 65_000)
    xml = ElementTree.fromstring(data)
    keys = ("Level-0 Product", "AUX_INS", "AUX_CAL")
    m = {n.get("role"): n.get("name").rsplit("/", 1)[-1].removesuffix(".SAFE")
         for n in xml.findall(".//{*}resource") if n.get("role") in keys}
    assert m["Level-0 Product"] == RAW
    return rec | {"production_inputs": m}


def optical():
    params = {"collections": "sentinel-2-l2a", "bbox": BOUNDING_BOX,
              "datetime": "2025-07-24T04:50:00Z/2025-07-24T05:11:00Z", "limit": 20}
    result, evidence = load(EARTH_SEARCH, params)
    assert len(result["features"]) == result["context"]["matched"]
    return evidence | {"matching_granules": len(result["features"])}


def slices(lines, wet, ties, shape_bound):
    raster_to_m = LinearNDInterpolator(ties[:, :2], np.column_stack(TO_METERS.transform(ties[:, 3], ties[:, 4])))
    m_to_raster = LinearNDInterpolator(np.column_stack(TO_METERS.transform(ties[:, 3], ties[:, 4])), ties[:, :2])
    contexts = {}
    for k in KEYS:
        line = lines[k]
        outline = np.asarray(line.buffer(275).envelope.exterior.coords)
        proposed = m_to_raster(outline)
        assert np.isfinite(proposed).all()
        x0, y0 = np.floor(proposed.min(axis=0)).astype(int)
        x1, y1 = np.ceil(proposed.max(axis=0)).astype(int)
        assert 0 <= y0 < y1 < shape_bound[0] and 0 <= x0 < x1 < shape_bound[1]
        y, x = np.mgrid[y0:y1, x0:x1]
        geom = raster_to_m(x, y)
        gx, gy = geom[:, :, 0], geom[:, :, 1]
        d = distance(points(gx, gy), line)
        mapped_wet = contains_xy(wet, gx, gy)
        cell_m = np.linalg.norm(geom[0, 1] - geom[0, 0])*np.linalg.norm(geom[1, 0] - geom[0, 0])
        keys = {"wet_20_80_m": mapped_wet & (d >= 20) & (d < 80),
                "wet_130_230_m": mapped_wet & (d >= 130) & (d < 230),
                "within_20_m_of_berth": d < 20}
        assert all(v.sum() >= 12 for v in keys.values())
        contexts[k] = dict(bounds=(y0, x0, y1, x1), coords=geom, masks=keys,
                           nominal_intensity_coverage_m2=round((y1-y0)*(x1-x0)*cell_m, 1),
                           projected_pixel_area_m2=round(float(cell_m), 3))
    return contexts


def open_tiff(pol):
    url = SLICE+"measurement/iw-"+pol+".tiff"
    head, rec = READ(url, HEAD_BYTES, span=(0, HEAD_BYTES-1))
    sheet = tifffile.TiffFile(BytesIO(head))
    p = sheet.pages[0]
    ties = np.array(p.tags[33922].value).reshape(-1, 6)
    assert p.is_tiled and len(ties) == 210 and p.dtype == np.uint16 and p.shape == (16669, 26549)
    return url, sheet, p, ties, rec


def layout(entries, contexts):
    all_tiles = {}
    for pol,(url, _,p, _,_) in entries.items():
        height, width = p.tilelength, p.tilewidth
        cols = (p.imagewidth+width-1)//width
        required = {}
        for k, c in contexts.items():
            y0,x0,y1,x1 = c["bounds"]
            required[k] = {(row,col) for row in range(y0//height,(y1-1)//height+1)
                           for col in range(x0//width,(x1-1)//width+1)}
        indices = {(row,col): row*cols+col for row,col in set().union(*required.values())}
        all_tiles[pol] = required, indices
    cap = sum(entries[pol][2].databytecounts[i] for pol, (_,lut) in all_tiles.items() for i in lut.values())
    assert cap <= SCIENTIFIC_BUDGET
    return all_tiles, cap


def read_tiles(entry, tiles, contexts):
    url, _, p, _, _ = entry
    required, index = tiles
    def one(pair):
        key, i = pair
        n, offset = p.databytecounts[i], p.dataoffsets[i]
        payload, rec = READ(url, n, span=(offset,offset+n-1))
        assert rec["content_range"].startswith(f"bytes {offset}-{offset+n-1}/")
        decoded, _, _ = p.decode(payload, i)
        return key, decoded[0, :, :, 0], rec
    with ThreadPoolExecutor(4) as pool:
        blocks = list(pool.map(one, sorted(index.items())))
    memo = {k:v for k,v,_ in blocks}
    result = {}
    h,w = p.tilelength,p.tilewidth
    for k in KEYS:
        y0,x0,y1,x1 = contexts[k]["bounds"]
        tiled = np.zeros((y1-y0,x1-x0), np.uint16)
        for row,col in required[k]:
            y, x = row*h, col*w
            ya,yb = max(y0,y),min(y1,y+h)
            xa,xb = max(x0,x),min(x1,x+w)
            tiled[ya-y0:yb-y0,xa-x0:xb-x0] = memo[row,col][ya-y:yb-y,xa-x:xb-x]
        assert np.isfinite(tiled).all()
        result[k] = tiled
    return result,[proof for _,_,proof in blocks]


def analyze(vv, vh, context):
    masks = context["masks"]
    hist = {}
    for key, image in (("vv",vv),("vh",vh)):
        hist[key] = {}
        for zone, mask in masks.items():
            values = image[mask]
            assert (values != 0).all()
            hist[key][zone] = dict(pixels=len(values), median=float(np.median(values)),
                                  q90=float(np.quantile(values,.9)), q99=float(np.quantile(values,.99)),
                                  max=int(values.max()))
    near, far = masks["wet_20_80_m"], masks["wet_130_230_m"]
    # Shared bright connected components are screening cues, rather than target labels.
    floor_vv = np.quantile(vv[far],.95)
    floor_vh = np.quantile(vh[far],.95)
    hot = near & (vv > floor_vv) & (vh > floor_vh)
    eight_neighbors = np.ones((3,3))
    labels,n = label(hot,eight_neighbors)
    full_labels, _ = label((vv > floor_vv) & (vh > floor_vh),eight_neighbors)
    shore_labels = set(full_labels[masks["within_20_m_of_berth"]]) - {0}
    comps = []
    for i in range(1,n+1):
        membership = labels==i
        if membership.sum() >= 3:
            coords = context["coords"][membership]
            variance = np.linalg.eigvalsh(np.cov(coords.T))
            span = np.linalg.norm(coords.max(axis=0)-coords.min(axis=0))
            comps.append(dict(pixels=int(len(coords)), bounding_diagonal_m=round(float(span),2),
                              covariance_axis_ratio=round(float(np.sqrt((variance[1]+1)/(variance[0]+1))),2),
                              same_threshold_component_reaches_20m_berth_band=bool(shore_labels.intersection(full_labels[membership]))))
    return dict(crop_shape=list(vh.shape), map_pixel_area_m2=context["projected_pixel_area_m2"],
                sampled_rectangular_proxy_area_m2=context["nominal_intensity_coverage_m2"],
                detected_amplitude_dn=hist, offshore_95th_threshold_dn={"vv": float(floor_vv), "vh": float(floor_vh)},
                near_wet_pixels_bright_in_both_polarizations=int(hot.sum()),
                near_joint_bright_components_at_least_3_pixels=sorted(comps,key=lambda x:-x["pixels"]))


def audit():
    with ThreadPoolExecutor(5) as pool:
        g, m, o = [pool.submit(f) for f in (geometry,manifest,optical)]
        jobs = {pol:pool.submit(open_tiff,pol) for pol in ("vv","vh")}
        lines, chart, geom = g.result()
        matrices = {pol:future.result() for pol,future in jobs.items()}
        lineage, searches = m.result(), o.result()
    assert np.array_equal(matrices["vv"][3], matrices["vh"][3])
    contexts = slices(lines, chart, matrices["vv"][3], matrices["vv"][2].shape)
    plan, byte_total = layout(matrices,contexts)
    print("CHART",geom["community_point_offset_to_official_berth_m"],
          "TILES",{k: list(p[1].values()) for k,p in plan.items()},"BYTES",byte_total,flush=True)
    with ThreadPoolExecutor(2) as pool:
        data = {name:pool.submit(read_tiles,entry,plan[name],contexts) for name,entry in matrices.items()}
        vv,vv_tiles = data["vv"].result()
        vh,vh_tiles = data["vh"].result()
    for row in matrices.values():
        row[1].close()
    aggregate = {name:analyze(vv[name],vh[name],c) for name,c in contexts.items()}
    return {"geometry":geom,"same_product_grd_manifest":lineage,"narrow_optical_search":searches,
            "grd_metadata_inputs":{k:v[-1] for k,v in matrices.items()}, "grd_scientific_inputs":vv_tiles+vh_tiles,
            "grd_science_bytes":byte_total,"defer_hull_and_empty_water_assignments":True,
            "independent_ship_centres":0,"formal_scored_area_km2":0,"berths":aggregate}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("receipt",type=Path)
    args = parser.parse_args()
    r = audit()
    args.receipt.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n",encoding="utf-8")


