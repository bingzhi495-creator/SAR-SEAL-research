"""Measure charted marine coverage inside the nominal Houston IW burst footprints."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from xml.etree import ElementTree as ET

import numpy as np
import requests
import shapely
from shapely.geometry import Polygon, box, shape


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "west_seed_consensus"))
from early_reference import inverse_utm, utm


GRD = "S1A_IW_GRDH_1SDV_20250102T001853_20250102T001918_057258_070B29_785E"
RAW = "S1A_IW_RAW__0SDV_20250102T001849_20250102T001922_057258_070B29_056F"
CDSE_ITEM = "https://earth-search.aws.element84.com/v1/collections/sentinel-1-grd/items/" + GRD.rsplit("_", 1)[0]
AWS = "https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2025/1/2/IW/DV/" + GRD + "/"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
ENC = "https://encdirect.noaa.gov/arcgis/rest/services/encdirect/enc_coastal/MapServer"
BURST = re.compile(r"S1_([0-9]+)_(IW[123])_([0-9]{8}T[0-9]{6})_(VV|VH)_E15D-BURST")
HOUSTON_BOX = (-95.325, 29.250, -94.700, 29.800)
INSET = (0, 20, 50)
LAYERS = {
    "nonnegative_depth": (166, "DRVAL1 >= 0"),
    "nonnegative_dredged": (167, "DRVAL1 >= 0"),
    "negative_depth": (166, "DRVAL1 < 0"),
    "unsurveyed": (168, "1=1"),
    "land": (171, "1=1"),
}


def get(url, maximum, params=None):
    with requests.get(url, params=params, timeout=(8, 24), stream=True, allow_redirects=False) as response:
        response.raise_for_status()
        raw = response.raw.read(maximum + 1, decode_content=True)
        if not len(raw) <= maximum:
            raise ValueError(f"Oversized metadata response for {url}")
        return raw, dict(http=response.status_code, bytes=len(raw), sha256=sha256(raw).hexdigest(),
                         hits=response.headers.get("CMR-Hits"))


def polygonal(geometry):
    if not geometry.is_valid:
        geometry = shapely.make_valid(geometry)
    if geometry.geom_type in ("Polygon", "MultiPolygon"):
        return geometry
    return shapely.union_all([polygonal(g) for g in shapely.get_parts(geometry)
                              if g.geom_type in ("Polygon", "MultiPolygon", "GeometryCollection")])


def projected(geom):
    return polygonal(shapely.transform(shapely.segmentize(geom, .005),
                                      lambda xy: utm(xy[:, 0], xy[:, 1], 15)))


def from_cmr(row):
    polygons = row["polygons"]
    if len(polygons) != 1 or len(polygons[0]) != 1:
        raise ValueError("Expected a single ASF catalogue footprint.")
    boundary = np.fromstring(polygons[0][0], sep=" ").reshape(-1, 2)
    return polygonal(Polygon(boundary[:, ::-1]))


def product_outline(name):
    raw, meta = get(CMR, 100_000, {"provider": "ASF", "producer_granule_id": name})
    rows = json.loads(raw)["feed"]["entry"]
    assert rows and int(meta["hits"]) == len(rows)
    geometries = [from_cmr(row) for row in rows]
    meta["concept_ids"] = [row["id"] for row in rows]
    meta["different_duplicate_footprints"] = sum(not g.equals(geometries[0]) for g in geometries)
    return polygonal(shapely.intersection_all(geometries)), meta


def focused_edge():
    raw, rec = get(AWS + "annotation/iw-vv.xml", 3_000_000)
    doc = ET.fromstring(raw)
    header = doc.find("adsHeader")
    assert header.findtext("missionId") == "S1A"
    assert header.findtext("productType") == "GRD"
    assert header.findtext("polarisation") == "VV"
    assert int(header.findtext("absoluteOrbitNumber")) == 57258
    lines = int(doc.findtext(".//numberOfLines"))
    samples = int(doc.findtext(".//numberOfSamples"))
    grid = defaultdict(dict)
    for node in doc.findall(".//geolocationGridPoint"):
        line = int(node.findtext("line"))
        pixel = int(node.findtext("pixel"))
        assert pixel not in grid[line]
        grid[line][pixel] = (float(node.findtext("longitude")), float(node.findtext("latitude")))
    seq = sorted(grid)
    assert seq[0] == 0 and seq[-1] == lines - 1 and len(seq) >= 2
    assert all(min(row) == 0 and max(row) == samples - 1 for row in grid.values())
    top = [grid[seq[0]][j] for j in sorted(grid[seq[0]])]
    bottom = [grid[seq[-1]][j] for j in sorted(grid[seq[-1]], reverse=True)]
    right = [grid[i][samples - 1] for i in seq[1:-1]]
    left = [grid[i][0] for i in seq[-2:0:-1]]
    geom = Polygon(top + right + bottom + left)
    assert geom.is_valid
    rec.update(lines=lines, samples=samples, grid_points=sum(map(len, grid.values())),
               perimeter_samples=len(top + right + bottom + left), verified_ends=True)
    return geom, rec


def burst_outlines(bounds):
    raw, meta = get(CMR, 800_000, {"collection_concept_id": "C2709161906-ASF",
                                   "temporal": "2025-01-02T00:18:48Z,2025-01-02T00:19:24Z",
                                   "bounding_box": ",".join(map(str, bounds)), "page_size": 100})
    rows = json.loads(raw)["feed"]["entry"]
    assert len(rows) == int(meta["hits"])
    records = defaultdict(dict)
    for row in rows:
        match = BURST.fullmatch(row["title"])
        if match is None:
            continue
        number, beam, time_id, pol = match.groups()
        k = (beam, int(number), time_id)
        assert pol not in records[k]
        records[k][pol] = (row, from_cmr(row))
    out = {}
    assert len(records) == 27
    for (beam, number, suffix), pair in records.items():
        assert set(pair) == {"VV", "VH"}
        (vv, vvg), (vh, vhg) = pair["VV"], pair["VH"]
        assert vv["time_start"] == vh["time_start"] and vv["time_end"] == vh["time_end"]
        out[f"{beam}_{number}"] = (polygonal(vvg.intersection(vhg)),
                                   dict(iw=beam, burst=number, id_time=suffix, start_utc=vv["time_start"],
                                        end_utc=vv["time_end"], vv=vv["id"], vh=vh["id"],
                                        vv_vh_footprints_equal=vvg.equals(vhg)))
    meta["exact_E15D_polarized_records"] = 2 * len(out)
    return out, meta


def chart(bounds, layer, where):
    query = dict(f="geojson", where=where, geometryType="esriGeometryEnvelope",
                 inSR=4326, outSR=4326, spatialRel="esriSpatialRelIntersects",
                 geometry=",".join(f"{v:.8f}" for v in bounds), outFields="DRVAL1" if "DRVAL" in where else "OBJL",
                 geometryPrecision=7, maxAllowableOffset=.000018, returnGeometry="true")
    raw, rec = get(f"{ENC}/{layer}/query", 8_000_000, query)
    result = json.loads(raw)
    if result.get("type") != "FeatureCollection" or result.get("exceededTransferLimit"):
        raise ValueError(f"Incomplete NOAA chart response from layer {layer}")
    objects = result["features"]
    if "DRVAL" in where:
        values = [float(next(v for k, v in obj["properties"].items() if k.upper() == "DRVAL1")) for obj in objects]
        assert all(value < 0. if "<" in where else value >= 0. for value in values)
    geometry = projected(polygonal(shapely.union_all([polygonal(shape(obj["geometry"])) for obj in objects])))
    rec.update(layer=layer, where=where, features=len(objects), source_maximum_offset_degrees=.000018)
    return geometry, rec


def area(geometry):
    return float(geometry.area / 1.e6)


def per_area(items, limit, water):
    ordered = sorted(items, key=lambda key: (items[key][1]["start_utc"], key))
    records, totals = {}, {}
    for radius in INSET:
        clips = []
        claimed = Polygon()
        for key in ordered:
            geom = items[key][0].intersection(limit).intersection(water[radius])
            exclusive = geom.difference(claimed)
            claimed = shapely.union_all((claimed, geom))
            clips.append(geom)
            rec = records.setdefault(key, dict(nominal_after_extent_clip_km2=area(items[key][0].intersection(limit)),
                                               by_inset_m={}))
            rec["by_inset_m"][str(radius)] = dict(individual_water_km2=area(geom), unique_time_order_km2=area(exclusive))
        independent = shapely.union_all(clips)
        assert abs(independent.area - claimed.area) < 1.
        each = [rec["by_inset_m"][str(radius)] for rec in records.values()]
        summed = sum(rec["individual_water_km2"] for rec in each)
        unique = sum(rec["unique_time_order_km2"] for rec in each)
        assert abs(unique - area(independent)) < 1.e-6
        totals[str(radius)] = dict(summed_burst_water_km2=summed, unique_water_km2=area(independent),
                                   repeated_water_km2=summed - area(independent),
                                   positive_water_bursts=sum(rec["individual_water_km2"] > 0. for rec in each))
    return dict(totals=totals, by_burst=records)


def run(mask_out):
    stac, stac_meta = get(CDSE_ITEM, 80_000)
    doc = json.loads(stac)
    assert GRD in doc["assets"]["vv"]["href"]
    stac_outline = polygonal(shape(doc["geometry"]))
    bounds = tuple(stac_outline.bounds)
    with ThreadPoolExecutor(9) as pool:
        rest = {
            "grd": pool.submit(product_outline, GRD), "raw": pool.submit(product_outline, RAW),
            "xml": pool.submit(focused_edge), "bursts": pool.submit(burst_outlines, bounds),
        }
        chart_futures = {name: pool.submit(chart, bounds, *value) for name, value in LAYERS.items()}
        grd, grd_meta = rest["grd"].result()
        raw, raw_meta = rest["raw"].result()
        xml, xml_meta = rest["xml"].result()
        bursts, burst_meta = rest["bursts"].result()
        charts = {k: f.result() for k, f in chart_futures.items()}
    shapes = {k: projected(g) for k, g in (("stac", stac_outline), ("asf_grd", grd), ("asf_raw", raw), ("vv_xml", xml))}
    common = polygonal(shapely.intersection_all(tuple(shapes.values())))
    assert area(common) > 0.
    projected_bursts = {k: (projected(g).intersection(common), meta) for k, (g, meta) in bursts.items()}
    chart_wet = shapely.union_all([charts[k][0] for k in ("nonnegative_depth", "nonnegative_dredged")])
    exclude = shapely.union_all([charts[k][0] for k in ("negative_depth", "unsurveyed", "land")])
    unbuffered = polygonal(chart_wet.difference(exclude))
    masks = {d: polygonal(unbuffered.buffer(-d)) if d else unbuffered for d in INSET}
    port = projected(box(*HOUSTON_BOX))
    scopes = {"nominal_common": per_area(projected_bursts, common, masks),
              "prior_houston_ais_box": per_area(projected_bursts, common.intersection(port), masks)}
    if mask_out is not None:
        if HERE.parent.resolve() in mask_out.resolve().parents or mask_out.suffix != ".wkb":
            raise ValueError("Temporary geometry requires a .wkb path outside the public results tree.")
        geom = polygonal(shapely.union_all([b[0] for b in projected_bursts.values()]).intersection(masks[20]))
        assert abs(area(geom) - scopes["nominal_common"]["totals"]["20"]["unique_water_km2"]) < 1.e-6
        wgs84 = polygonal(shapely.transform(geom, lambda xy: inverse_utm(xy, 15)[:, ::-1]))
        np.testing.assert_allclose(area(projected(wgs84)), area(geom), rtol=1.e-7, atol=1.e-4)
        with mask_out.open("xb") as file:
            file.write(shapely.to_wkb(wgs84))
    return dict(source=dict(stac=stac_meta, official_asf_grd=grd_meta, official_asf_raw=raw_meta,
                            public_grd_annotation=xml_meta, asf_iw_bursts=burst_meta,
                            noaa_coastal={name: rec for name, (_, rec) in charts.items()}),
                nominal_footprint_area_km2={name: area(g) for name, g in shapes.items()},
                common_clipping_area_km2=area(common), common_clipping_area_in_port_box_km2=area(common.intersection(port)),
                bursts_by_subswath=dict(Counter(v[1]["iw"] for v in projected_bursts.values())),
                burst_receipts={k: v[1] for k, v in projected_bursts.items()},
                chart_area_definition="NOAA Coastal positive depth or dredged area minus land, negative depth and unsurveyed",
                area_projection="WGS84 / UTM 15N; no pixel validity or instantaneous water state",
                temporary_mask_rule="WGS84 geometry equivalent to the nominal common scope unique water with 20 m inset",
                scopes=scopes, measured_rd_search_area_km2=None, waveforms_read_bytes=0,
                ais_rows_read=0, formal_independent_score=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mask-out", type=Path)
    args = parser.parse_args()
    result = run(args.mask_out)
    for name, scope in result["scopes"].items():
        print(name, scope["totals"], flush=True)
    (HERE / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
