"""Bounded water-only footprint check against the two public Sydney radar items."""
import json
from pathlib import Path
from urllib.parse import urlencode
from shutil import which
import subprocess
from urllib.request import Request, urlopen

from pyproj import Transformer
from shapely import make_valid, union_all
from shapely.geometry import shape
from shapely.ops import transform

HERE = Path(__file__).resolve().parent
STAC = ("https://capella-open-data.s3.us-west-2.amazonaws.com/stac/capella-open-data-by-datetime/"
        "capella-open-data-2023/capella-open-data-2023-08/capella-open-data-2023-08-01")
NSW = "https://maps.six.nsw.gov.au/arcgis/rest/services/public/NSW_Hydrography/MapServer"
WATER_LAYER = 16
MAX_RADAR_JSON = 128 * 1024
MAX_WATER_JSON = 4 * 1024 * 1024
PROJECTION = Transformer.from_crs(4326, 32756, always_xy=True)
SIMPLIFY_DEGREES = .00002


def json_limit(url, cap):
    request = Request(url, headers={"User-Agent": "Public scientific SAR footprint check"})
    if url.startswith(NSW):
        client = which("curl.exe") or which("curl")
        if client is None:
            raise RuntimeError("A system curl is required for NSW TLS verification")
        args = [client, "--silent", "--show-error", "--fail", "--proto", "=https",
                "--connect-timeout", "12", "--max-time", "30", "--max-filesize", str(cap), url]
        with subprocess.Popen(args, stdout=subprocess.PIPE) as proc:
            raw = proc.stdout.read(cap + 1)
            if len(raw) > cap:
                proc.terminate()
                raise ValueError("Water geometry is larger than the bounded query")
            if proc.wait():
                raise OSError("Official NSW water query failed")
    else:
        with urlopen(request, timeout=30) as response:
            raw = response.read(cap + 1)
    if len(raw) > cap:
        raise ValueError(f"Response exceeds {cap} byte limit: {url.split('?')[0]}")
    content = json.loads(raw)
    if "error" in content or content.get("exceededTransferLimit"):
        raise ValueError(f"Incomplete public result at {url.split('?')[0]}")
    return content, len(raw)


def radar(kind):
    ident = f"CAPELLA_C10_SP_{kind}_HH_20230801113907_20230801113927"
    content, length = json_limit(f"{STAC}/{ident}/{ident}.json", MAX_RADAR_JSON)
    assert content["id"] == ident
    return make_valid(shape(content["geometry"])), length


def water(bounds):
    area = dict(zip(("xmin", "ymin", "xmax", "ymax"), bounds, strict=True))
    query = urlencode(dict(geometry=json.dumps(area), geometryType="esriGeometryEnvelope",
                           inSR=4326, outSR=4326, spatialRel="esriSpatialRelIntersects",
                           where="1=1", outFields="classsubtype", maxAllowableOffset=SIMPLIFY_DEGREES,
                           geometryPrecision=6, returnGeometry="true", f="geojson"))
    payload, nbytes = json_limit(f"{NSW}/{WATER_LAYER}/query?{query}", MAX_WATER_JSON)
    shapes = [make_valid(shape(obj["geometry"])) for obj in payload["features"] if obj["geometry"]]
    assert payload["type"] == "FeatureCollection" and all(g.is_valid for g in shapes)
    if not shapes or len(shapes) >= 1000:
        raise ValueError("Water geometry absent or feature limit reached")
    return union_all(shapes), len(shapes), nbytes


def km2(geom):
    return transform(PROJECTION.transform, geom).area / 1e6


def run():
    cp, cp_bytes = radar("CPHD")
    focused, gec_bytes = radar("GEC")
    common = cp.intersection(focused)
    assert not common.is_empty and common.is_valid
    wet, queried, water_bytes = water(common.bounds)
    area = common.intersection(wet)
    report = dict(layer_url=f"{NSW}/{WATER_LAYER}", matched_water_polygons=queried,
                  capella_common_area_km2=km2(common), nsw_mapped_water_km2=km2(area),
                  strictly_inside_24m_quarter_probe_margin_km2=km2(area) if area.is_empty else
                  transform(PROJECTION.transform, area).buffer(-6 * 2**.5).area / 1e6,
                  simplification_degrees=SIMPLIFY_DEGREES, coordinate_crs="EPSG:32756",
                  request_bytes=dict(cphd_stac=cp_bytes, gec_stac=gec_bytes, water=water_bytes),
                  radar_samples_read=False, vessel_reference_read=False,
                  radar_support_measured=False, engineering_scored=False)
    (HERE / "water_receipt.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                             encoding="utf8")
    print(json.dumps(report))


if __name__ == "__main__":
    run()