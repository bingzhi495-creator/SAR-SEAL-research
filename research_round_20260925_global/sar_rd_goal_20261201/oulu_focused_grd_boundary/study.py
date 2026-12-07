"""Test same-pass Oulu GRD footprints and compare fixed shoreline-relative windows."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
import runpy
from xml.etree import ElementTree as ET

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import label
import tifffile


HERE = Path(__file__).resolve().parent
READ = runpy.run_path(str(HERE.parent / "ballard_lock_coincident_grd_tiles" / "probe.py"))["read"]
NAMES = {
    "6093": "S1B_IW_GRDH_1SDV_20210922T154918_20210922T154943_028813_03704F_6093",
    "4E82": "S1B_IW_GRDH_1SDV_20210922T154943_20210922T155008_028813_03704F_4E82",
}
ROOT = "https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2021/9/22/IW/DV/"
REF = json.loads((HERE.parent / "oulu_eb0c_berth_georeference" / "receipt.json").read_text(encoding="utf-8"))
OR = REF["berth_references"]["OR102"]
NS = REF["berth_references"]["NS201"]
LAT, LON = OR["representative_lat_lon"]
SOUTHWARD = np.deg2rad(OR["along_quay_deg"])
ZONES = {
    "berth_water": (-55, 52, 20, 85),
    "shift_along_quay": (-180, -72, 20, 85),
    "shift_offshore": (-55, 52, 105, 170),
    "near_quay": (-55, 52, -10, 20),
    "land_side": (-55, 52, -80, -20),
    "southeast_corner": (55, 123, -20, 50),
}


def url(code, suffix):
    return ROOT + NAMES[code] + "/" + suffix


def manifest(code):
    content, evidence = READ(url(code, "manifest.safe"), 70000)
    xml = ET.fromstring(content)
    def source(role):
        product, = {x.get("name").rsplit("/", 1)[-1] for x in xml.findall(".//{*}resource") if x.get("role") == role}
        return product
    return dict(response=evidence, raw=source("Level-0 Product"), slc=source("Level-1 Intermediate SLC Product"),
                times=[xml.findtext(".//{*}"+tag) for tag in ("startTime", "stopTime")])


def coordinates(lon, lat):
    north = (lat - LAT) * 111492.0
    east = (lon - LON) * 111560.0 * np.cos(np.deg2rad(LAT))
    return np.cos(SOUTHWARD) * north + np.sin(SOUTHWARD) * east, np.sin(SOUTHWARD) * north - np.cos(SOUTHWARD) * east


def measure(amplitude, along, water):
    masks = {name: (along >= a) & (along < b) & (water >= c) & (water < d) for name, (a, b, c, d) in ZONES.items()}
    region_results = {}
    for name, mask in masks.items():
        z = amplitude[mask]
        assert len(z) and np.isfinite(z).all() and (z > 0).all()
        region_results[name] = dict(n=int(z.size), median=float(np.median(z)), p90=float(np.percentile(z, 90)),
                                    maximum=int(z.max()))
    compare = masks["shift_offshore"] | masks["shift_along_quay"]
    threshold = float(np.percentile(amplitude[compare], 95))
    components, _ = label(amplitude >= threshold, structure=np.ones((3, 3)))
    target = masks["berth_water"]
    peak = np.unravel_index(np.argmax(np.where(target, amplitude, 0)), amplitude.shape)
    peak_component = int(components[peak])
    connected = components == peak_component if peak_component else np.zeros_like(target)
    return dict(zones=region_results, shifted_water_p95=threshold,
                berth_peak_relative_m=[round(float(matrix[peak]), 1) for matrix in (along, water)],
                berth_above_threshold_n=int((target & (amplitude >= threshold)).sum()),
                berth_peak_component_n=int(connected.sum()),
                component_touches_near_shore_or_land=bool((connected & (water <= 20)).any()),
                component_min_water_m=round(float(water[connected].min()), 1) if connected.any() else None,
                component_max_water_m=round(float(water[connected].max()), 1) if connected.any() else None,
                component_touches_shifted_along_zone=bool((connected & masks["shift_along_quay"]).any()),
                component_touches_southeast_corner=bool((connected & masks["southeast_corner"]).any()),
                component_touches_window_edge=bool(connected[0].any() or connected[-1].any() or connected[:, 0].any() or connected[:, -1].any()))


def asset(code, pol):
    public_url = url(code, "measurement/iw-" + pol + ".tiff")
    content, header = READ(public_url, 262144, span=(0, 262143))
    with tifffile.TiffFile(BytesIO(content)) as f:
        image = f.pages[0]
        ties = np.asarray(image.tags[33922].value).reshape(-1, 6)
        estimate_px = LinearNDInterpolator(ties[:, 3:5], ties[:, :2])
        estimates = [estimate_px(lon, lat) for lat, lon in (OR["representative_lat_lon"], NS["representative_lat_lon"])]
        values = [position.tolist() if np.isfinite(position).all() else None for position in estimates]
        result = dict(header=header, shape=list(image.shape), ties=int(len(ties)), position_OR_NS_column_row=values)
        if code == "4E82":
            assert values == [None, None]
            return result
        col, row = (int(round(x)) for x in values[0])
        height, width = image.tilelength, image.tilewidth
        across = (image.imagewidth + width - 1) // width
        idx = row // height * across + col // width
        offset, count = image.dataoffsets[idx], image.databytecounts[idx]
        assert idx == 375 and 0 < count < 2_000_000
        compressed, evidence = READ(public_url, count, span=(offset, offset + count - 1))
        data, _, _ = image.decode(compressed, idx)
        y, x = row % height, col % width
        core = data[0, y-35:y+36, x-35:x+36, 0]
        assert core.shape == (71, 71) and (core > 0).all()
        rows, cols = np.mgrid[row-35:row+36, col-35:col+36]
        locations = LinearNDInterpolator(ties[:, :2], ties[:, 3:5])(cols, rows)
        along, water = coordinates(locations[:, :, 0], locations[:, :, 1])
        assert np.isfinite(along).all()
        result.update(tile=evidence, tile_index=int(idx), bounded_core_shape=list(core.shape),
                      shape_statistics=measure(core, along, water))
        return result


def run():
    jobs = [(code, pol) for code in NAMES for pol in ("vv", "vh")]
    with ThreadPoolExecutor(max_workers=6) as pool:
        images = {f"{c}_{p}": pool.submit(asset, c, p) for c, p in jobs}
        products = {c: pool.submit(manifest, c) for c in NAMES}
        data = {k: future.result() for k, future in images.items()}
        lineage = {c: future.result() for c, future in products.items()}
    amount = sum(row["tile"]["bytes"] for row in data.values() if "tile" in row)
    assert amount < 8_000_000
    return dict(lineage=lineage, rasters=data, zones_along_and_water_m=ZONES, compressed_science_bytes=amount,
                input_used_ais=False, independently_measured_vessel_centers=0, formal_scored_area_km2=0)


if __name__ == "__main__":
    (HERE / "receipt.json").write_text(json.dumps(run(), indent=2, allow_nan=False)+"\n", encoding="utf-8")
