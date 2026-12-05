"""Bounded public catalogue and same-take VV review coverage for Norway 06685C."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import sys
from urllib.parse import urlparse
import zlib
from urllib3.exceptions import HTTPError

import numpy as np
import requests
from scipy.interpolate import LinearNDInterpolator
import shapely
from shapely.geometry import Polygon, shape
from shapely.ops import transform, unary_union
import tifffile

CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
EARTH = "https://earth-search.aws.element84.com/v1/search"
GRD = "https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2024/3/11/IW/DV/"
SLICES = (
    "S1A_IW_GRDH_1SDV_20240311T154321_20240311T154346_052936_06685C_0C98",
    "S1A_IW_GRDH_1SDV_20240311T154346_20240311T154411_052936_06685C_7FEE",
)
BURSTS = {30: "G2893285837-ASF", 33: "G2893286673-ASF"}
NEAR = "2024-03-11T15:40:41Z/2024-03-11T15:46:51Z"
DAY = "2024-03-11T00:00:00Z/2024-03-11T23:59:59Z"
CAP = 8_000_000
HEADER = 131_072
CELL = 250
MEASUREMENT = "measurement/iw-vv.tiff"


def read_json(url, params=None, cap=350_000):
    with requests.get(url, params=params, auth=lambda req: req, timeout=15, stream=True) as response:
        response.raise_for_status()
        body = response.raw.read(cap + 1, decode_content=True)
        if len(body) > cap:
            raise ValueError(f"Response cap exceeded for {url}")
        receipt = {
            "status": response.status_code, "bytes": len(body), "sha256": sha256(body).hexdigest(),
        }
        if "CMR-Hits" in response.headers:
            receipt["cmr_hits"] = int(response.headers["CMR-Hits"])
    return json.loads(body), receipt


def lookup_burst(entry):
    group, key = entry
    doc, proof = read_json(CMR, {"concept_id": key})
    hits = doc["items"]
    if len(hits) != 1 or hits[0]["meta"]["concept-id"] != key:
        raise ValueError("A requested group did not uniquely match official CMR metadata")
    geometry = hits[0]["umm"]["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]["GPolygons"][0]
    area = Polygon([(p["Longitude"], p["Latitude"]) for p in geometry["Boundary"]["Points"]])
    return group, (area, {"cmr_concept": key, **proof})


def stac_all(collection, bounds, date_range):
    url = EARTH
    params = {"collections": collection, "bbox": ",".join(str(v) for v in bounds),
              "datetime": date_range, "limit": 100}
    entries = {}
    receipts = []
    visited = set()
    for _ in range(6):
        if url in visited or urlparse(url).hostname != "earth-search.aws.element84.com":
            raise ValueError("Unexpected Earth Search pagination link")
        visited.add(url)
        doc, proof = read_json(url, params)
        receipts.append(proof)
        update = {entry["id"]: entry for entry in doc["features"]}
        entries.update(update)
        # A successor with no records is an explicit complete final page.
        next_link = next((x for x in doc["links"] if x["rel"] == "next"), None)
        if not next_link or not update:
            return list(entries.values()), receipts
        url, params = next_link["href"], None
    raise ValueError("Expected at most six pages for a fixed small target and day")


def optical_job(job):
    key, collection, dates, bounds, area, project = job
    found, receipts = stac_all(collection, bounds, dates)
    matched = []
    for row in found:
        overlap = shape(row["geometry"]).intersection(area)
        if overlap.area > 0:
            p = row["properties"]
            matched.append({
                "official_id": row["id"], "datetime": p["datetime"], "cloud_cover": p.get("eo:cloud_cover"),
                "nominal_overlap_km2": float(transform(project, overlap).area / 1e6),
            })
    return key, {"catalogue_rows": len(found), "target_overlap_rows": len(matched),
                 "nearby_items": sorted(matched, key=lambda row: row["datetime"]), "pages": receipts}


class Overview:
    def __init__(self, product):
        self.product = product
        self.url = GRD + product + "/" + MEASUREMENT
        self.etag = self.total = None
        self.receipts = []
        head = self.read(0, HEADER)
        self.levels = {}
        with tifffile.TiffFile(BytesIO(head)) as f:
            page = f.pages[0]
            assert f.byteorder == "<" and page.geotiff_tags["GeographicTypeGeoKey"] == 4326
            ties = np.reshape(page.tags["ModelTiepointTag"].value, (-1, 6))
            self.inverse = LinearNDInterpolator(ties[:, [3, 4]], ties[:, [0, 1]])
            for scale in (4, 8, 16):
                level = f.pages[int(np.log2(scale))]
                assert (level.shape[0] == (page.shape[0] + scale - 1) // scale
                        and level.shape[1] == (page.shape[1] + scale - 1) // scale)
                assert (level.is_tiled and level.dtype == np.dtype("uint16")
                        and level.predictor == 1 and level.compression in (8, 32946))
                self.levels[scale] = (level.shape, level.tilelength, level.tilewidth,
                                      level.dataoffsets, level.databytecounts)

    def read(self, start, count):
        spans = [(position, min(262_144, start + count - position))
                 for position in range(start, start + count, 262_144)]
        if len(spans) == 1:
            return self.read_interval(spans[0])
        with ThreadPoolExecutor(max_workers=4) as pool:
            return b"".join(pool.map(self.read_interval, spans))

    def read_interval(self, span):
        start, count = span
        alternate_url = self.url.replace(
            "sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/",
            "s3.eu-central-1.amazonaws.com/sentinel-s1-l1c/",
        )
        for url, trust_environment in ((self.url, True), (alternate_url, False), (self.url, False)):
            try:
                return self.request_interval(url, start, count, trust_environment)
            except (requests.RequestException, HTTPError):
                continue
        raise OSError(f"Could not complete interval {start}:{start + count} for {self.product}")

    def request_interval(self, url, start, count, trust_environment):
        stop = start + count - 1
        headers = {"Range": f"bytes={start}-{stop}", "Accept-Encoding": "identity"}
        if self.etag:
            headers["If-Match"] = self.etag
        with requests.Session() as session:
            session.trust_env = trust_environment
            with session.get(url, headers=headers, timeout=(8, 17), auth=lambda req: req,
                             stream=True, allow_redirects=False) as response:
                version = response.headers.get("ETag")
                cr = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                if (response.status_code != 206 or not cr or (int(cr[1]), int(cr[2])) != (start, stop)
                        or response.headers.get("Content-Length") != str(count) or not version
                        or (self.etag and self.etag != version) or (self.total and self.total != int(cr[3]))):
                    raise ValueError("Expected exact and stable versioned public GRD range")
                raw = response.raw.read(count, decode_content=False)
        if len(raw) != count:
            raise ValueError("Incomplete GRD range")
        self.etag, self.total = version, int(cr[3])
        self.receipts.append({"offset": start, "bytes": count, "sha256": sha256(raw).hexdigest()})
        return raw

    def plan(self, positions, scale):
        dimensions, height, width, offsets, sizes = self.levels[scale]
        base = self.inverse(positions)
        out = np.zeros((len(base), 3), dtype=np.int64)
        out[:, 2] = -1
        finite = np.flatnonzero(np.isfinite(base).all(axis=1))
        rows = np.floor(base[finite, 1] / scale).astype(np.int64)
        cols = np.floor(base[finite, 0] / scale).astype(np.int64)
        inside = (rows >= 0) & (cols >= 0) & (rows < dimensions[0]) & (cols < dimensions[1])
        rows, cols = rows[inside], cols[inside]
        stride = (dimensions[1] + width - 1) // width
        out[finite[inside], 0] = rows % height
        out[finite[inside], 1] = cols % width
        out[finite[inside], 2] = (rows // height) * stride + cols // width
        blocks = np.unique(out[:, 2])
        blocks = blocks[blocks >= 0]
        return out, blocks, sum(sizes[block] for block in blocks)

    def values(self, layout, blocks, scale):
        _, h, w, offsets, lengths = self.levels[scale]
        values = np.zeros(len(layout), dtype=np.uint16)
        for block in blocks:
            data = self.read(offsets[block], lengths[block])
            nbytes = 2 * h * w
            dec = zlib.decompressobj()
            raw = dec.decompress(data, nbytes + 1)
            if len(raw) != nbytes or not dec.eof or dec.unused_data:
                raise ValueError("Overview TIFF tile size or coding does not agree with its directory")
            select = layout[:, 2] == block
            tile = np.frombuffer(raw, dtype="<u2").reshape(h, w)
            values[select] = tile[layout[select, 0], layout[select, 1]]
        return values


def coverage_grid(cache, areas, epsg):
    known_ocean = json.loads((cache / "ocean.json").read_bytes())
    if len(known_ocean["features"]) != 1:
        raise ValueError("Expected the publicly indexed Natural Earth ocean layer")
    ocean = shape(known_ocean["features"][0]["geometry"])
    geographic = unary_union(list(areas.values()))
    ocean = ocean.intersection(geographic.envelope)
    plane = transform(epsg.transform, geographic)
    coast = transform(epsg.transform, ocean)
    x0, y0, x1, y1 = plane.bounds
    x, y = np.meshgrid(
        np.arange(np.floor(x0 / CELL) * CELL + CELL / 2, x1, CELL),
        np.arange(np.floor(y0 / CELL) * CELL + CELL / 2, y1, CELL),
    )
    x, y = x.ravel(), y.ravel()
    groups = {
        group: shapely.intersects_xy(transform(epsg.transform, geometry), x, y)
        for group, geometry in areas.items()
    }
    eligible = shapely.intersects_xy(coast, x, y) & np.logical_or.reduce(list(groups.values()))
    return x[eligible], y[eligible], {group: mask[eligible] for group, mask in groups.items()}


def main(cache):
    sys.path.append(str(cache / "deps"))
    from pyproj import Transformer
    forward = Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
    reverse = Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        pairs = dict(pool.map(lookup_burst, BURSTS.items()))
        areas = {group: values[0] for group, values in pairs.items()}
        target = unary_union(list(areas.values()))
        jobs = [
            (key, collection, dates, target.bounds, target, forward.transform)
            for key, collection, dates in (
                ("sentinel2_same_day", "sentinel-2-l2a", DAY),
                ("sentinel2_near_radar", "sentinel-2-l2a", NEAR),
                ("landsat_same_day", "landsat-c2-l2", DAY),
                ("landsat_near_radar", "landsat-c2-l2", NEAR),
                ("same_time_grd_control", "sentinel-1-grd", NEAR),
            )
        ]
        optical = dict(pool.map(optical_job, jobs))
        rasters = list(pool.map(Overview, SLICES))
    x, y, groups = coverage_grid(cache, areas, forward)
    lon, lat = reverse.transform(x, y)
    positions = np.column_stack((lon, lat))
    plans = {scale: [r.plan(positions, scale) for r in rasters] for scale in (4, 8, 16)}
    available = {
        scale: 2 * HEADER + sum(plan[2] for plan in values)
        for scale, values in plans.items()
    }
    scale = min(value for value, total in available.items() if total <= CAP)
    values = [
        raster.values(layout, blocks, scale)
        for raster, (layout, blocks, _) in zip(rasters, plans[scale])
    ]
    coverage = np.logical_or.reduce([v > 0 for v in values])
    return {
        "source_clock_window_utc": NEAR,
        "burst_metadata": {group: pair[1] for group, pair in pairs.items()},
        "independent_optical_public_catalogues": optical,
        "focused_raster_only_not_independent_labels": True,
        "tiff_transfer_cap_bytes": CAP,
        "planned_tiff_bytes_by_overview_scale": available,
        "selected_overview_scale": scale,
        "nominal_original_spacing_m_approx": 10,
        "survey_grid_spacing_m": CELL,
        "nominal_natural_earth_ocean_centers": len(x),
        "nominal_ocean_centers_with_direct_nonzero_VV": int(coverage.sum()),
        "nominal_ocean_centers_nonzero_in_both_VV": int(np.logical_and.reduce([v > 0 for v in values]).sum()),
        "nominal_group_centers": {
            group: {"in_chart_ocean": int(mask.sum()), "at_least_one_nonzero_VV": int((mask & coverage).sum())}
            for group, mask in groups.items()
        },
        "focused_measurements": [
            {
                "product": r.product, "source": r.url, "object_bytes": r.total,
                "source_etag": r.etag, "exact_ranges": sorted(r.receipts, key=lambda item: item["offset"]),
                "nonzero_reference_centers": int((v > 0).sum()),
            }
            for r, v in zip(rasters, values)
        ],
        "scored_whole_water_labels": None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(main(args.cache), indent=2, sort_keys=True) + "\n", encoding="utf-8")
