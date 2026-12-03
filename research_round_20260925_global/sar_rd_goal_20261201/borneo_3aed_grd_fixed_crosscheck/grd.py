"""Check preselected chart points against two same-take public Sentinel-1 GRD slices."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import sys
import zlib

import numpy as np
import requests
import shapely
from pyproj import Transformer
from scipy.interpolate import LinearNDInterpolator
from shapely.geometry import Point, box, shape
from shapely.ops import transform, unary_union
import tifffile

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "borneo_3aed_fixed_calibrated_pattern"))
import pattern as prior

POLARIZATIONS = ("vv", "vh")
TILE_CAP = 12_000_000
HEADER_BYTES = 262_144
PEAK_M = 60.
RING_IN_M = 100.
RING_OUT_M = 240.
CONTROL_M = 500.
WINDOW_PX = 34
MIN_CONTROLS = 3
VALID_FRACTION = .95
TO_UTM = Transformer.from_crs("EPSG:4326", "EPSG:32650", always_xy=True)


def digest(data):
    return sha256(data).hexdigest()


class Raster:
    """Read the TIFF directory, then only the native blocks on the locked plan."""
    def __init__(self, url):
        self.url = url
        self.total = None
        self.etag = None
        self.cache = {}
        self.hashes = {}
        header = self.get_range(0, HEADER_BYTES)
        self.header_digest = digest(header)
        with tifffile.TiffFile(BytesIO(header)) as tiff:
            page = tiff.pages[0]
            if (tiff.byteorder != "<" or page.dtype != np.dtype("uint16") or page.predictor != 1
                    or page.compression not in (8, 32946) or page.tilewidth != 1024 or page.tilelength != 1024):
                raise ValueError("Unsupported native GRD layout")
            assert page.tags["GDAL_NODATA"].value == "0"
            assert page.geotiff_tags.get("GeographicTypeGeoKey") == 4326
            self.height, self.width = page.shape
            self.size = page.tilewidth
            self.offsets = page.dataoffsets
            self.lengths = page.databytecounts
            self.ties = np.asarray(page.tags["ModelTiepointTag"].value).reshape(-1, 6)
        self.across = (self.width + self.size - 1) // self.size
        self.down = (self.height + self.size - 1) // self.size
        assert len(self.offsets) == len(self.lengths) == self.across * self.down

    def get_range(self, start, length):
        last = start + length - 1
        assert start >= 0 and length > 0 and (self.total is None or last < self.total)
        headers = {"Range": f"bytes={start}-{last}", "Accept-Encoding": "identity"}
        if self.etag:
            headers["If-Match"] = self.etag
        with requests.Session() as session:
            session.trust_env = False
            with session.get(self.url, headers=headers, stream=True, allow_redirects=False, timeout=(7, 16)) as response:
                m = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                etag = response.headers.get("ETag")
                if (response.status_code != 206 or m is None or (int(m[1]), int(m[2])) != (start, last)
                        or response.headers.get("Content-Length") != str(length) or not etag):
                    raise OSError("Exact public COG range was not returned")
                total = int(m[3])
                if (self.total is not None and total != self.total) or (self.etag is not None and etag != self.etag):
                    raise ValueError("Public COG object version changed")
                data = response.raw.read(length)
        if len(data) != length:
            raise OSError("Public COG interval was incomplete")
        self.total = total
        self.etag = etag
        return data

    def blocks(self, rows, cols):
        return (rows // self.size) * self.across + cols // self.size

    def decode(self, number):
        offset, size = self.offsets[number], self.lengths[number]
        compressed = self.get_range(offset, size)
        uncompress = zlib.decompressobj()
        length = 2 * self.size**2
        data = uncompress.decompress(compressed, length + 1)
        if not uncompress.eof or uncompress.unused_data or len(data) != length:
            raise ValueError("COG block did not decode to its native dimensions")
        self.hashes[number] = digest(compressed)
        self.cache[number] = np.frombuffer(data, "<u2").reshape((self.size, self.size))

    def values(self, rows, cols):
        ids = self.blocks(rows, cols)
        values = np.empty(len(ids), dtype=np.uint16)
        for bid in np.unique(ids):
            take = ids == bid
            values[take] = self.cache[int(bid)][rows[take] % self.size, cols[take] % self.size]
        return values

    def receipt(self, blocks):
        return {"url": self.url, "asset_bytes": self.total, "etag": self.etag,
                "size_height_width": [self.height, self.width], "header_bytes": HEADER_BYTES,
                "header_sha256": self.header_digest, "locked_tile_count": len(blocks),
                "tile_bytes": sum(self.lengths[k] for k in blocks)}


def utm(lonlat):
    return np.column_stack(TO_UTM.transform(lonlat[:, 0], lonlat[:, 1]))


def geolocation(raster, ocean):
    pix = raster.ties[:, :2]
    positions = utm(raster.ties[:, 3:5])
    xs = np.unique(pix[:, 0])
    ys = np.unique(pix[:, 1])
    xi = np.searchsorted(xs, pix[:, 0])
    yi = np.searchsorted(ys, pix[:, 1])
    assert len(pix) == len(xs)*len(ys) and len(xs) >= 10 and len(ys) >= 5
    hold = (xi > 0) & (xi < len(xs)-1) & (yi > 0) & (yi < len(ys)-1) & ((xi + yi) % 4 == 0)
    model = LinearNDInterpolator(pix[~hold], positions[~hold], rescale=True)
    full_delta = np.linalg.norm(model(pix[hold]) - positions[hold], axis=1)
    marine = (shapely.covers(ocean, shapely.points(raster.ties[:, 3:5]))
              & (np.abs(raster.ties[:, 5]) <= 2.))
    marine_hold = hold & marine
    marine_fit = ~hold & marine
    model = LinearNDInterpolator(pix[marine_fit], positions[marine_fit], rescale=True)
    delta = np.linalg.norm(model(pix[marine_hold]) - positions[marine_hold], axis=1)
    if len(delta) < 8 or not np.isfinite(delta).all() or np.quantile(delta, .95) >= PEAK_M:
        raise ValueError("Held geolocation error is too large for the fixed search radius")
    return (LinearNDInterpolator(positions[marine], pix[marine], rescale=True),
            LinearNDInterpolator(pix[marine], positions[marine], rescale=True),
            {"full_image_tie_points": len(pix), "marine_tie_points": int(marine.sum()),
             "full_image_withheld_interior_n": int(hold.sum()),
             "full_image_withheld_error_median_p95_max_m": np.quantile(full_delta,[.5,.95,1.]).tolist(),
             "marine_withheld_interior_n": int(marine_hold.sum()),
             "withheld_error_median_p95_max_m": np.quantile(delta,[.5,.95,1.]).tolist()})


def water_shape(ocean, positions):
    lon, lat = positions.T
    clip = box(lon.min()-.06, lat.min()-.06, lon.max()+.06, lat.max()+.06)
    features = (shape(f["geometry"]) for f in ocean["features"])
    return unary_union([p.intersection(clip) for p in features if p.intersects(clip)])


def search_centres(chart, ocean):
    projected = utm(chart)
    water = transform(TO_UTM.transform, water_shape(ocean, chart)).buffer(-RING_OUT_M)
    angle = np.arange(8) * np.pi / 4
    shifts = CONTROL_M * np.column_stack((np.cos(angle), np.sin(angle)))
    centers = []
    for center in projected:
        test = center + shifts
        guard = np.linalg.norm(test[:, None] - projected[None], axis=2).min(axis=1) > RING_OUT_M
        accepted = guard & shapely.covers(water, shapely.points(test))
        centers.append(np.vstack((center, test[accepted])))
    return centers


def patch(raster, projection, xy):
    to_pixel, to_map, _ = projection
    pixel = to_pixel(np.array([xy]))[0]
    if not np.isfinite(pixel).all():
        return None
    col, row = np.rint(pixel).astype(int)
    if min(row, col, raster.height-1-row, raster.width-1-col) < WINDOW_PX:
        return None
    xs, ys = np.meshgrid(np.arange(col-WINDOW_PX, col+WINDOW_PX+1),
                         np.arange(row-WINDOW_PX, row+WINDOW_PX+1))
    rows, cols = ys.ravel(), xs.ravel()
    ground = to_map(np.column_stack((cols, rows)))
    if not np.isfinite(ground).all():
        return None
    radial = np.linalg.norm(ground - xy[None], axis=1)
    if np.min(radial[np.r_[np.ones(xs.shape[1], dtype=bool),
                       np.tile(np.r_[True, np.zeros(xs.shape[1]-2, dtype=bool), True], xs.shape[0]-2),
                       np.ones(xs.shape[1], dtype=bool)]]) <= RING_OUT_M:
        return None
    peak = radial <= PEAK_M
    ring = (radial >= RING_IN_M) & (radial <= RING_OUT_M)
    take = peak | ring
    if peak.sum() < 20 or ring.sum() < 100:
        return None
    return rows[take], cols[take], ground[take], peak[take]


def score_patch(raster, region):
    rows, cols, xy, peak = region
    data = raster.values(rows, cols)
    valid = data > 0
    if min(valid[peak].mean(), valid[~peak].mean()) < VALID_FRACTION:
        return None
    central = np.where(peak & valid, data, 0)
    idx = int(np.argmax(central))
    ring = float(np.median(data[~peak & valid]))
    return float(20 * np.log10(float(data[idx]) / ring)), xy[idx]


def make_plan(rasters, projections, centers):
    plans = {}
    for key, raster in rasters.items():
        rows = [[patch(raster, projections[key], point) for point in site] for site in centers]
        plans[key] = rows
    selected = {key: set() for key in rasters}
    for pi in range(len(prior.SLICES)):
        keys = [(pi, pol) for pol in POLARIZATIONS]
        for k, site in enumerate(centers):
            candidates = [j for j in range(1, len(site)) if all(plans[key][k][j] is not None for key in keys)]
            if len(candidates) < MIN_CONTROLS or not all(plans[key][k][0] is not None for key in keys):
                for key in keys:
                    plans[key][k] = None
                continue
            keep = [0, *candidates]
            for key in keys:
                regions = [plans[key][k][j] for j in keep]
                plans[key][k] = list(zip(keep, regions, strict=True))
                for x in regions:
                    selected[key].update(map(int, rasters[key].blocks(x[0], x[1])))
    return plans, selected


def evaluate(rasters, plans):
    by_scene = {}
    duplicates = set()
    accepted = {}
    for i, scene in enumerate(prior.SLICES):
        metrics = {pol: [] for pol in POLARIZATIONS}
        offsets = []
        supported = set()
        used = 0
        for j, points in enumerate(plans[(i, POLARIZATIONS[0])]):
            if not points:
                continue
            items = {pol: {k: score_patch(rasters[(i, pol)], p) for k, p in plans[(i, pol)][j]}
                     for pol in POLARIZATIONS}
            ids = [k for k in items["vv"] if k and all(items[p][k] is not None for p in POLARIZATIONS)]
            if len(ids) < MIN_CONTROLS or any(items[pol][0] is None for pol in POLARIZATIONS):
                continue
            supported.add(j)
            if j in accepted:
                duplicates.add(j)
                continue
            used += len(ids)
            entry = {}
            for pol in POLARIZATIONS:
                val, peak = items[pol][0]
                matched = [items[pol][k][0] for k in ids]
                entry[pol] = (val, val-float(np.median(matched)), val-max(matched))
                metrics[pol].append(entry[pol])
            displacement = float(np.linalg.norm(items["vv"][0][1] - items["vh"][0][1]))
            offsets.append(displacement)
            accepted[j] = (entry, displacement)
        by_scene[scene] = {"supported_common_sites": len(supported), "controls_on_sites_added": used,
                           "unique_sites_added": len(offsets), "peak_separation_m": summary(offsets),
                           "channels": {p: stats(it) for p, it in metrics.items()}}
    pairs = list(accepted.values())
    return {"by_scene_using_first_support": by_scene, "duplicate_sites_with_common_support": len(duplicates),
            "unique_sites": len(pairs), "cross_pol_peak_separation_m": summary([a[1] for a in pairs]),
            "channels": {p: stats([a[0][p] for a in pairs]) for p in POLARIZATIONS}}


def summary(x):
    return np.quantile(x, [0.,.5,1.]).tolist() if len(x) else None


def stats(values):
    d = np.asarray(values).reshape(-1, 3)
    return {"peak_ring_ratio_db_min_median_max": summary(d[:,0]),
            "facility_above_median_control": int(np.count_nonzero(d[:,1] > 0)),
            "facility_above_maximum_control": int(np.count_nonzero(d[:,2] > 0)),
            "difference_db_vs_median_control_min_median_max": summary(d[:,1]),
            "difference_db_vs_max_control_min_median_max": summary(d[:,2])}


def write(path, result):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, allow_nan=False, sort_keys=True, indent=2)
        stream.write("\n")


def run(ocean, lock_file):
    points, chart_record = prior.controls.chart()
    ocean_bytes = ocean.read_bytes()
    water = json.loads(ocean_bytes)
    centers = search_centres(points, water)
    with ThreadPoolExecutor(4) as pool:
        manifest_task = pool.submit(prior.source_manifests)
        tasks = {(i, pol): pool.submit(Raster, f"{prior.GRD}{name}/measurement/iw-{pol}.tiff")
                 for i, name in enumerate(prior.SLICES) for pol in POLARIZATIONS}
        manifests = manifest_task.result()
        rasters = {k: job.result() for k, job in tasks.items()}
    basin = water_shape(water, np.vstack([r.ties[:, 3:5] for r in rasters.values()]))
    projections = {k: geolocation(r, basin) for k, r in rasters.items()}
    plans, selected = make_plan(rasters, projections, centers)
    planned = sum(sum(r.lengths[k] for k in selected[key]) for key, r in rasters.items())
    if not 0 < planned <= TILE_CAP:
        raise ValueError(f"Fixed native compressed tile budget not met: {planned}")
    locks = {f"{prior.SLICES[i]}_{pol}": rasters[(i,pol)].receipt(selected[(i,pol)]) |
             {"geolocation": projections[(i,pol)][2]} for i in range(len(prior.SLICES)) for pol in POLARIZATIONS}
    lock = {"manifests": manifests, "ocean_sha256": digest(ocean_bytes),
            "chart_transport": chart_record, "planned_native_bytes": int(planned), "native_cap_bytes": TILE_CAP,
            "all_site_control_counts_before_raster": sum(len(v) - 1 for v in centers),
            "sites_by_two_pol_geometric_plan_counts": [sum(row is not None for row in plans[(i,"vv")])
                                                       for i in range(len(prior.SLICES))],
            "calculation_source_sha256": digest(Path(__file__).read_bytes()),
            "protocol_sha256": digest((HERE / "PROTOCOL_ZH.md").read_bytes()),
            "geometry_addendum_sha256": digest((HERE / "GEOMETRY_ADDENDUM_ZH.md").read_bytes()),
            "assets": locks}
    write(lock_file, lock)
    print(f"Locked {planned} native bytes and geometry before any intensity block read", flush=True)
    with ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(r.decode,tile) for key,r in rasters.items() for tile in sorted(selected[key])]
        for job in jobs:
            job.result()
    values = evaluate(rasters,plans)
    return {"lock_sha256": digest(lock_file.read_bytes()), "native_blocks_bytes": planned,
            "tile_sha256_by_image_and_pol_in_read_plan_order": {f"{prior.SLICES[i]}_{pol}": [r.hashes[k] for k in sorted(r.hashes)]
                                      for (i,pol),r in rasters.items()},
            "values": values, "image_and_coordinates_saved": False, "formal_confirmation_scored": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ocean", type=Path)
    parser.add_argument("lock", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.lock.exists() or args.output.exists():
        raise FileExistsError("Choose new aggregate output files for the read plan and result")
    output = run(args.ocean, args.lock)
    write(args.output, output)
    print(json.dumps(output["values"], ensure_ascii=False), flush=True)
