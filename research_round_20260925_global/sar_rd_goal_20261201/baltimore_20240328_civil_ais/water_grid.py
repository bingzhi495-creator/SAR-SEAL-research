"""Reconstruct the common Baltimore water grid from public metadata, without waveforms."""
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from pyproj import Transformer
import requests
from scipy import ndimage
import shapefile
import shapely
from shapely.geometry import shape
from shapely.ops import unary_union

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "public_motion_rd_transfer"), str(HERE.parent / "phase_history_rd")]
from sample import metadata

# Do not import the neighboring module under this study's measure.py name.
import runpy
transform = runpy.run_path(str(HERE.parent / "public_motion_rd_transfer" / "measure.py"))

WATER = "https://www2.census.gov/geo/tiger/TIGER2024/AREAWATER/"
ATTACHMENT = 4


def county_water(item):
    county, source = item
    base = f"tl_2024_{county}_areawater"
    size = source["archive_bytes"]
    ranged = {"Range": f"bytes=0-{size-1}", "Accept-Encoding": "identity"}
    routes = (({}, {}), (ranged, {"download": "1"}), (ranged, {}))
    for headers, query in routes:
        try:
            with requests.get(WATER + base + ".zip", headers=headers, params=query, auth=lambda request: request,
                              stream=True, timeout=(6, 12)) as reply:
                if reply.status_code not in (200,206):
                    continue
                data = reply.raw.read(size + 1)
                if len(data) == size and data[:4] == b"PK\x03\x04":
                    break
        except (requests.RequestException, OSError):
            continue
    else:
        raise ValueError("Official water archive could not be retrieved within its known byte bounds")
    with ZipFile(BytesIO(data)) as archive:
        assert archive.testzip() is None
        assert any(s in archive.read(base + ".prj") for s in (b"NAD_1983", b"North_American_1983"))
        reader = shapefile.Reader(shp=BytesIO(archive.read(base + ".shp")), shx=BytesIO(archive.read(base + ".shx")))
        parts = [shapely.make_valid(shape(item.__geo_interface__)) for item in reader.iterShapes()]
    return county, len(data), parts


def mapped_water(expected):
    polygons, counts = [], {}
    with ThreadPoolExecutor(3) as workers:
        layers = list(workers.map(county_water, expected.items()))
    for county, size, parts in layers:
        polygons.extend(parts)
        counts[county] = {"archive_bytes": size, "water_polygons": len(parts)}
    water = unary_union(polygons)
    assert water.is_valid
    shapely.prepare(water)
    return water, counts


def shift(array, axis):
    other = np.roll(array, ATTACHMENT, axis=axis)
    if axis == 0:
        other[:ATTACHMENT] = False
    else:
        other[:, :ATTACHMENT] = False
    return other


class WaterCells:
    def __init__(self, outline, grid, x, y):
        self.outline = outline
        self.grid = grid
        self.x, self.y = x, y
        self.forward = Transformer.from_crs(4326, 4978, always_xy=True)

    def covers(self, point):
        if not self.outline.covers(point):
            return False
        xyz = np.asarray(self.forward.transform(point.x, point.y, 0.))
        x, y = self.x @ xyz, self.y @ xyz
        i = round((x - self.grid[0]) / 24)
        j = round((y - self.grid[1]) / 24)
        return 0 <= i < self.grid[2].shape[1] and 0 <= j < self.grid[2].shape[0] and bool(self.grid[2][j, i])


def reconstruct(specification, radar, common):
    data = transform["MemoryPhaseFile"](specification["sensors"][0]["CPHD"])
    try:
        _, xml, _, _, _ = metadata(data)
    finally:
        data.close()
    assert data.etag == radar["sensors"][0]["etag"]
    xyz, axes, plane = transform["geometry"](xml)
    loc = np.moveaxis(xyz,-1,0)
    wgs84 = Transformer.from_crs(4978,4326,always_xy=True)
    lon,lat,_ = wgs84.transform(*loc)
    offered = plane & shapely.intersects_xy(common,lon,lat)
    nad83 = Transformer.from_crs(4978,4269,always_xy=True)
    wlon,wlat,_ = nad83.transform(*loc)
    water, sources = mapped_water(radar["water_mask_sources"])
    active = offered & shapely.intersects_xy(water,wlon,wlat)
    assert sources == radar["water_mask_sources"]
    assert int(active.sum()) == radar["nominal_water_cells"] == radar["common_signal_water_cells"]
    bin_counts = active.astype(np.int32)
    ring = ndimage.convolve(bin_counts, np.ones((13, 13), np.int32), mode="constant") - ndimage.convolve(
        bin_counts, np.ones((5, 5), np.int32), mode="constant")
    allowed = active & (ring >= 36)
    comparable = allowed & ndimage.binary_erosion(active)
    comparable &= shift(allowed, 0) & shift(allowed, 1)
    pure_geometry_upper = int(comparable.sum())
    assert pure_geometry_upper >= radar["jointly_comparable_cells"]
    first = xyz[0,0] @ axes.T
    grid = WaterCells(common, (first[0], first[1], comparable), axes[0], axes[1])
    receipt = dict(census_water_source=sources, public_cphd_xml_header_bytes=data.total_read,
                   common_nominal_and_verified_positive_cells=int(active.sum()),
                   reconstructed_geometry_upper_bound_cells=pure_geometry_upper,
                   original_measured_comparable_cells=radar["jointly_comparable_cells"],
                   exact_grid_recovered=pure_geometry_upper == radar["jointly_comparable_cells"],
                   new_radar_signal_bytes=0)
    return grid, receipt
