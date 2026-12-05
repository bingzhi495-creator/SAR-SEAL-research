"""Audit the producer's effective ellipsoid height for historical West SAFE grids."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import stat
import sys
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
import zlib

import numpy as np
import requests
from scipy.interpolate import CubicHermiteSpline, CubicSpline
import tifffile


HERE = Path(__file__).resolve().parent
PROJ = "https://cdn.proj.org/us_nga_egm08_25.tif"
C = 299792458.
PRODUCTS = {
    "20200824": "S1A_IW_SLC__1SDV_20200824T052155_20200824T052225_034044_03F3B6_EA99",
    "20200910": "S1A_IW_SLC__1SDV_20200910T053004_20200910T053034_034292_03FC65_1F7A",
}
FILES = ("datum.json",)
LAND_BUFFER_DEG = .01


def read_ordinary(path):
    for node in (path, *path.parents):
        if (node.name.casefold() in ("private", "frozen") or node.is_symlink()
                or getattr(node.stat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise ValueError("Use the documented ordinary SAFE metadata and land mask.")
    return path


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def dump(p, data):
    p.write_text(json.dumps(data, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                 newline="\n", encoding="utf8")


class Grid:
    def __init__(self):
        self.receipts, self.decoded = [], {}
        payload = self.byte_range(0, 16384)
        with tifffile.TiffFile(BytesIO(payload)) as src:
            page = src.pages[0]
            self.shape = tuple(page.shape)
            assert self.shape == (4321, 8640) and page.dtype == np.dtype("float32")
            assert page.predictor == 3 and page.compression == 8 and int(page.geotiff_tags["GTRasterTypeGeoKey"]) == 2
            self.dx, self.dy, _ = page.tags[33550].value
            ai, aj, _, self.left, self.top, _ = page.tags[33922].value
            assert ai == aj == 0 and self.dx == self.dy == 1/24
            self.tw, self.th = page.tilewidth, page.tilelength
            self.offsets, self.counts = page.dataoffsets, page.databytecounts
            self.tile_cols = (self.shape[1]+self.tw-1)//self.tw

    def byte_range(self, start, stop):
        with requests.get(PROJ, headers={"Range": f"bytes={start}-{stop-1}", "Accept-Encoding": "identity"},
                          auth=lambda req: req, timeout=(8, 16), stream=True) as r:
            field = r.headers.get("Content-Range", "")
            if r.status_code != 206 or not re.fullmatch(fr"bytes {start}-{stop-1}/80585622", field):
                raise ValueError("Expected only the stated EGM2008 byte range")
            payload = r.raw.read(stop-start+1)
        if len(payload) != stop-start:
            raise ValueError("Geoid grid byte range truncated")
        self.receipts.append(dict(interval=field, bytes=len(payload), sha256=sha256(payload).hexdigest()))
        return payload

    def integer(self, row, col):
        tile = int(row//self.th*self.tile_cols+col//self.tw)
        if tile not in self.decoded:
            pos, count = self.offsets[tile], self.counts[tile]
            compressed = self.byte_range(pos, pos+count)
            coded = np.frombuffer(zlib.decompress(compressed), dtype=np.uint8).reshape(self.th, self.tw*4)
            lifted = np.cumsum(coded, dtype=np.uint8, axis=1).reshape(self.th, 4, self.tw).swapaxes(1, 2)
            values = np.ascontiguousarray(lifted).view(">f4").reshape(self.th, self.tw)
            if not np.isfinite(values).all() or np.max(abs(values)) > 120.:
                raise ValueError("Invalid grid decoding")
            self.decoded[tile] = values
        return float(self.decoded[tile][int(row % self.th), int(col % self.tw)])

    def eval(self, lon, lat):
        results = []
        for x, y in zip((lon-self.left)/self.dx, (self.top-lat)/self.dy, strict=True):
            i, j = int(x), int(y)
            assert 0 <= i < self.shape[1]-1 and 0 <= j < self.shape[0]-1
            variants = np.array([[self.integer(j, i), self.integer(j, i+1)],
                                 [self.integer(j+1, i), self.integer(j+1, i+1)]])
            results.append([1-y+j,y-j]@variants@[1-x+i,x-i])
        return np.asarray(results)


def timestamp(text):
    return datetime.fromisoformat(text.rstrip("Z")).replace(tzinfo=timezone.utc).timestamp()


def shape_ecef(lon, lat):
    lon, lat = np.deg2rad(lon), np.deg2rad(lat)
    a = 6378137.
    f = 1/298.257223563
    e2 = f * (2-f)
    cos_lat, sin_lat = np.cos(lat), np.sin(lat)
    cs, sn = np.cos(lon), np.sin(lon)
    normal = np.column_stack((cos_lat*cs, cos_lat*sn, sin_lat))
    distance = a / np.sqrt(1-e2*sin_lat**2)
    xyz = distance[:, None]*normal*np.array([1., 1., 1.-e2])
    return xyz, normal


def ellipsoid_height(sat, point, n, measured):
    z = sat - point
    d = np.einsum("ij,ij->i", z, n)
    norm2 = np.einsum("ij,ij->i", z, z)
    discriminant = d**2 - norm2 + measured**2
    if (discriminant <= 0.).any():
        raise ValueError("Range does not intersect the local WGS84 ellipsoidal normal")
    return (norm2 - measured**2)/(d+np.sqrt(discriminant))


def check():
    s = np.array([[7000000., -200000., 50000.]])
    xyz, normal = shape_ecef(np.zeros(1), np.zeros(1))
    p = xyz + 29.2*normal
    h = ellipsoid_height(s, xyz, normal, np.linalg.norm(s-p, axis=1))
    np.testing.assert_allclose(h, [29.2], atol=5e-10)
    np.testing.assert_allclose(xyz, [[6378137., 0., 0.]])


def five(x):
    return np.quantile(x, [0, .25, .5, .75, 1]).tolist()


def rms(x):
    return float(np.sqrt(np.mean(x**2)))


def evaluate(path, geoid, land):
    root = ET.parse(read_ordinary(path)).getroot()
    orbits = root.findall(".//orbitList/orbit")
    time = np.asarray([timestamp(n.findtext("time")) for n in orbits])
    pos = np.asarray([[float(n.findtext(f"position/{field}")) for field in "xyz"] for n in orbits])
    vel = np.asarray([[float(n.findtext(f"velocity/{field}")) for field in "xyz"] for n in orbits])
    assert len(time) >= 8 and np.all(np.diff(time) > 0)
    points = root.findall(".//geolocationGridPoint")
    az = np.array([timestamp(p.findtext("azimuthTime")) for p in points])
    lon, lat, heights, tau, inc = [
        np.array([float(p.findtext(name)) for p in points])
        for name in ("longitude", "latitude", "height", "slantRangeTime", "incidenceAngle")
    ]
    valid = (az >= time[0]) & (az <= time[-1])
    offshore = ~land(lon, lat)
    keep = offshore & valid
    if not keep.any():
        return dict(tie_points=len(points), water_buffered_tie_points=0,
                    excluded_outside_orbit_support=int((~valid).sum()),
                    annotated_height_m=None, equivalent_ellipsoidal_height_m=None, ref_models={},
                    annotation_sha256=digest(path))
    orbit = CubicHermiteSpline(time-time[0], pos, vel, extrapolate=False)
    spline = CubicSpline(time-time[0], pos, extrapolate=False)
    sat = orbit(az[keep]-time[0])
    speed = orbit(az[keep]-time[0], 1)
    xyz, normal = shape_ecef(lon[keep], lat[keep])
    measured = .5*C*tau[keep]
    height = ellipsoid_height(sat, xyz, normal, measured)
    height_plain_spline = ellipsoid_height(spline(az[keep]-time[0]), xyz, normal, measured)
    closure = np.linalg.norm(sat-xyz-height[:, None]*normal, axis=1) - measured
    assert np.max(abs(closure)) < 1e-8
    N = geoid.eval(lon[keep], lat[keep])
    coordinate = np.column_stack((heights[keep], heights[keep]+N, N))
    columns = ("annotated_h_as_ellipsoid", "annotated_H_plus_geoid", "geoid_only")
    variations = {}
    spacing = float(root.findtext(".//rangePixelSpacing"))
    for key, h in zip(columns, coordinate.T, strict=True):
        line = sat-xyz-h[:, None]*normal
        distance = np.linalg.norm(line, axis=1)
        radial = np.einsum("ij,ij->i", line, speed) / distance
        variations[key] = dict(
            signed_ellipsoid_height_delta_m=five(height-h),
            signed_slant_error_m=five(distance-measured), abs_slant_error_rms_m=rms(distance-measured),
            signed_radial_velocity_mps=five(radial), signed_slant_error_samples=five((distance-measured)/spacing))
    return dict(
        tie_points=len(points), excluded_outside_orbit_support=int((~valid).sum()),
        water_buffered_tie_points=int(keep.sum()), annotated_height_m=five(heights[keep]),
        annotated_height_exactly_zero=int((heights[keep] == 0).sum()), geoid_undulation_m=five(N),
        equivalent_ellipsoidal_height_m=five(height), incidence_deg=five(inc[keep]),
        orbit_frame_labels=sorted({n.findtext("frame","") for n in orbits}), orbit_state_count=len(orbits),
        range_spacing_m=spacing, range_inversion_closure_max_abs_m=float(np.max(abs(closure))),
        alternative_orbit_spline_height_max_abs_delta_m=float(np.max(abs(height-height_plain_spline))),
        ref_models=variations, annotation_sha256=digest(path))


def run(project, output):
    check()
    sys.path.insert(0, str(project/"tools_local"))
    import shapefile
    from shapely import contains_xy, prepare, union_all
    from shapely.geometry import shape

    land_asset = read_ordinary(project/"geometry_local/ne_10m_land.zip")
    with shapefile.Reader(str(land_asset)) as f:
        parts = [shape(s.__geo_interface__) for s in f.shapes()
                 if s.bbox[2] >= -2 and s.bbox[0] <= 13 and s.bbox[3] >= -1 and s.bbox[1] <= 10]
    sea_filter = union_all(parts).buffer(LAND_BUFFER_DEG)
    prepare(sea_filter)

    def land(lon, lat):
        assert ((lon >= -1.) & (lon <= 12.) & (lat >= 0.) & (lat <= 9.)).all()
        return contains_xy(sea_filter, lon, lat)

    geoid = Grid()
    grouped = {}
    for day, product in PRODUCTS.items():
        grouped[day] = {}
        for beam in (1, 2, 3):
            path = project/"engineering_local/safe_annotations"/product/f"IW{beam}.xml"
            values = evaluate(path, geoid, land)
            grouped[day][f"IW{beam}"] = values
            print(day, beam, values["water_buffered_tie_points"], values["annotated_height_m"],
                  values["equivalent_ellipsoidal_height_m"],
                  {k: v["abs_slant_error_rms_m"] for k, v in values["ref_models"].items()}, flush=True)
    dump(output/"datum.json", dict(
        before_any_object_reference_or_waveform=True, protocol_sha256=digest(HERE/"PROTOCOL_ZH.md"),
        land_source_sha256=digest(land_asset), land_buffer_degrees=LAND_BUFFER_DEG,
        group=grouped, ecef_units_m=True, sampled_public_grid=dict(url=PROJ, blocks=geoid.receipts),
        formal_confirmation_scored=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify and (HERE/"datum.json").exists():
        raise FileExistsError("Keep the original metadata and geoid lock.")
    with TemporaryDirectory(prefix="safe_datum_", dir=HERE) as p:
        path = Path(p)
        run(args.project, path)
        receipt = path/"datum.json"
        if args.verify:
            if receipt.read_bytes() != (HERE/receipt.name).read_bytes():
                raise ValueError("Independent metadata and geoid reads differed")
            dump(HERE/"datum_verification.json", dict(byte_exact=digest(receipt), formal_confirmation_scored=False))
        else:
            receipt.replace(HERE/receipt.name)
