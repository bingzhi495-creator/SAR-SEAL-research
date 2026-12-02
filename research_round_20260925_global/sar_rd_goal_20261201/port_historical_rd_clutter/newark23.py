"""Reconstruct the historical 23 January Newark reference from ordinary public inputs."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile
import json
import os
import stat
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import convolve
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from shapely import make_valid, segmentize
from shapely.geometry import Point, Polygon, shape
from shapely.ops import transform, unary_union


COUNTIES = ("34013", "34017", "34039", "36085")
CHANNELS = ("mmsi", "longitude", "latitude", "base_date_time", "vessel_type")
RULES = ("bracket30", "bracket60", "bracket120", "direct_whole_aperture", "direct_short_aperture")
GATES = (20, 50, 120)
STUDY = Path(os.environ.get("SAR_RD_RESEARCH_ROOT", "E:/SAR/seal/research_notes/sar_rd_goal_20261201"))


def ordinary(path):
    for item in (path, *path.parents):
        if (item.name.lower() == "private" or item.is_symlink() or
                getattr(item.stat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise ValueError(f"Expected an ordinary public input: {item}")
    return path


def metadata(path):
    return json.loads(ordinary(path).read_bytes())


def xml_bytes(data):
    root = ElementTree.fromstring(data)
    for node in root.iter():
        node.tag = node.tag.rsplit("}", 1)[-1]
    return root


def corners(root, section):
    points = root.find(section)
    geometry = Polygon([(float(node.findtext("Lon")), float(node.findtext("Lat"))) for node in points])
    assert geometry.is_valid and geometry.area > 0
    return geometry


def common_acquisition(data, radar):
    folder = data / "newark_january_search/cphd_ranges"
    record = metadata(folder / "object.json")
    assert record["url"] == radar["CPHD"]
    assert radar["equal_core_name_and_start"] and radar["intersection_fraction_of_smaller_product"] == 1
    assert radar["area_km2"]["intersection"] == radar["area_km2"]["cphd"]
    path = ordinary(folder / "1024_20366.bin")
    assert path.stat().st_size == 20366
    raw = xml_bytes(path.read_bytes())
    assert raw.findtext("Global/Timeline/CollectionStart") == radar["start_utc"]
    return corners(raw, "SceneCoordinates/ImageAreaCornerPoints")


def albers(lon, lat):
    """NAD83 / Conus Albers, the CRS used by the original TIGER intersection."""
    a = 6378137.
    e2 = 0.006694380022900787
    eccentricity = np.sqrt(e2)

    def q(phi):
        s = np.sin(phi)
        return (1 - e2) * (s / (1 - e2*s*s) + np.arctanh(eccentricity*s) / eccentricity)

    phi1, phi2, phi0, lon0 = np.deg2rad([29.5, 45.5, 23., -96.])
    m1, m2 = (np.cos(s)**2 / (1 - e2*np.sin(s)**2) for s in (phi1, phi2))
    n = (m1 - m2) / (q(phi2) - q(phi1))
    c = m1 + n*q(phi1)
    rho0 = a*np.sqrt(c - n*q(phi0))/n
    rho = a*np.sqrt(c - n*q(np.deg2rad(lat)))/n
    theta = n*(np.deg2rad(lon) - lon0)
    return rho*np.sin(theta), rho0-rho*np.cos(theta)


def tiger_water(data, common, census):
    try:
        import shapefile
    except ImportError:
        sys.path.insert(0, str(ordinary(STUDY / "tools_local/shapefile.py").parent))
        import shapefile
    extent = transform(albers, segmentize(common, .0001))
    polygons = []
    for code in COUNTIES:
        name = f"tl_2024_{code}_areawater"
        path = ordinary(data / "newark_phase_history" / f"{name}.zip")
        assert path.stat().st_size == census[code]["archive_bytes"]
        with ZipFile(path) as zipped:
            assert zipped.testzip() is None
            assert b"D_North_American_1983" in zipped.read(name + ".prj")
            with shapefile.Reader(shp=BytesIO(zipped.read(name + ".shp")),
                                  shx=BytesIO(zipped.read(name + ".shx"))) as reader:
                for record in reader.iterShapes(bbox=common.bounds):
                    current = make_valid(shape(record.__geo_interface__))
                    if current.intersects(common):
                        polygons.append(transform(albers, current).intersection(extent))
    result = unary_union(polygons)
    assert 0 < result.area < extent.area
    return result


def cartesian_to_geodetic(xyz):
    """WGS84 latitude and longitude for the cached Earth-centred chart corners."""
    x, y, z = np.moveaxis(xyz, -1, 0)
    a, f = 6378137., 1 / 298.257223563
    b = a * (1 - f)
    e2 = f * (2 - f)
    axis = np.hypot(x, y)
    theta = np.arctan2(a * z, b * axis)
    lat = np.arctan2(z + (a*a - b*b)/(b*b) * b * np.sin(theta)**3,
                     axis - e2 * a * np.cos(theta)**3)
    return np.rad2deg(np.stack((np.arctan2(y, x), lat), axis=-1))


def search_geometry(search, public):
    sys.path.insert(0, str(ordinary(public / "west_seed_consensus/early_reference.py").parent))
    from early_reference import utm

    with np.load(ordinary(search / "water_domain.npz"), allow_pickle=False) as source:
        water, active = source["water"], source["scoreable"]
        xy = np.stack((source["center_x"][active], source["center_y"][active]), axis=-1)
    kernel = np.ones((13, 13), dtype="i2")
    kernel[4:9, 4:9] = 0
    assert np.array_equal(water & (convolve(water.astype("i2"), kernel, mode="constant") >= 36), active)
    with np.load(ordinary(search / "plane_cache.npz"), allow_pickle=False) as source:
        centered = source["xyz"][active]
        halfsteps = source["basis"] * float(source["spacing"]) / 2
    corners = np.stack([cartesian_to_geodetic(centered + i*halfsteps[0] + j*halfsteps[1])
                        for i, j in ((-1, -1), (-1, 1), (1, 1), (1, -1))], axis=1)
    tree = cKDTree(xy)

    def inside(point):
        nearest = tree.query_ball_point(utm(*point, 18), 30)
        target = Point(point)
        return any(Polygon(corners[index]).covers(target) for index in nearest)

    return inside, int(active.sum())


def geometry(data, public):
    radar = metadata(public / "newark_january_reference/radar.json")
    plane = metadata(public / "newark_january_search/plane.json")
    census = metadata(public / "newark_january_search/blind.json")["census_archives"]
    previous = metadata(public / "newark_january_complete/results.json")
    common = common_acquisition(data, radar)
    water = tiger_water(data, common, census)
    inside, cells = search_geometry(data / "newark_january_search", public)
    assert cells == metadata(public / "newark_january_complete/verification.json")["independent_eligible_cells"]
    epoch = pd.Timestamp(radar["start_utc"])
    full = tuple(epoch + pd.Timedelta(seconds=t) for t in radar["tx_first_last_s"])
    opening, center, closing = map(pd.Timestamp, plane["first_mid_last_transmit_utc"])
    return common, water, inside, center, full, (opening, closing), previous


def vessel_class(v):
    if pd.isna(v):
        return "unconfirmed"
    code = int(v)
    if code == 30:
        return "fishing"
    if code in (31, 32, 52):
        return "tug_towing"
    return {6: "passenger", 7: "cargo", 8: "tanker"}.get(code // 10, "unconfirmed")


def eligible_rows(path, common, center, full, previous):
    assert path.stat().st_size == 201726149
    full_center = full[0] + (full[1] - full[0]) / 2
    lo = min(center, full_center).floor("s") - pd.Timedelta(seconds=180)
    hi = max(center, full_center).floor("s") + pd.Timedelta(seconds=180)
    lo, hi = (t.strftime("%Y-%m-%d %H:%M:%S") for t in (lo, hi))
    west, south, east, north = common.bounds
    pieces, total = [], 0
    for frame in pd.read_csv(path, compression="zstd", chunksize=95000,
                             dtype={"mmsi": str}, usecols=CHANNELS):
        total += len(frame)
        mask = (frame.base_date_time.between(lo, hi) &
                frame.longitude.between(west - .04, east + .04) &
                frame.latitude.between(south - .04, north + .04))
        pieces.append(frame.loc[mask])
    rows = pd.concat(pieces, ignore_index=True)
    assert total == previous["complete"]["complete_rows"]
    assert len(rows) == previous["complete"]["region_rows"]
    rows["time"] = pd.to_datetime(rows.base_date_time, utc=True)
    rows["kind"] = rows.vessel_type.map(vessel_class)
    lo = center.floor("s") - pd.Timedelta(seconds=180)
    hi = center.floor("s") + pd.Timedelta(seconds=180)
    return rows.loc[rows.time.between(lo, hi)]


def support_by_rule(rows, common, water, inside, center, full, short):
    groups = defaultdict(list)
    for _, track in rows.groupby("mmsi", sort=False):
        if track.kind.nunique() != 1 or track.kind.iloc[0] == "unconfirmed":
            continue
        track = track.drop_duplicates(["kind", "time", "latitude", "longitude"]).sort_values("time")
        if track.time.duplicated().any():
            continue
        values = track[["longitude", "latitude"]].to_numpy(float)
        times = track.time.astype("int64").to_numpy()
        mid = center.value
        index = np.searchsorted(times, mid)
        if 0 < index < len(times):
            a, b = times[index - 1:index + 1]
            point = ((b - mid) * values[index - 1] + (mid - a) * values[index]) / (b - a)
            for width in (30, 60, 120):
                if max(mid - a, b - mid) <= width * 10**9:
                    groups[f"bracket{width}"].append(point)
        for rule, (start, finish) in zip(RULES[-2:], (full, short), strict=True):
            options = np.flatnonzero((times >= start.value) & (times <= finish.value))
            if len(options):
                closest = options[np.argmin(abs(times[options] - mid))]
                groups[rule].append(values[closest])
    out = {}
    for key in RULES:
        nominal = [tuple(point) for point in groups[key] if common.covers(Point(point))]
        covered = [point for point in nominal if water.covers(Point(albers(*point)))]
        measured = [point for point in nominal if inside(point)]
        both = [point for point in covered if inside(point)]
        out[key] = {"common_nominal": nominal, "charted_water": covered,
                    "searchable": measured, "searchable_and_charted": both}
    return out


def verified_matches(search, groups, previous):
    from early_reference import utm

    path = ordinary(search / "water_blind.npz")
    assert sha256(path.read_bytes()).hexdigest() == previous["frozen_blind_sha256"]
    checks = 0
    with np.load(path, allow_pickle=False) as archive:
        for rule, scopes in groups.items():
            for name, points in scopes.items():
                assert len(points) == previous["reference"]["short_aperture"][rule][name]["complete"]
            refs = np.asarray(scopes["searchable_and_charted"]).reshape(-1, 2)
            refs_m = utm(*refs.T, 18)
            for arm in archive.files:
                alarm = archive[arm]
                distances = cdist(alarm[:, 1:3], refs_m)
                for gate in GATES:
                    selected = maximum_bipartite_matching(csr_matrix(distances <= gate), perm_type="column")
                    assert (selected >= 0).sum() == previous["short_aperture_matches"][rule][arm][str(gate)]
                    checks += 1
    assert checks == 270


def references(data: Path, public: Path):
    """Return the original searchable short-window reference sets in WGS84 degrees."""
    common, water, inside, center, full, short, previous = geometry(data, public)
    path = ordinary(data / "newark_january_complete/20250123.csv.zst")
    rows = eligible_rows(path, common, center, full, previous)
    groups = support_by_rule(rows, common, water, inside, center, full, short)
    verified_matches(data / "newark_january_search", groups, previous)
    return {rule: scopes["searchable_and_charted"] for rule, scopes in groups.items()}, previous["exposure_clipped_km2"]


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("public", type=Path)
    args = parser.parse_args()
    groups, area = references(args.data, args.public)
    print(json.dumps({"reference_counts": {k: len(v) for k, v in groups.items()}, "area_km2": area,
                      "old_match_checks": 270}, indent=2))
