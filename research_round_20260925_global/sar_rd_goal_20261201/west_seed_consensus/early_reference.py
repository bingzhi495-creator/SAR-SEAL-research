"""Recover July calibration references from ordinary released geometry and score caches."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree
import csv
import hashlib
import json
import stat

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree


ZONES = {"20200719": 32, "20200724": 31}
SCENE_FILES = {
    "20200719": "third_development_footprint/additional/20200719/reference.json",
    "20200724": "later_acquisitions/20200724/reference.json",
}
BLOCK = 512
GUARD = 32
CELL_METRES = 20.0
INDEPENDENT_RADIUS = 200.0
PUBLIC = Path(__file__).resolve().parents[1]


@lru_cache(None)
def ordinary(path):
    for item in (path, *path.parents):
        if (item.name.lower() == "private" or item.is_symlink() or
                getattr(item.stat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise ValueError(f"Expected an ordinary file: {item}")
    return path


def read(path):
    return json.loads(ordinary(path).read_text(encoding="utf-8-sig"))


# WGS 84 UTM, with both directions checked in the companion ordinary late-date audit.
_E2 = 0.0066943799901413165
_EP2 = _E2 / (1.0 - _E2)
_EARTH_AXIS = 6378137.0
_UTM_SCALE = 0.9996


def utm(lon, lat, zone):
    phi = np.deg2rad(lat)
    lam = np.deg2rad(lon - (6 * zone - 183))
    s, c = np.sin(phi), np.cos(phi)
    n = _EARTH_AXIS / np.sqrt(1.0 - _E2 * s * s)
    t, k = np.tan(phi) ** 2, _EP2 * c * c
    a = c * lam
    m = _EARTH_AXIS * (
        (1 - _E2 / 4 - 3 * _E2**2 / 64 - 5 * _E2**3 / 256) * phi
        - (3 * _E2 / 8 + 3 * _E2**2 / 32 + 45 * _E2**3 / 1024) * np.sin(2 * phi)
        + (15 * _E2**2 / 256 + 45 * _E2**3 / 1024) * np.sin(4 * phi)
        - (35 * _E2**3 / 3072) * np.sin(6 * phi)
    )
    easting = 500000 + _UTM_SCALE * n * (
        a + (1 - t + k) * a**3 / 6 + (5 - 18 * t + t*t + 72 * k - 58 * _EP2) * a**5 / 120
    )
    northing = _UTM_SCALE * (m + n * np.tan(phi) * (
        a*a / 2 + (5 - t + 9 * k + 4 * k*k) * a**4 / 24
        + (61 - 58 * t + t*t + 600 * k - 330 * _EP2) * a**6 / 720
    ))
    return np.stack((easting, northing), axis=-1)


def inverse_utm(xy, zone):
    easting, northing = np.moveaxis(xy, -1, 0)
    e = (1 - np.sqrt(1 - _E2)) / (1 + np.sqrt(1 - _E2))
    m = northing / _UTM_SCALE
    mu = m / (_EARTH_AXIS * (1 - _E2 / 4 - 3 * _E2**2 / 64 - 5 * _E2**3 / 256))
    phi = (mu + (3 * e / 2 - 27 * e**3 / 32) * np.sin(2 * mu)
           + (21 * e**2 / 16 - 55 * e**4 / 32) * np.sin(4 * mu)
           + 151 * e**3 / 96 * np.sin(6 * mu) + 1097 * e**4 / 512 * np.sin(8 * mu))
    s, c = np.sin(phi), np.cos(phi)
    t, k = np.tan(phi)**2, _EP2 * c**2
    n = _EARTH_AXIS / np.sqrt(1 - _E2 * s*s)
    radius = _EARTH_AXIS * (1 - _E2) / (1 - _E2 * s*s)**1.5
    d = (easting - 500000) / (n * _UTM_SCALE)
    lat = phi - n * np.tan(phi) / radius * (
        d*d / 2 - (5 + 3*t + 10*k - 4*k*k - 9*_EP2) * d**4 / 24
        + (61 + 90*t + 298*k + 45*t*t - 252*_EP2 - 3*k*k) * d**6 / 720
    )
    lon = (d - (1 + 2*t + k) * d**3 / 6
           + (5 - 2*k + 28*t - 3*k*k + 8*_EP2 + 24*t*t) * d**5 / 120) / c
    return np.stack((np.rad2deg(lat), np.rad2deg(lon) + 6 * zone - 183), axis=-1)


def xyz(lon, lat):
    azimuth, elevation = np.deg2rad(lon), np.deg2rad(lat)
    return 6371008.8 * np.stack((
        np.cos(azimuth) * np.cos(elevation),
        np.sin(azimuth) * np.cos(elevation),
        np.sin(elevation),
    ), axis=-1)


def centre_offsets(rows, cols):
    return CELL_METRES * np.stack((cols + 0.5, -rows - 0.5), axis=-1)


@dataclass(frozen=True)
class Grid:
    zone: int
    origin: np.ndarray
    verification: dict

    def __call__(self, rows, cols):
        rows, cols = np.broadcast_arrays(rows, cols)
        lat, lon = np.moveaxis(inverse_utm(centre_offsets(rows, cols) + self.origin, self.zone), -1, 0)
        return xyz(lon, lat)


def chart_corners(project, chart, product):
    path = project / "intake_local/full_labels/train" / f"DB_OPENSAR_VD_{chart}.xml"
    root = ElementTree.parse(ordinary(path)).getroot()
    if root.findtext("SARData/SARProduct") != product:
        raise ValueError("The released chart belongs to a different acquisition")
    corner = root.find("ProcessingData/Corner_Coord")
    return np.stack([np.fromstring(corner.findtext(f), sep=" ") for f in ("Latitude", "Longitude")], axis=-1)


def range_column(corners, locations):
    # Invert the four-corner bilinear chart coordinates. The first component
    # goes from the left edge to the right edge and spans 511 pixel intervals.
    lat, lon = corners.transpose(2, 0, 1)
    dy, dx = (locations - corners[:, 0]).T
    aa, ab, ac = lat[:, 1]-lat[:, 0], lat[:, 3]-lat[:, 0], lat[:, 0]-lat[:, 1]+lat[:, 2]-lat[:, 3]
    ba, bb, bc = lon[:, 1]-lon[:, 0], lon[:, 3]-lon[:, 0], lon[:, 0]-lon[:, 1]+lon[:, 2]-lon[:, 3]
    determinant = aa*bb - ab*ba
    u = (bb*dy-ab*dx) / determinant
    v = (aa*dx-ba*dy) / determinant
    for _ in range(2):
        dlat, dlon = aa*u+ab*v+ac*u*v-dy, ba*u+bb*v+bc*u*v-dx
        a, b, c, d = aa+ac*v, ab+ac*u, ba+bc*v, bb+bc*u
        determinant = a*d-b*c
        u, v = u-(d*dlat-b*dlon)/determinant, v-(a*dlon-c*dlat)/determinant
    return 511 * u


def recover_grid(project, data, day, product):
    cache = data / "native_rd_candidate_band"
    scores = data / "native_rd_chart_rerank/derived" / f"{day}_cal_scores.npz"
    with (np.load(ordinary(cache / f"{day}_bands.npz"), allow_pickle=False) as bands,
          np.load(ordinary(cache / f"{day}_cal_columns.npz"), allow_pickle=False) as anchors,
          np.load(ordinary(scores), allow_pickle=False) as bank):
        owner, columns = anchors["source"], anchors["col"]
        chart, calls = bands["ids"][owner], bank["base"]
    assert len(chart) == len(calls) and (owner >= 0).all() and np.isfinite(columns).all()
    with np.load(ordinary(data / "paired_dense_teacher" / f"{day}_calls.npz"), allow_pickle=False) as bank:
        np.testing.assert_array_equal(calls, bank["ordinary"])
    chart = chart.astype(int)
    corner_by_chart = {key: chart_corners(project, key, product) for key in np.unique(chart)}
    corners = np.stack([corner_by_chart[key] for key in chart])
    offsets = centre_offsets(calls[:, 1], calls[:, 2])
    fraction = columns[:, None] / 511
    first = (1 - fraction) * corners[:, 0] + fraction * corners[:, 1]
    last = (1 - fraction) * corners[:, 3] + fraction * corners[:, 2]
    zone = ZONES[day]
    start = utm(first[:, 1], first[:, 0], zone)
    end = utm(last[:, 1], last[:, 0], zone)
    normals = (end - start)[:, ::-1] * [1, -1]
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    targets = np.sum(normals * (start - offsets), axis=1)
    fit = chart % 2 == 0
    initial, _, rank, _ = np.linalg.lstsq(normals[fit], targets[fit], rcond=None)
    assert rank == 2 and fit.any() and (~fit).any()

    def errors(origin):
        return range_column(corners, inverse_utm(offsets + origin, zone)) - columns

    solved = least_squares(lambda origin: errors(origin)[fit], initial, diff_step=1e-9, xtol=1e-13)
    residual = np.abs(errors(solved.x))
    assert solved.success and float(residual.max()) < 0.004
    return Grid(zone, solved.x, {
        "anchors": len(chart),
        "released_charts": len(corner_by_chart),
        "held_out_chart_anchors": int((~fit).sum()),
        "held_out_max_range_pixel_error": float(residual[~fit].max()),
    })


def references(project: Path, data: Path, day: str, grid: Grid | None = None):
    """Return supported public reference events and a (row, column) to sphere transform.

    The grid intercept is inferred from range columns. References on cell
    boundaries can change membership relative to the historical roster.
    A supplied grid supports origin sensitivity checks without refitting.
    """
    product = read(project / SCENE_FILES[day])["product"]
    transform = recover_grid(project, data, day, product) if grid is None else grid
    if transform.zone != ZONES[day]:
        raise ValueError("A supplied grid must use the zone of the acquisition")
    grouped = defaultdict(list)
    table = ordinary(project / "engineering_local/SLCvalidation.csv")
    with table.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["SLC_product_identifier"] == product:
                grouped[row["detect_id"]].append(row)

    tiles = data / "dense_polar_channels" / day
    names = set(read(tiles / "grid.json")["files"])

    @lru_cache(None)
    def bitmap(name):
        with np.load(ordinary(tiles / name), allow_pickle=False) as tile:
            return tile["offset"], tile["domain"]

    out = []
    for observations in grouped.values():
        ((lon, lat),) = {(float(row["detect_lon"]), float(row["detect_lat"])) for row in observations}
        easting, northing = utm(lon, lat, transform.zone)
        col, row = np.floor((np.array([easting, northing]) - transform.origin) / [CELL_METRES, -CELL_METRES]).astype(int)
        block_row, local_row = divmod(row, BLOCK)
        block_col, local_col = divmod(col, BLOCK)
        if not (GUARD <= local_row < BLOCK - GUARD and GUARD <= local_col < BLOCK - GUARD):
            continue
        key = f"{day}/{block_row}/{block_col}".encode()
        if int.from_bytes(hashlib.sha256(key).digest()[:4], "big") % 3:
            continue
        name = f"{block_row*BLOCK}_{block_col*BLOCK}.npz"
        if name not in names:
            continue
        (row0, col0), domain = bitmap(name)
        if not domain[row - row0, col - col0]:
            continue
        (confidence,) = {item["confidence"].strip().upper() for item in observations}
        (vessel,) = {item["is_vessel"].strip().lower() for item in observations}
        role = {"true": "ship", "false": "nonship"}.get(vessel, "uncertain") if confidence in ("HIGH", "MEDIUM") else "uncertain"
        out.append((role, xyz(lon, lat)))
    return out, transform


def evaluate(calls, events, grid):
    assert len(calls) and (np.diff(calls[:, 0]) <= 0).all()
    roles = [role for role, _ in events]
    coords = np.stack([point for _, point in events])
    calls_xyz = grid(calls[:, 1], calls[:, 2])
    neighborhoods = cKDTree(coords).query_ball_point(calls_xyz, INDEPENDENT_RADIUS)
    marks, used = [], set()
    for score, point, nearby in zip(calls[:, 0], calls_xyz, neighborhoods, strict=True):
        ordered = sorted(nearby, key=lambda k: np.linalg.norm(point - coords[k]))
        hits = [k for k in ordered if roles[k] == "ship"]
        match = next((k for k in hits if k not in used), None)
        if match is not None:
            used.add(match)
            role = "tp"
        elif hits:
            role = "duplicate"
        elif any(roles[k] == "uncertain" for k in nearby):
            role = "ignored"
        elif any(roles[k] == "nonship" for k in nearby):
            role = "explicit_nonship"
        else:
            role = "unmatched"
        marks.append((float(score), role))
    return marks


def verify(project, data):
    history = read(PUBLIC / "july_echo_calibration/results.json")
    established = history["pooled"]["archived_pair_mask"]["prior_locks_replay"]
    summary = {"by_date": {}, "pooled": {}}
    combined = Counter(), []
    for day in ZONES:
        events, grid = references(project, data, day)
        roles = Counter(role for role, _ in events)
        archived = history["dates"][day]["regimes"]["archived_pair_mask"]["ref_counts"]
        assert all(roles[role] == archived[role] for role in ("ship", "nonship"))
        with np.load(ordinary(data / "dense_polar_channels" / f"{day}_calls.npz"), allow_pickle=False) as archive:
            marks = evaluate(archive["aligned"], events, grid)
        vectors = {key: Counter(role for score, role in marks if score >= record["threshold"])
                   for key, record in established.items()}
        summary["by_date"][day] = {
            "grid_check": grid.verification,
            "reconstructed_reference_roles": dict(roles),
            "historic_reference_roles": archived,
            "fixed_cutoff_breakdowns": vectors,
        }
        combined[0].update(roles)
        combined[1].extend(marks)
    for key, record in established.items():
        counts = Counter(role for score, role in combined[1] if score >= record["threshold"])
        assert counts == record["breakdown"]
        if_ignored_counted = record["fp"] + counts["ignored"]
        summary["pooled"][key] = {
            "score": record["threshold"],
            "historic_breakdown_exact": True,
            "breakdown": dict(counts),
            "extras_if_no_alert_is_ignored_on_reconstructed_roster": if_ignored_counted,
        }
    summary["limitations"] = (
        "Historical per-reference identity equality is unverified. The all-alert "
        "extra count is conservative only for the reconstructed known-ship roster."
    )
    return summary


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.project, args.data), indent=2))
