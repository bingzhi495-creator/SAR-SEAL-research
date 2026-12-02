"""Read same-center native VV/VH windows from an ordinary publisher archive."""

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from io import BytesIO
import os
from pathlib import Path
import re
import stat
import sys
import tarfile
from xml.etree import ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DAYS = ("20200724", "20200824", "20200910")
WIDTHS = (64, 128, 256)
POLARIZATIONS = ("vv", "vh")
MEMBER = re.compile(r"(s1[ab])-iw-raw-s-(vv|vh)-(\d{8})t\d{6}-\d{8}t\d{6}-\d+-[a-f0-9]+-IW([123])-VD_(\d+)_rescaled\.npy")
BATCH = 256


def ordinary(path):
    for part in (path, *path.parents):
        if part.name.casefold() in {"private", "frozen"} or part.is_symlink():
            raise ValueError(f"Use an ordinary public research copy: {part}")
        if getattr(part.stat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError(f"Use an ordinary public research copy: {part}")
    return path


def load(path):
    return np.load(ordinary(path), allow_pickle=False)


def spectral_features(wave):
    """Return [true, quarter-PRF shift] × [central-three, central-one fraction]."""
    width = wave.shape[-1]
    if width not in WIDTHS:
        raise ValueError(f"Unexpected measured window width: {width}")
    taper = np.hanning(width)
    spectrum = np.fft.fft(wave * taper / np.linalg.norm(taper), axis=-1)
    bins = ((np.arange(-4, 5)[None, :] + np.array([0, 16])[:, None]) * (width // 64)) % width
    power = np.abs(spectrum[..., bins]) ** 2
    total = power.sum(axis=-1, keepdims=True)
    if not np.all(np.isfinite(total) & (total > 0)):
        raise ValueError("Measured nine-frequency bands must have finite positive energy")
    share = power / total
    return np.stack((share[..., 3:6].sum(axis=-1), share[..., 4]), axis=-1)


def bind(project):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / "tools_local"), str(project),
                    str(PUBLIC / "range_band_randomized_control"),
                    str(PUBLIC / "west_seed_consensus"),
                    str(PUBLIC / "west_nested_rd_observability")]
    from audit import origin
    from early_reference import SCENE_FILES, chart_corners, range_column, read, recover_grid
    from measure import inverse_bilinear, phase_coordinates, sensor_parameters, window_support
    from pyproj import Transformer
    from scan_publisher_nonship import CHUNK, Snapshot
    import zstandard

    return (origin, SCENE_FILES, chart_corners, range_column, read, recover_grid,
            inverse_bilinear, phase_coordinates, sensor_parameters, window_support, Transformer,
            CHUNK, Snapshot, zstandard)


def source_header(project, chart, product, swath):
    path = ordinary(project / "intake_local/full_labels/train" / f"DB_OPENSAR_VD_{chart}.xml")
    raw = ET.parse(path).getroot()
    if raw.findtext("SARData/SARProduct") != product or raw.findtext("SARData/SLCSwath") != swath:
        raise ValueError("Publisher member and geometry belong to different acquisitions")
    header = ET.Element("metadata")
    sar = ET.SubElement(header, "SARData")
    for field in ("SARProduct", "SLCSwath"):
        ET.SubElement(sar, field).text = raw.findtext(f"SARData/{field}")
    corner = ET.SubElement(ET.SubElement(header, "ProcessingData"), "Corner_Coord")
    for field in ("SARData_Line", "SARData_Sample", "Latitude", "Longitude"):
        corner.append(deepcopy(raw.find(f"ProcessingData/Corner_Coord/{field}")))
    return header


def july_origin(data, project, day, product, transform, api):
    _, _, chart_corners, range_column, _, recover_grid, *_ = api
    estimate = recover_grid(project, data, day, product).origin
    with load(data / "native_rd_candidate_band" / f"{day}_bands.npz") as bands, \
            load(data / "native_rd_candidate_band" / f"{day}_cal_columns.npz") as columns, \
            load(data / "native_rd_chart_rerank/derived" / f"{day}_cal_scores.npz") as scored:
        chart = bands["ids"][columns["source"]].astype(int)
        wanted, calls = columns["col"], scored["base"]
    corners_by_chart = {chart_id: chart_corners(project, chart_id, product) for chart_id in np.unique(chart)}
    corners = np.stack([corners_by_chart[chart_id] for chart_id in chart])
    offsets = 20. * np.column_stack((calls[:, 2] + .5, -calls[:, 1] - .5))

    def residual(shift):
        lon, lat = transform(*(offsets + estimate + shift).T)
        return range_column(corners, np.column_stack((lat, lon))) - wanted

    def jacobian(shift):
        # Differentiate with a fixed centimetre step in projected metres.
        return np.column_stack([(residual(shift + delta) - residual(shift - delta)) / .02
                                for delta in np.eye(2) * .01])

    solution = least_squares(residual, np.zeros(2), jac=jacobian, xtol=1.e-13, gtol=1.e-13, ftol=1.e-13)
    maximum = float(np.max(np.abs(residual(solution.x))))
    if not solution.success or maximum > 1.e-7:
        raise ValueError(f"Could not reproduce the ordinary archived July grid: {maximum:g} slant pixels")
    return estimate + solution.x


@dataclass
class Look:
    calls: dict
    old_measured: dict
    old_nominal: dict
    old_features: dict
    old_nested: dict
    product: str
    xy: np.ndarray
    lon: np.ndarray
    lat: np.ndarray
    forward: object
    inverse: np.ndarray
    received: np.ndarray
    present: np.ndarray
    nominal: np.ndarray
    owner: np.ndarray
    margin: np.ndarray
    values: np.ndarray


def prepare(data, project, day, api):
    conventional_origin, scene_files, _, _, read, _, *rest = api
    transform = api[10]
    names = ("train", "full") if day == DAYS[0] else ("full", "sub")
    with load(data / "west_disjoint_consensus_rank" / f"{day}_features.npz") as old, \
            load(data / "west_nested_rd_rerank" / f"{day}_features.npz") as nested:
        calls = {scope: old[f"{scope}_calls"] for scope in names}
        measured = {scope: old[f"{scope}_measured"] for scope in names}
        nominal = {scope: old[f"{scope}_nominal"] for scope in names}
        features = {scope: old[f"{scope}_features"] for scope in names}
        older = {scope: nested[f"{scope}_features"] for scope in names}
        for scope in names:
            np.testing.assert_array_equal(calls[scope], nested[f"{scope}_calls"])
            np.testing.assert_array_equal(measured[scope], nested[f"{scope}_measured"])
    unique, inverse = np.unique(np.vstack([table[:, 1:].astype(int) for table in calls.values()]),
                                axis=0, return_inverse=True)
    y, x = unique.T
    product = read(project / scene_files.get(day, f"later_acquisitions/{day}/reference.json"))["product"]
    to_geo = transform.from_crs(32631, 4326, always_xy=True).transform
    forward = transform.from_crs(4326, 32631, always_xy=True).transform
    if day == DAYS[0]:
        zero = july_origin(data, project, day, product, to_geo, api)
    else:
        zero = conventional_origin(data, day, calls["full"])
    xy = zero + 20. * np.column_stack((x + .5, -y - .5))
    lon, lat = to_geo(*xy.T)
    n = len(unique)
    view = Look(calls, measured, nominal, features, older, product, xy, lon, lat, forward, inverse,
                np.zeros((2, n), np.int8), np.zeros((2, n, 3), bool), np.zeros((2, n, 3), bool),
                np.full((2, n), -1, int), np.full((2, n), -np.inf),
                np.zeros((2, n, 3, 2, 2), np.float32))
    return view, cKDTree(xy)


def crop_geometry(project, view, tree, chart, swath, n, api):
    inverse_bilinear, _, sensor_parameters, window_support = api[6:10]
    header = source_header(project, chart, view.product, swath)
    safes = [project / "engineering_local" / name for name in ("vv_safe", "safe_annotations")]
    for safe in safes:
        ordinary(safe / view.product / f"IW{swath}.xml")
    params = tuple(sensor_parameters(header, safe, n) for safe in safes)
    geo = params[1][0]
    corners = np.column_stack(view.forward(geo.longitudes, geo.latitudes))
    mid = corners.mean(axis=0)
    radius = np.linalg.norm(corners - mid, axis=1).max() + 100.
    indexes = np.asarray(tree.query_ball_point(mid, radius), dtype=int)
    row, col = inverse_bilinear(geo, view.lat[indexes], view.lon[indexes])
    margin = np.minimum.reduce((row, col, 511. - row, 511. - col))
    inside = margin >= 0.
    indexes, row, col, margin = indexes[inside], row[inside], col[inside], margin[inside]
    center = np.rint(geo.pulse(row) + .5).astype(int)
    measured, nominal = window_support(params, center, row, col, n)
    width = measured.sum(axis=1)
    keep = width > 0
    return n, swath, params, indexes[keep], np.column_stack((center, row, col))[keep], margin[keep], \
        measured[keep], nominal[keep], width[keep]


def read_trace(raw, prm, coordinate, width, phase_coordinates):
    center, row, col = coordinate.T
    times = center.astype(int)[:, None] + np.arange(-width // 2, width // 2)
    bins, _, _ = phase_coordinates(prm, times, row[:, None], col[:, None])
    if not np.all((times >= 0) & (times < len(raw)) & (bins >= 0) & (bins < 511)):
        raise ValueError("Observed pulse or slant support disagrees with the search geometry")
    left = bins.astype(int)
    fraction = bins - left
    signal = (1. - fraction) * raw[times, left] + fraction * raw[times, left + 1]
    middle = center - .5
    _, freq, slope = phase_coordinates(prm, middle, row, col)
    offset = times - middle[:, None]
    return signal * np.exp(-2j * np.pi * (offset * freq[:, None] + .5 * slope[:, None] * offset ** 2))


def retain(view, polarization, raw, chart, geometry, api):
    n, _, params, sites, coordinate, margins, measured, nominal, width = geometry
    assert raw.shape == (n, 512)
    phase_coordinates = api[7]
    i = polarization
    better = (margins > view.margin[i, sites]) | (
        (margins == view.margin[i, sites]) & (chart < view.owner[i, sites]))
    take = (width > view.received[i, sites]) | ((width == view.received[i, sites]) & better)
    selected = sites[take]
    view.received[i, selected] = width[take]
    view.owner[i, selected] = chart
    view.margin[i, selected] = margins[take]
    view.present[i, selected] = measured[take]
    view.nominal[i, selected] = nominal[take]
    for arm, count in enumerate(WIDTHS, start=1):
        chosen = np.flatnonzero(take & (width == arm))
        for start in range(0, len(chosen), BATCH):
            batch = chosen[start:start+BATCH]
            trace = read_trace(raw, params[i], coordinate[batch], count, phase_coordinates)
            for j, smaller in enumerate(WIDTHS[:arm]):
                offset = (count - smaller) // 2
                view.values[i, sites[batch], j] = spectral_features(trace[:, offset:offset+smaller])


def result(data, day, view):
    for mask in (view.present, view.nominal, view.owner, view.received):
        np.testing.assert_array_equal(mask[0], mask[1])
    values = np.concatenate(view.values, axis=-1)
    arrays = {}
    counts = {}
    start = 0
    for scope, calls in view.calls.items():
        take = view.inverse[start:start+len(calls)]
        live, strict, combined = view.present[0, take], view.nominal[0, take], values[take]
        start += len(calls)
        np.testing.assert_array_equal(live[:, 2], view.old_measured[scope])
        np.testing.assert_array_equal(strict[:, 2], view.old_nominal[scope])
        long = live[:, 2]
        old = view.old_features[scope][long]
        true64 = float(np.max(np.abs(combined[long, 0, 0] - old[:, 0])))
        true256 = float(np.max(np.abs(combined[long, 2, 0] - old[:, 1])))
        true128c = float(np.max(np.abs(combined[long, 1, 0][:, (1, 3)] -
                                      view.old_nested[scope][long, 1][:, (1, 3)])))
        if max(true64, true256, true128c) > 1.e-6:
            raise ValueError(f"{day} {scope}: maximum prior fraction difference exceeds tolerance: "
                             f"{true64:g}, {true256:g}, {true128c:g}")
        for name, val in (("calls", calls), ("features", combined), ("measured", live), ("nominal", strict)):
            arrays[f"{scope}_{name}"] = val
        counts[scope] = dict(rows=len(calls), measured=live.sum(axis=0).tolist(),
                             nominal=strict.sum(axis=0).tolist(),
                             prior_fraction_error=[true64, true128c, true256])
    output = data / HERE.name
    output.mkdir(exist_ok=True)
    ordinary(output)
    path = output / f"{day}_native.npz"
    pending = path.with_suffix(".part")
    with pending.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    pending.replace(path)
    print(day, counts, flush=True)


def run(data, project, days):
    api = bind(project)
    chunk, snapshot, zstandard = api[-3:]
    prepared = {day: prepare(data, project, day, api) for day in days}
    chart_day = {}
    remaining = Counter()
    for day in days:
        with load(data / "native_rd_chart_rerank/derived" / f"{day}_chart.npz") as roster:
            ids = roster["ids"].astype(int)
        if len(ids) != {"20200724": 379, "20200824": 187, "20200910": 301}[day]:
            raise ValueError("The requested archive chart roster differs from the historical roster")
        for k in ids:
            if k in chart_day:
                raise ValueError("A chart was assigned to more than one development pass")
            chart_day[k] = day
        remaining[day] = 2 * len(ids)

    root = ordinary(project / "intake_local/range_cache/train/range_compressed_rescaled")
    size = int(ordinary(root / "length.txt").read_text())
    for i in range((size + chunk - 1) // chunk):
        ordinary(root / f"{i:05d}.bin")
    source = snapshot(root)
    if source.total != source.limit:
        raise ValueError("The ordinary publisher archive is incomplete")
    seen, geometry = set(), {}
    with zstandard.ZstdDecompressor().stream_reader(source, closefd=False) as uncompressed, \
            tarfile.open(fileobj=uncompressed, mode="r|", bufsize=2**20) as archive:
        for member in archive:
            match = MEMBER.fullmatch(Path(member.name).name)
            if match is None:
                continue
            _, pol, day, swath, chart = match.groups()
            chart = int(chart)
            if chart not in chart_day:
                continue
            if day != chart_day[chart] or (chart, pol) in seen or not member.isfile():
                raise ValueError("Publisher archive member differs from the registered chart and polarization")
            if not 0 < member.size < 16_000_000:
                raise ValueError("Publisher archive member has an unexpected size")
            raw = np.load(BytesIO(archive.extractfile(member).read()), allow_pickle=False)
            if raw.dtype != np.complex64 or raw.ndim != 2 or raw.shape[1] != 512 or not np.isfinite(raw).all():
                raise ValueError("Expected finite original complex64 range-compressed samples")
            view, tree = prepared[day]
            first = chart not in geometry
            if first:
                geometry[chart] = crop_geometry(project, view, tree, chart, swath, len(raw), api)
            active = geometry[chart]
            if active[:2] != (len(raw), swath):
                raise ValueError("The two polarizations do not have the same pulse geometry")
            retain(view, POLARIZATIONS.index(pol), raw, chart, active, api)
            if not first:
                del geometry[chart]
            seen.add((chart, pol))
            remaining[day] -= 1
            if len(seen) % 100 == 0:
                print(f"{len(seen)}/{2*len(chart_day)} paired-stream members, "
                      f"{source.offset/1.e9:.2f} GB scanned", flush=True)
            if remaining[day] == 0:
                result(data, day, view)
            if not any(remaining.values()):
                break
    if any(remaining.values()):
        raise ValueError(f"Missing publisher members: {dict(remaining)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("day", nargs="+", choices=DAYS)
    args = parser.parse_args()
    if len(set(args.day)) != len(args.day):
        parser.error("Specify each date once")
    run(args.data.absolute(), args.project.absolute(), args.day)

