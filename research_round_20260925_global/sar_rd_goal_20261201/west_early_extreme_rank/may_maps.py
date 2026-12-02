"""Read bounded dual-polarization 5×5 RD windows on the original May grids."""

import argparse
from collections import Counter
from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
from scipy.spatial import cKDTree


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_native_window_transfer"))
from extract import MEMBER, ordinary, source_header


DAYS = ("20200511", "20200514")
ROSTER_SIZES = (62, 116)
CHANNELS = ("vh", "vv")
NORMALIZE_RADIUS, PATCH_RADIUS = 10, 2
OUTER = NORMALIZE_RADIUS + PATCH_RADIUS
WIDTH = 2 * OUTER + 1
CORE = slice(NORMALIZE_RADIUS, -NORMALIZE_RADIUS)


def load_json(path):
    return json.loads(ordinary(path).read_bytes())


def libraries(data, project):
    sys.path[:0] = [str(project / p) for p in ("tools_local", "local_rd_input", "power_rd_projection",
                                                "teacher_direct_rd", "ossdd_dense_detector")]
    sys.path[:0] = [str(project), str(data / "phase_history_rd/deps")]
    import shapefile
    import shapely
    from shapely.ops import transform, unary_union
    from pyproj import Transformer
    from frames import analyze
    from rc_geolocation import ChipGeometry
    from mosaic import inverse_bilinear
    from project_power import sensor_parameters
    from make_searchable_sea import mask_from_reader, TO_DEGREES, TO_METERS
    from scan_publisher_nonship import Snapshot, CHUNK
    from dense import normalize
    import torch
    import zstandard

    return {"shapefile": shapefile, "shapely": shapely, "transform": transform,
            "unary_union": unary_union, "transformer": Transformer, "analyze": analyze,
            "chip": ChipGeometry, "invert": inverse_bilinear, "sensor": sensor_parameters,
            "land": mask_from_reader, "degrees": TO_DEGREES, "metres": TO_METERS, "snapshot": Snapshot,
            "chunk": CHUNK, "normalize": normalize, "torch": torch, "zstandard": zstandard}


@dataclass
class Search:
    calls: np.ndarray
    keys: np.ndarray
    inverse: np.ndarray
    amplitude_codes: np.ndarray
    owner: np.ndarray
    priority: np.ndarray
    spacing: float
    origin: np.ndarray
    forward: object
    lon: np.ndarray
    lat: np.ndarray
    tree: object
    zone: int


def ordinary_scene(data, project, day, chart_products, api):
    branch = project / "third_development_footprint"
    if day != DAYS[0]:
        branch = branch / "additional" / day
    record = load_json(branch / "reference.json")
    product = record["product"]
    shamap = load_json(project / "third_development_footprint/geographic_audit.json")["by_product"][product]
    chart_ids = sorted(int(key) for key, value in chart_products.items() if value == product)
    assert len(chart_ids) == record["n_chips"] == shamap["native_rc_height_exact"]
    charts, parts = {}, []
    safe = project / "engineering_local/safe_annotations"
    from xml.etree import ElementTree as ET

    for key in chart_ids:
        file = ordinary(project / "intake_local/full_labels/train" / f"DB_OPENSAR_VD_{key}.xml")
        swath = ET.parse(file).findtext("SARData/SLCSwath")
        assert swath in ("1", "2", "3")
        metadata = source_header(project, key, product, swath)
        for directory in ("safe_annotations", "vv_safe"):
            ordinary(project / "engineering_local" / directory / product / f"IW{swath}.xml")
        geometry = api["chip"].from_metadata(metadata, safe, (1024, 512))
        rows = geometry.expected_height()
        geometry = api["chip"].from_metadata(metadata, safe, (rows, 512))
        pieces = geometry.searchable_polygons()
        if pieces:
            parts.append(api["unary_union"](pieces))
            charts[key] = (metadata, swath, rows, geometry)
    assert len(charts) == record["n_chips"] - record["empty_searchable_chips"]
    footprint = api["unary_union"](parts)
    coastline = ordinary(project / "geometry_local/ne_10m_land.zip")
    with api["shapefile"].Reader(str(coastline)) as reader:
        land = api["land"](reader, footprint)
    water_m = api["transform"](api["metres"], footprint).difference(land)
    expected = load_json(branch / "water_area.json")["scenes"][product]["natural_earth_water_km2"]
    if abs(water_m.area / 1.e6 - expected) > 1.e-7:
        raise ValueError("The ordinary reconstruction of the original sea exposure disagrees")
    water = api["transform"](api["degrees"], water_m)
    center = water.centroid
    zone = (32600 if center.y >= 0 else 32700) + int((center.x + 180) // 6) + 1
    forward = api["transformer"].from_crs(4326, zone, always_xy=True).transform
    inverse = api["transformer"].from_crs(zone, 4326, always_xy=True).transform
    sea = api["transform"](forward, water)
    west, _, _, north = sea.bounds
    origin = np.array((np.floor(west / 20.) * 20. - 600, np.ceil(north / 20.) * 20. + 600))
    bank = ordinary(data / "early_native_candidate_pool" / f"{day}_train.npz")
    with np.load(bank, allow_pickle=False) as bundle:
        calls = bundle["calls"]
    assert len(calls) == ROSTER_SIZES[DAYS.index(day)]
    np.testing.assert_array_equal(calls[:, 1:], calls[:, 1:].astype(int))
    centers = calls[:, 1:].astype(int)
    coarse = centers[:, None, None, :] + np.moveaxis(np.mgrid[-OUTER:OUTER+1, -OUTER:OUTER+1], 0, -1)[None]
    fine_delta = np.moveaxis(np.mgrid[:2, :2], 0, -1).reshape(4, 2)
    unique, back = np.unique((2 * coarse[..., None, :] + fine_delta).reshape(-1, 2),
                             axis=0, return_inverse=True)
    points = origin + 10. * (unique[:, ::-1] + .5) * [1., -1.]
    observe = api["shapely"].intersects_xy(sea, *points.T)
    ids = np.flatnonzero(observe)
    lon, lat = inverse(*points[ids].T)
    tree = cKDTree(points[ids])
    count = len(points)
    scene = Search(calls, ids, back.reshape(len(calls), WIDTH, WIDTH, 4),
                   np.zeros((count, 2), np.int16), np.full(count, -1, int),
                   np.zeros(count, np.int16), 10., origin, forward, lon, lat, tree, zone)
    print(day, f"{water_m.area/1.e6:.9f} km2 original water", "UTM", zone, flush=True)
    return scene, charts


def chart_visits(scene, geo, api):
    corners = np.column_stack(scene.forward(geo.longitudes, geo.latitudes))
    middle = corners.mean(axis=0)
    near = np.array(scene.tree.query_ball_point(middle, np.linalg.norm(corners-middle, axis=1).max()+100.),
                    dtype=int)
    if not len(near):
        return None
    row, col = api["invert"](geo, scene.lat[near], scene.lon[near])
    within = (row >= 0.) & (row < 511.) & (col >= 0.) & (col < 511.)
    row, col, near = row[within], col[within], near[within]
    y, x = row.astype(int), col.astype(int)
    neighbors = [(y, x), (y+1, x), (y, x+1), (y+1, x+1)]
    good = np.logical_and.reduce([geo.valid(geo.pulse(a), b) for a, b in neighbors])
    row, col, near = row[good], col[good], near[good]
    y, x = y[good], x[good]
    if not len(near):
        return None
    priority = (1 + np.floor(64 * np.minimum.reduce((row, col, 511.-row, 511.-col)))).astype(np.int16)
    r, c = row-y, col-x
    coefficients = np.column_stack(((1-r)*(1-c), r*(1-c), (1-r)*c, r*c))
    wanted = np.column_stack((y*512+x, (y+1)*512+x, y*512+x+1, (y+1)*512+x+1))
    pixels, back = np.unique(wanted, return_inverse=True)
    return scene.keys[near], priority, pixels, back.reshape(wanted.shape), coefficients


def frame_amplitudes(raw, params, pixels, api):
    """Original projection restricted to a selected list of native image pixel centers."""
    torch = api["torch"]
    signal, centers = api["analyze"](raw)
    power = torch.from_numpy((np.abs(signal) ** 2).astype(np.float32))
    geo, prf, spacing, wavelength, chirp_rate, first_time = params
    row, col = np.divmod(pixels, 512)
    center_time = centers[:, None] - .5
    delta = torch.as_tensor(first_time+center_time/prf-(geo.burst_row+row[None])*geo.line_interval,
                            dtype=torch.float32)
    relative = (center_time - geo.pulse(row)[None]) / geo.aperture
    taper = np.where(abs(relative) < .5, .5+.5*np.cos(2*np.pi*relative), 0.) ** 2
    hanning = np.hanning(64) ** 2
    window = centers[:, None] + np.arange(-32, 32)
    observed = ((window >= 0) & (window < len(raw))) @ hanning / hanning.sum()
    power = power / torch.as_tensor(observed, dtype=torch.float32)[:, None, None]
    power = torch.cat((power, power[:, :1]), dim=1)
    rates = torch.as_tensor(chirp_rate[col], dtype=torch.float32)[None]
    col = torch.as_tensor(col, dtype=torch.float32)[None]
    result = torch.zeros(len(pixels), dtype=torch.float32)
    support = torch.zeros_like(result)
    for start in range(0, len(centers), 6):
        section = slice(start, start+6)
        f = delta[section] * rates
        r = col - wavelength * rates * delta[section].square() / (4 * spacing)
        live = (r >= 0) & (r <= 511)
        d = torch.remainder(32 + 64 * f / prf, 64) / 32 - 1
        grid = torch.stack((r * (2/511) - 1, d), dim=-1)[:, :, None, :]
        value = torch.nn.functional.grid_sample(power[section, None], grid,
                                                 align_corners=True, mode="bilinear", padding_mode="zeros")[:, 0, :, 0]
        weight = torch.as_tensor(taper[section], dtype=torch.float32) * live
        result += (value * weight).sum(0)
        support += weight.sum(0)
    return (result / support.clamp_min(1.e-12)).clamp_min(0.).sqrt().numpy()


def pair_readout(scene, chap, visits, values):
    pos, priority, _, neighbors, coeff = visits
    active = np.logical_and.reduce([(look[neighbors] > 0.0).all(axis=1) for look in values])
    sample = np.column_stack([(look[neighbors] * coeff).sum(axis=1) for look in values]).astype(np.float32)
    best = (priority > scene.priority[pos]) | ((priority == scene.priority[pos]) & (chap < scene.owner[pos]))
    use = active & best
    scene.owner[pos[use]] = chap
    scene.priority[pos[use]] = priority[use]
    scene.amplitude_codes[pos[use]] = np.rint(20*np.log10(sample[use])).astype(np.int16)


def extract_chips(scene, normalize):
    hist = scene.amplitude_codes[scene.inverse]
    fine = scene.priority[scene.inverse] > 0
    valid = fine.all(axis=-1)
    power = np.power(10., np.where(fine[..., None], hist, 0.).astype("f8") / 10.)
    db = 10 * np.log10(np.maximum(power.mean(axis=-2), 1.e-20))
    count = len(scene.calls)
    patch = np.zeros((count, 2, 5, 5), dtype=np.float32)
    observed = np.zeros((count, 5, 5), bool)
    for i in range(count):
        for j in range(2):
            standard, domain = normalize(db[i, :, :, j], valid[i])
            patch[i, j] = np.where(domain[CORE, CORE], standard[CORE, CORE], 0.)
            observed[i] = domain[CORE, CORE]
    if not observed[:, PATCH_RADIUS, PATCH_RADIUS].all():
        raise ValueError("An original fixed candidate center lost measured water support")
    return {"train_calls": scene.calls, "train_patches": patch, "train_mask": observed}


def write(data, day, arrays):
    folder = data / HERE.name
    folder.mkdir(exist_ok=True)
    ordinary(folder)
    target = folder / f"{day}_patches.npz"
    part = target.with_suffix(".part")
    with part.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    with np.load(ordinary(part), allow_pickle=False) as reread:
        for key, array in arrays.items():
            np.testing.assert_array_equal(array, reread[key])
    part.replace(target)


def run(data, project):
    api = libraries(data, project)
    api["torch"].set_num_threads(2)
    acquisition = load_json(project / "intake_local/full_labels/train/patch_to_acquisition.json")["id_to_sar_product"]
    scenes = {}
    charts = {}
    waiting = Counter()
    for day in DAYS:
        scene, metadata = ordinary_scene(data, project, day, acquisition, api)
        scenes[day] = scene
        for chart, (header, swath, rows, geo) in metadata.items():
            visits = chart_visits(scene, geo, api)
            if visits is None:
                continue
            safes = [project / "engineering_local" / x for x in ("safe_annotations", "vv_safe")]
            params = [api["sensor"](header, safe, rows) for safe in safes]
            charts[chart] = day, swath, rows, visits, params
            waiting[day] += 2
    print("Source members required", dict(waiting), flush=True)
    archive = ordinary(project / "intake_local/range_cache/train/range_compressed_rescaled")
    size = int(ordinary(archive / "length.txt").read_text())
    for i in range((size + api["chunk"] - 1) // api["chunk"]):
        ordinary(archive / f"{i:05d}.bin")
    snapshot = api["snapshot"](archive)
    assert snapshot.total == snapshot.limit
    deferred = {}
    seen = set()
    with api["zstandard"].ZstdDecompressor().stream_reader(snapshot, closefd=False) as contents, \
            tarfile.open(fileobj=contents, mode="r|", bufsize=2**20) as source:
        for member in source:
            found = MEMBER.fullmatch(Path(member.name).name)
            if found is None or int(found[5]) not in charts:
                continue
            mission, band, day, swath, number = found.groups()
            chart = int(number)
            expected, sw, rows, visits, params = charts[chart]
            assert mission == "s1b" and day == expected and sw == swath
            assert (chart, band) not in seen and member.isfile() and 0 < member.size < 16_000_000
            raw = np.load(BytesIO(source.extractfile(member).read()), allow_pickle=False)
            assert raw.shape == (rows, 512) and raw.dtype == np.complex64 and np.isfinite(raw).all()
            side = CHANNELS.index(band)
            amplitudes = frame_amplitudes(raw, params[side], visits[2], api)
            waiting[day] -= 1
            seen.add((chart, band))
            if chart in deferred:
                k, previous = deferred.pop(chart)
                assert k != side
                pair_readout(scenes[day], chart, visits, (previous, amplitudes) if k == 0 else (amplitudes, previous))
            else:
                deferred[chart] = (side, amplitudes)
            if len(seen) % 40 == 0:
                print(len(seen), "members projected;", f"{snapshot.offset/1e9:.2f} GB scanned", flush=True)
            if waiting[day] == 0:
                arrays = extract_chips(scenes[day], api["normalize"])
                write(data, day, arrays)
                valid = arrays["train_mask"]
                print(day, len(valid), int(valid.all(axis=(1, 2)).sum()), "fully observed patches", flush=True)
            if not any(waiting.values()):
                break
    assert not deferred and not any(waiting.values())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("project", type=Path)
    args = cli.parse_args()
    run(args.data.absolute(), args.project.absolute())

