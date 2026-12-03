"""Search stored native VH spectra for new proposals on the original valid sea mask."""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter
from scipy.spatial import cKDTree


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_short_cnn_scene"))
from vh_reader import BASE, SCENE_FILES, recover_grid, read, support_only, utm

DAYS = ("20200724", "20200824", "20200910")
GRID = np.arange(2, 512, 4)
ROW, COL = np.meshgrid(GRID, GRID, indexing="ij")
MIN_CONTROL = 60
CAP, VERIFY = 12, 32
BANDS = ("outer", "collar")
MODES = ("power", "real_concentration", "phase_concentration")


class SeaMask:
    def __init__(self, data, day, ordinary):
        self.folder = data / "dense_polar_channels" / day
        self.day = day
        self.ordinary = ordinary
        self.names = set(read(self.folder / "grid.json")["files"])

    @lru_cache(maxsize=96)
    def tile(self, name):
        with np.load(self.ordinary(self.folder / name), allow_pickle=False) as tile:
            return tile["offset"], tile["domain"]

    @lru_cache(maxsize=256)
    def july_calibration_block(self, row, col):
        key = f"{self.day}/{row // 512}/{col // 512}".encode()
        return int.from_bytes(sha256(key).digest()[:4], "big") % 3 == 0

    def contains(self, cells):
        bases = (cells // 512) * 512
        blocks, groups, counts = np.unique(bases, axis=0, return_inverse=True, return_counts=True)
        order = np.argsort(groups, kind="stable")
        keep = np.zeros(len(cells), dtype=bool)
        start = 0
        for (row, col), count in zip(blocks, counts, strict=True):
            ids = order[start:start + count]
            start += count
            name = f"{row}_{col}.npz"
            if name not in self.names or self.day == DAYS[0] and not self.july_calibration_block(row, col):
                continue
            offset, domain = self.tile(name)
            grid = cells[ids] - offset
            usable = ((grid >= 0) & (grid < domain.shape)).all(1)
            if self.day == DAYS[0]:
                blocks = cells[ids] % 512
                usable &= ((blocks >= 32) & (blocks < 480)).all(1)
            q = grid[usable]
            keep[ids[usable]] = domain[q[:, 0], q[:, 1]]
        return keep


def grid_origin(r, project, data, day, original):
    if day == DAYS[0]:
        product = read(project / SCENE_FILES[day])["product"]
        grid = recover_grid(project, data, day, product)
        return grid.origin, grid.zone
    return r.engine.audit.origin(data, day, original), 31


def projected_grid(header, zone):
    match = header.find("ProcessingData/Corner_Coord")
    lat = np.fromstring(match.findtext("Latitude"), sep=" ")
    lon = np.fromstring(match.findtext("Longitude"), sep=" ")
    u, v = COL / 511., ROW / 511.

    def interpolate(c):
        return (1 - v) * ((1 - u) * c[0] + u * c[1]) + v * ((1 - u) * c[3] + u * c[2])

    return utm(interpolate(lon), interpolate(lat), zone)


def cell_indices(world, origin):
    col, row = np.floor((world - origin) / [20., -20.]).astype(int).reshape(-1, 2).T
    return np.column_stack((row, col))


def window_sum(values, width):
    return uniform_filter(values, size=width, mode="constant") * width**2


def contrast_maps(raw, valid):
    def convert(v):
        v = np.where(valid, v, 0.)
        short = window_sum(v, 3)
        ring = window_sum(v, 11) - window_sum(v, 5)
        return short / np.maximum(1., n_small) - ring / np.maximum(1., n_ring)

    count = valid.astype(float)
    n_small = np.rint(window_sum(count, 3))
    n_ring = np.rint(window_sum(count, 11) - window_sum(count, 5))
    power = convert(10 * np.log10(np.maximum(raw[0], 1e-30)).astype(float))
    usable = valid & (n_small >= 5) & (n_ring >= MIN_CONTROL) & (power > 0.)
    responses = (power, convert(raw[1].astype(float)), convert(raw[2].astype(float)))
    return [np.where(usable, q, -np.inf) for q in responses]


def ordered(rows):
    if not len(rows):
        return rows.reshape(-1, 3)
    return rows[np.lexsort((rows[:, 2], rows[:, 1], -rows[:, 0]))]


def nms(rows):
    rows = ordered(rows)
    if not len(rows):
        return rows
    tree = cKDTree(rows[:, 1:])
    active = np.ones(len(rows), dtype=bool)
    kept = []
    for i in range(len(rows)):
        if active[i]:
            kept.append(i)
            active[tree.query_ball_point(rows[i, 1:], 6)] = False
    return rows[kept]


def search(r, project, data, day, original, *, record_real_peaks=None):
    origin, zone = grid_origin(r, project, data, day, original)
    pool = cKDTree(original[:, 1:])
    sea = SeaMask(data, day, r.engine.audit.ordinary)
    folder = data / "azimuth_spectrum_observability" / day
    headers = BASE.source_dir(project, day)
    proposals = {(mode, band): [] for mode in MODES for band in BANDS}
    supported = 0
    chart_count = 0
    for descriptor in sorted(folder.glob("*.npz")):
        if not descriptor.stem.isdigit():
            raise ValueError("Unexpected file in the existing native spectrum cache")
        metadata = ElementTree.parse(headers / f"DB_OPENSAR_VD_{descriptor.stem}.xml").getroot()
        if metadata.findtext("SARData/SARProduct").split("_")[5][:8] != day:
            raise ValueError("A spectrum chart belongs to another development date")
        with np.load(r.engine.audit.ordinary(descriptor), allow_pickle=False) as cache:
            raw = cache["values"]
        if raw.shape != (4, len(GRID), len(GRID)):
            raise ValueError("Unexpected native spectral grid")
        chart_count += 1
        world = projected_grid(metadata, zone)
        cells = cell_indices(world, origin)
        valid = np.isfinite(raw).all(0) & (raw[0] > 0.) & (raw[3] > 0.) & sea.contains(cells).reshape(ROW.shape)
        supported += int(valid.sum())
        fields = contrast_maps(raw, valid)
        for mode, field in zip(MODES, fields, strict=True):
            peak = np.isfinite(field) & (field == maximum_filter(field, size=5, mode="constant", cval=-np.inf))
            xy = cells[peak.ravel()]
            distance = pool.query(xy)[0]
            rows = np.column_stack((field[peak], xy))
            if record_real_peaks is not None and mode == "real_concentration":
                record_real_peaks(rows, fields[0][peak], fields[2][peak])
            proposals[mode, "outer"].append(rows[distance > 10])
            proposals[mode, "collar"].append(rows[(distance > 6) & (distance <= 10)])
    if chart_count == 0:
        raise ValueError("No ordinary existing spectrum charts")
    result = {key: nms(np.vstack(rows)) for key, rows in proposals.items()}
    return result, origin, dict(charts=chart_count, supported_native_chart_cells_with_overlap=supported)


def prepare(r, project, data, day, *, record_real_peaks=None):
    original = r.engine.original(data, day, "full")
    pool, origin, counts = search(r, project, data, day, original, record_real_peaks=record_real_peaks)
    queue = {k: rows[:VERIFY] for k, rows in pool.items()}
    all_rows = np.vstack(list(queue.values()))
    positions, ix = np.unique(all_rows[:, 1:].astype(int), axis=0, return_inverse=True)
    supported = support_only(r, project, data, day, positions)[ix]
    measured, start = {}, 0
    for key, rows in queue.items():
        measured[key] = rows[supported[start:start + len(rows)]]
        start += len(rows)
    diagnostics = {**counts, "proposed": {f"{mode}_{band}": len(v) for (mode, band), v in pool.items()},
                   "verified_short": {f"{mode}_{band}": len(v) for (mode, band), v in measured.items()}}
    print(day, diagnostics, flush=True)
    return original, pool, measured, origin, diagnostics


def cutoffs(early_measurements):
    return {key: dict(active=len(rows) > 0, strictly_above=float(rows[CAP, 0]) if len(rows) > CAP else None)
            for key, rows in early_measurements.items()}


def pick(rows, count, cutoff=None):
    allowed = rows if cutoff is None else rows[rows[:, 0] > cutoff]
    return allowed if len(allowed) <= count else allowed[allowed[:, 0] > allowed[count, 0]]


def activated(rows, rule):
    if not rule["active"]:
        return rows[:0]
    return pick(rows, CAP, rule["strictly_above"])


def joined(rows):
    """Combine disjoint geometric strata and retain common interproposal spacing."""
    return nms(np.vstack(tuple(rows)))


def x_y_reproject(points, zone):
    x, y, z = np.asarray(points).T
    lon = np.rad2deg(np.arctan2(y, x))
    lat = np.rad2deg(np.arctan2(z, np.hypot(x, y)))
    return utm(lon, lat, zone)


def missed_diagnosis(r, project, data, day, geo, old, outside, origin):
    if not outside:
        return dict(no_neighbor=0, nearest_20m_cells_with_VH64x17=0)
    # This truth-centered check is made only after the blind proposals and July lock.
    events = [geo.events[i][1] for i in sorted(outside)]
    old_locations = [geo.positions[geo.order[tuple(row[1:])]] for row in old]
    distances = cKDTree(old_locations).query(events)[0]
    bins = (200., 200 + np.sqrt(2) * 10., 240., 300., 400., 1000., np.inf)
    labels = ("200_to_214.14_m", "214.14_to_240_m", "240_to_300_m", "300_to_400_m", "400_to_1000_m", "over_1000_m")
    by_bin = np.diff(np.searchsorted(np.sort(distances), bins, side="right"))
    locations = cell_indices(x_y_reproject(events, 31), origin)
    present = support_only(r, project, data, day, locations)
    return dict(no_neighbor=len(events), distance_bins=dict(zip(labels, by_bin.tolist(), strict=True)),
                minimum_nearest_original_distance_m=round(float(distances.min()), 1),
                maximum_nearest_original_distance_m=round(float(distances.max()), 1),
                nearest_20m_cells_with_VH64x17=int(present.sum()))


def assessment(r, project, data, day, pack, locked):
    original, proposed, measured, origin, diagnostics = pack
    high = original[original[:, 0] >= r.CUT]
    source = r.engine.audit.references(project, data, day, origin)["full"]
    every = np.vstack((original, *proposed.values()))
    _, keep = np.unique(every[:, 1:], axis=0, return_index=True)
    graph = r.engine.scene_for(every[keep], source, origin)
    base = graph.mark(high)
    all_old = {row[2] for row in graph.mark(original) if row[1] == "tp"}
    outside = graph.ship_ids - graph.potential(graph.order[tuple(row[1:])] for row in original)

    def update(picks):
        additions = picks.copy()
        additions[:, 0] = high[:, 0].min() - 1. - np.arange(len(picks)) / max(1, len(picks))
        labels = graph.mark(np.vstack((high, additions)))
        if labels[:len(base)] != base:
            raise ValueError("Existing original alarms changed during interpolation audit")
        selected = labels[len(base):]
        tally = Counter(row[1] for row in selected)
        new_ship = {row[2] for row in selected if row[1] == "tp"}
        return dict(total=len(additions), roles=dict(tally), matches=tally["tp"],
                    extra=sum(tally[k] for k in ("explicit_nonship", "unmatched", "duplicate")),
                    hits_outside_old_candidate_neighborhood=len(new_ship & outside),
                    hits_not_caught_at_any_original_rank=len(new_ship - all_old))

    def capacity(row_sets):
        augmented = np.vstack((original, *row_sets))
        _, ids = np.unique(augmented[:, 1:], axis=0, return_index=True)
        return BASE.capacity(graph, augmented[ids], np.ones(len(ids), dtype=bool))

    def beyond(rows):
        return len(outside & graph.potential(graph.order[tuple(row[1:])] for row in rows))

    frozen = {mode: update(joined(activated(measured[mode, band], locked[mode, band]) for band in BANDS))
              for mode in MODES}
    # Apply the equal measured query budget in each geometry band. Evaluate the bands separately
    # so a cross-band spacing rule cannot change controls' actual query counts.
    bounds = {band: min(CAP, *(len(measured[mode, band]) for mode in MODES)) for band in BANDS}
    equal = {band: {mode: update(measured[mode, band][:bounds[band]]) for mode in MODES} for band in BANDS}
    geometry = {mode: dict(all_sparse=capacity([proposed[mode, band] for band in BANDS]),
                           shortlisted_real_support=capacity([measured[mode, band] for band in BANDS]),
                           unreachable_references_adjacent_to_all_sparse=beyond(np.vstack([proposed[mode, b] for b in BANDS])),
                           unreachable_references_adjacent_to_supported_shortlist=beyond(np.vstack([measured[mode, b] for b in BANDS])))
                for mode in MODES}
    return dict(scope=diagnostics, original_roles=dict(Counter(row[1] for row in base)),
                original_geometry=capacity([]), geometry=geometry, frozen=frozen,
                equal_measured_query_count=equal, equal_query_caps=bounds,
                no_old_geometric_proposal=missed_diagnosis(r, project, data, day, graph, original, outside, origin))


def emit(path, value, verify):
    contents = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    if verify:
        if contents != path.read_bytes():
            raise ValueError(f"Independent replay disagrees with {path.name}")
    else:
        path.write_bytes(contents)
    return sha256(contents).hexdigest()


def run(project, data, verify=False):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / s) for s in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter/rd_filter.py")))
    early = prepare(r, project, data, DAYS[0])
    locked = cutoffs(early[2])
    lock = dict(july_day=DAYS[0], chronology="blind proposal and support before late roles",
                candidate_admission={f"{k[0]}_{k[1]}": v for k, v in locked.items()},
                early_support=early[-1], formal_confirmation_scored=False,
                protocol_sha256=sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest())
    lock_id = emit(HERE / "lock.json", lock, verify)
    late = {day: assessment(r, project, data, day, prepare(r, project, data, day), locked) for day in DAYS[1:]}
    if sum(x["original_roles"]["tp"] for x in late.values()) != 136 or sum(
            row["no_old_geometric_proposal"]["no_neighbor"] for row in late.values()) != 6:
        raise ValueError("Original scope or known no-proposal count changed")
    if sum(item["original_geometry"] for item in late.values()) != 153:
        raise ValueError("Original geometric ceiling was not reproduced")
    result_id = emit(HERE / "results.json", dict(by_day=late, lock_sha256=lock_id,
                       total_area_km2=3207.8956, formal_confirmation_scored=False), verify)
    if verify:
        emit(HERE / "verification.json", dict(byte_exact={"lock.json": lock_id, "results.json": result_id},
                                             formal_confirmation_scored=False), False)
    print(lock_id, result_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(args.project, args.data, args.verify)
