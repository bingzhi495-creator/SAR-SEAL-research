"""Search finite common historical ocean grids without loading vessel broadcasts."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import psutil
from scipy import ndimage
import shapely
from shapely.geometry import Polygon
from shapely.ops import unary_union

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OLD = [1, 4]
NEW = list(range(7, 35, 3))
CHANNELS = ("rd", "focused", "permuted_rd", "constant")
SETTINGS = ("z4", "one_per_100", "one_per_20")


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def peak_rss_mib():
    m = psutil.Process().memory_info()
    v = getattr(m, "peak_wset", None)
    if v is None:
        import resource
        import sys
        v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    return round(v / 2**20, 2)


def box_sum(a, n):
    p = n // 2
    integral = np.pad(a, ((p+1, p), (p+1, p))).cumsum(0).cumsum(1)
    return integral[n:, n:] + integral[:-n, :-n] - integral[n:, :-n] - integral[:-n, n:]


def ring_sum(a):
    return box_sum(a, 13) - box_sum(a, 5)


def score_grid(a, valid, core, count):
    result = np.full(a.shape, -np.inf)
    if not valid.any():
        return result
    vals = 10 * np.log10(a[valid])
    if np.ptp(vals) == 0:
        return result
    p = np.zeros(a.shape)
    p[valid] = vals - np.median(vals)
    n = np.maximum(count, 1)
    mean = ring_sum(p) / n
    variance = np.maximum(ring_sum(p*p) / n - mean*mean, 0)
    usable = core & (variance > 1e-12)
    result[usable] = (p[usable] - mean[usable]) / np.sqrt(variance[usable])
    return result


def summaries(a):
    if not a.size:
        return None
    return np.round(np.percentile(a, [0, 50, 100]), 4).tolist()


def domain_geometry(xy, core):
    rr, cc = np.nonzero(core)
    if len(rr) == 0:
        return Polygon(), 0.0
    # Vertex (r,c) in 'corners' sits between the four neighbor centers with
    # array indices in [r,r+1] x [c,c+1]. Every retained cell has eight neighbors.
    corners = (xy[:-1, :-1] + xy[:-1, 1:] + xy[1:, :-1] + xy[1:, 1:]) / 4
    coords = np.stack([corners[rr-1, cc-1], corners[rr-1, cc],
                       corners[rr, cc], corners[rr, cc-1]], axis=1)
    assert np.isfinite(coords).all()
    # Work in offsets for a stable shoelace sum.
    delta = coords - coords[:, :1]
    cross = delta[:, :, 0] * np.roll(delta[:, :, 1], -1, axis=1) - delta[:, :, 1] * np.roll(delta[:, :, 0], -1, axis=1)
    native_sum = float(np.abs(cross.sum(axis=1)).sum() / 2)
    area = shapely.coverage_union_all(shapely.polygons(coords))
    if not area.is_valid:
        area = shapely.make_valid(area)
    return area, native_sum


def search_tile(path, group, part_index):
    with np.load(path, allow_pickle=False) as grid:
        mask = grid["mask"]
        xy = np.full((*mask.shape, 2), np.nan)
        xy[mask] = grid["xy"]
        rd, focus = grid["power"], grid["reference"]
    valid = mask & np.isfinite(rd) & (rd > 0) & np.isfinite(focus) & (focus > 0)
    adjacent = ndimage.binary_erosion(valid, structure=np.ones((3, 3)), border_value=0)
    count = ring_sum(valid.astype(np.int32))
    core = adjacent & (count >= 100)
    area, area_sum = domain_geometry(xy, core)
    info = dict(part=path.stem.split("_")[-1], input_cells=int(mask.sum()), common_finite=int(valid.sum()),
                eight_neighbor_interior=int(adjacent.sum()), searched_cells=int(core.sum()),
                native_cell_area_km2=round(area_sum/1e6, 7), outline_km2=round(area.area/1e6, 7))
    for direction, a, b in (("rows", xy[1:], xy[:-1]), ("cols", xy[:,1:], xy[:,:-1])):
        spacings = np.linalg.norm(a - b, axis=2)
        info["adjacent_" + direction + "_m_min_median_max"] = summaries(spacings[np.isfinite(spacings)])
    rng = np.random.default_rng(20240403 + group + part_index)
    shuffled = np.full(rd.shape, np.nan)
    shuffled[valid] = rng.permutation(rd[valid])
    alarms = []
    for channel, a in zip(CHANNELS, (rd, focus, shuffled, np.ones(rd.shape))):
        score = score_grid(a, valid, core, count)
        peaks = core & (score > 0) & (score == ndimage.maximum_filter(score, size=3, mode="constant", cval=-np.inf))
        for r, c in zip(*np.nonzero(peaks)):
            alarms.append((channel, float(score[r,c]), group, part_index, int(r), int(c), *xy[r,c]))
    return area, area_sum, info, alarms


def suppress(candidates):
    accepted, nearby = [], defaultdict(list)
    for point in sorted(candidates, key=lambda p: (-p[1], *p[2:6])):
        x, y = point[-2:]
        ix, iy = math.floor(x / 240), math.floor(y / 240)
        skip = any((x-a)**2 + (y-b)**2 <= 240**2
                   for i in range(ix-1, ix+2) for j in range(iy-1, iy+2) for a,b in nearby.get((i,j), ()))
        if not skip:
            accepted.append(point)
            nearby[ix, iy].append((x, y))
    return accepted


def run(qa):
    start = time.perf_counter()
    groups, upstream = (OLD, ROOT/"marine_observability") if qa else (NEW, ROOT/"denmark_iw3_repeat")
    out = HERE/"private"/("qa" if qa else "new")
    out.mkdir(parents=True, exist_ok=True)
    # Abort before processing if any prescribed group or advertised grid is pending.
    inputs = {}
    for g in groups:
        data = json.loads((upstream/f"blind_{g}_120.json").read_text())
        assert data["group"] == g and data["used_ais"] is False
        src = upstream/"private" if qa else upstream/"private"/str(g)
        parts = sorted((src / f"sea_{p['suffix']}.npz" for p in data["parts"]), key=lambda p:p.name)
        if not all(p.is_file() for p in parts):
            raise FileNotFoundError(f"Incomplete public grid batch for group {g}")
        inputs[g] = parts
    per_group, domains, all_alarms, local_files = [], [], [], {}
    area_ok, max_tile_cells = True, 0
    native_total = 0.
    for g, parts in inputs.items():
        polys, summaries_ = [], []
        for i, path in enumerate(parts):
            poly, native_area, result, alarms = search_tile(path, g, i)
            area_ok &= poly.is_valid and abs(poly.area-native_area) <= max(1e-3, .001*native_area)
            max_tile_cells = max(max_tile_cells, result["searched_cells"])
            native_total += poly.area
            polys.append(poly)
            all_alarms.extend(alarms)
            summaries_.append(result)
        domain = unary_union(polys)
        domains.append(domain)
        part_file = out/f"domain_{g}.wkb"
        part_file.write_bytes(domain.wkb)
        local_files[part_file.name] = sha(part_file)
        per_group.append(dict(group=g, parts=summaries_, group_union_km2=round(domain.area/1e6, 7)))
    combined = unary_union(domains)
    area_ok &= combined.is_valid and combined.area > 0
    area_km = combined.area / 1e6 if area_ok else None
    caps = [math.floor(area_km / x) for x in (100,20)] if area_ok else [max_tile_cells//x for x in (7000,1400)]
    selected, counts = [], {}
    for ci, channel in enumerate(CHANNELS):
        raw = [p for p in all_alarms if p[0] == channel]
        kept = suppress(raw)
        selected_sets = [[p for p in kept if p[1] >= 4], kept[:caps[0]], kept[:caps[1]]]
        counts[channel] = dict(before_nms=len(raw), after_nms=len(kept), settings={})
        for setting, points in zip(SETTINGS, selected_sets):
            idx = SETTINGS.index(setting)
            counts[channel]["settings"][setting] = dict(alarms=len(points),
                per_retained_group={str(g): n for g, n in sorted(Counter(p[2] for p in points).items())})
            selected.extend((ci, idx, p[2], p[-2], p[-1]) for p in points)
    output = out/"blind_positions.npy"
    np.save(output,np.asarray(selected, dtype=np.float64).reshape(-1,5), allow_pickle=False)
    local_files[output.name] = sha(output)
    report = dict(groups=groups, uses_broadcast=False, counts=counts, parts=per_group,
                  summed_searched_native_cells=sum(v["searched_cells"] for s in per_group for v in s["parts"]),
                  combined_exposure_km2=round(area_km,7) if area_km else None,
                  projected_area_verified=bool(area_ok), all_native_area_km2=round(native_total/1e6,7),
                  excess_due_to_within_group_overlaps_km2=round((native_total-sum(d.area for d in domains))/1e6,7),
                  excess_due_to_between_group_overlaps_km2=round((sum(d.area for d in domains)-combined.area)/1e6,7),
                  low_medium_alarm_caps=caps, private_file_commitments=local_files,
                  elapsed_s=round(time.perf_counter()-start,2),process_peak_rss_mib=peak_rss_mib())
    write_json(HERE/("qa_search.json" if qa else "blind_search.json"), report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--qa", action="store_true")
    run(p.parse_args().qa)
