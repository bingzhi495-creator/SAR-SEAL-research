"""Reproduce coarse October powers and preserve their real measured subpoint powers."""

import argparse
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage
from shapely.geometry import shape

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "candidate_suppression_scale"))
import external as ex
sys.path.insert(0, str(ex.PROJECT / "october_independent_pass"))
from map_pass import CACHE as ORIGINAL, centres, intensity, roster
from geometry import GPS_AT_REF, geo, read_orbit
sys.path.insert(0, str(HERE.parent / "norway_aperture_compare"))
from projector import geometry, sample_rows
sys.path.insert(0, str(ex.PROJECT / "denmark_rd_blind_search"))
from search import box_sum
from pyproj import Transformer

DAY = "20241026"
WORK = ex.DATA / HERE.name
PROJ = Transformer.from_crs(4978, 3035, always_xy=True)
ARMS = ("coarse", "subpoint_3", "subpoint_5", "sliding_mean_3", "sliding_mean_5")


def project_power(xyz, power, t, origin, params, orbit, pri):
    points = xyz.reshape(-1, 3)
    response = np.empty(len(points))
    count = np.empty(len(points), dtype="u1")
    for start in range(0, len(points), 768):
        at = slice(start, min(start + 768, len(points)))
        tau, f = geometry(points[at], t, origin, orbit, params["carrier_hz"])
        columns = (tau - params["physical_range_origin_s"]) * params["fs"]
        valid = (columns >= 0) & (columns < power.shape[2] - 1)
        response[at] = sample_rows(power, f, columns, valid, pri)
        count[at] = valid.sum(1)
    return response.reshape(xyz.shape[:2]), count.reshape(xyz.shape[:2])


def expand(raw, mask):
    grid = np.full((2 * mask.shape[0], 2 * mask.shape[1], *raw.shape[2:]), np.nan)
    for j, (dy, dx) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        grid[dy::2, dx::2][mask] = raw[j]
    return grid


def windows(a):
    return (a[:-1, :-1], a[:-1, 1:], a[1:, :-1], a[1:, 1:])


def sea_grid(group, part, xml, coast, poly, clock, packets, power, orb):
    k = part["suffix"]
    url = ("https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/"
           f"GRD/2024/10/26/IW/DV/{xml.parent.name}/measurement/iw-vv.tiff")
    projected = centres(xml, poly, coast, 12, measurement_url=url, intensity_reader=intensity)
    assert projected is not None
    allowed, xyz, focused, _ = projected
    with np.load(ORIGINAL / str(group) / f"sea_{k}.npz", allow_pickle=False) as old:
        mask, old_power, ref, oldxy = (old[x] for x in ("mask", "power", "reference", "xy"))
    assert np.all(~mask | allowed) and np.array_equal(ref[mask], focused[mask])
    xyz = xyz[:, mask[allowed]]
    t, pri, origin = clock
    params = geo(packets, xml, xml.parent / "manifest.safe")
    v, support = project_power(xyz, power, t, origin, params, orb, pri)
    orig = v.mean(axis=0)
    relative_error = float(np.max(np.abs(orig / old_power[mask] - 1)))
    assert relative_error < 1e-11 and (support > 0).all() and (v > 0).all()
    coarse_count = ex.ring_sum(mask.astype(np.int32))
    coarse_core = ndimage.binary_erosion(mask, structure=np.ones((3, 3))) & (coarse_count >= 100)
    assert int(coarse_core.sum()) == part["searched_cells"]
    old_score = ex.score_grid(old_power, mask, coarse_core, coarse_count)
    coarse_rebuilt = np.full(mask.shape, np.nan)
    coarse_rebuilt[mask] = orig
    rebuilt_score = ex.score_grid(coarse_rebuilt, mask, coarse_core, coarse_count)
    assert np.max(np.abs(rebuilt_score[coarse_core] - old_score[coarse_core])) < 1e-9
    # Use the verified original double-precision score to keep any numerical ties unchanged.
    xy = np.full((*mask.shape, 2), np.nan)
    xy[mask] = oldxy
    vector = expand(xyz, mask)
    fine = expand(v, mask)
    longitude_plane = np.column_stack(PROJ.transform(*xyz.reshape(-1, 3).T)[:2]).reshape(*xyz.shape[:2], 2)
    fine_xy = expand(longitude_plane, mask)
    fine_valid = np.isfinite(fine)
    physical_boundary = coarse_core.repeat(2, axis=0).repeat(2, axis=1)
    pooled = np.add.reduce(windows(fine)) / 4
    mid = np.add.reduce(windows(vector)) / 4
    pool_xy = np.stack(PROJ.transform(*mid.transpose(2, 0, 1))[:2], axis=-1)
    assert np.max(np.abs(pooled[::2, ::2][mask] / orig - 1)) < 1e-14
    assert np.allclose(pool_xy[::2, ::2][mask], oldxy, rtol=0, atol=1e-7)
    pool_valid = np.logical_and.reduce(windows(fine_valid))
    pool_boundary = np.logical_and.reduce(windows(physical_boundary))
    eps = np.array([np.linalg.norm(fine_xy[1:] - fine_xy[:-1], axis=2),
                    np.linalg.norm(fine_xy[:, 1:] - fine_xy[:, :-1], axis=2)], dtype=object)
    sampling = [float(np.median(a[np.isfinite(a)])) for a in eps]
    report = dict(coarse_cells=int(coarse_core.sum()), original_max_relative_power_difference=relative_error,
                  physical_range_windows_min=int(support.min()), physical_range_windows_max=int(support.max()),
                  staggered_median_row_col_spacing_m=sampling)
    return (old_score, coarse_core, xy), (fine,fine_valid,physical_boundary,fine_xy), \
        (pooled,pool_valid,pool_boundary,pool_xy), report


def fine_scores(value, measured, allowed):
    # Same nominal outer and inner width as the coarse 13-by-13 minus 5-by-5 ring.
    def ring(a):
        return box_sum(a, 25) - box_sum(a, 9)
    count = ring(measured.astype(np.int32))
    total = 25 ** 2 - 9 ** 2
    core = (allowed & ndimage.binary_erosion(measured, structure=np.ones((3, 3)))
            & (144 * count >= 100 * total))
    z = np.zeros(value.shape)
    log = 10 * np.log10(value[measured])
    z[measured] = log - np.median(log)
    div = np.maximum(count, 1)
    mu = ring(z) / div
    sig2 = ring(z * z) / div - mu * mu
    keep = core & (sig2 > 1e-12)
    score = np.full(value.shape, -np.inf)
    score[keep] = (z[keep] - mu[keep]) / np.sqrt(sig2[keep])
    return score, keep


def proposals(group, part, score, core, xy, size):
    chosen = core & (score > 0)
    chosen &= score == ndimage.maximum_filter(score, size=size, mode="constant", cval=-np.inf)
    r, c = np.nonzero(chosen)
    return np.column_stack((np.full(len(r), group), np.full(len(r), part),
                            r, c, xy[r, c, 0], xy[r, c, 1], score[r, c]))


def map_group(group, retain_means=False):
    meta, _ = ex.domain(DAY)
    entries = {v["group"]: v["parts"] for v in meta["parts"]}
    assert group in meta["groups"] and not meta["uses_broadcast"]
    src = ex.DATA / "october_echo_intake" / "private"
    if group != 1:
        src = src / "groups" / str(group)
    power = np.load(src / f"power_{group}.npy", mmap_mode="r", allow_pickle=False)
    packets = ex.read(src / "timing.json")
    t = np.array([x["coarse_time"] + x["fine_time"] - GPS_AT_REF for x in packets])
    assert len(t) == 1410 and np.all(np.diff(t) > 0)
    start = np.arange(0, len(t) - 63, 16)
    assert power.shape[:2] == (len(start), 64) == (85,64)
    pri = packets[0]["pri"]
    clock = ((t[start] + t[start+63]) / 2, pri, pri * packets[0]["rank"] + packets[0]["swst"])
    orb = read_orbit(ORIGINAL / (ORIGINAL / "orbit_name.txt").read_text().strip())
    roster_, ocean = roster()
    poly = shape(roster_[group]["geometry"])
    coast = poly.intersection(ocean)
    annotations = {path.parent.name[-4:]: path for path in (ORIGINAL / "official_xml").glob("*/annotation_vv.xml")}
    work = WORK / str(group)
    work.mkdir(exist_ok=True, parents=True)
    arrays = {k: [] for k in ARMS}
    reports = {}
    for i, part in enumerate(entries[group]):
        k = part["suffix"]
        coarse, samples, means, report = sea_grid(group, part, annotations[k], coast, poly, clock, packets, power, orb)
        if retain_means:
            # Derived overlapping linear powers only. This optional local cache never
            # updates the previously registered lists or any source arrays.
            np.savez_compressed(work / f"means_{k}.npz", power=means[0], valid=means[1],
                                eligible=means[2], xy=means[3])
            continue
        arrays["coarse"].append(proposals(group, i, *coarse, 3))
        for method, values in (("subpoint", samples), ("sliding_mean", means)):
            score, core = fine_scores(*values[:3])
            report[method + "_core"] = int(core.sum())
            for width in (3, 5):
                arrays[f"{method}_{width}"].append(proposals(group, i, score, core, values[3], width))
        reports[k] = report
    if retain_means:
        print(group, "derived overlapping means retained", flush=True)
        return
    np.savez_compressed(work / "peaks.npz", **{k:np.vstack(v) for k,v in arrays.items()})
    ex.save(HERE / f"group_{group}.json", dict(groups=reports, uses_broadcast=False))
    print(group, {k:sum(len(a) for a in v) for k,v in arrays.items()}, flush=True)


def freeze():
    meta, _ = ex.domain(DAY)
    rows = {k: [] for k in ARMS}
    for g in meta["groups"]:
        with np.load(WORK / str(g) / "peaks.npz") as z:
            for k in ARMS:
                rows[k].append(z[k])
    path = WORK / "frozen.npz"
    out, counts = {}, {}
    for k in ARMS:
        a = np.vstack(rows[k])
        keep = ex.suppress(a, a[:, -1], 240)
        out[k] = ex.loc_score(a, keep, a[:, -1])
        counts[k] = dict(before=len(a), after=len(keep))
    peer = ex.CACHE / f"peaks_{DAY}.npz"
    with np.load(peer) as z:
        np.testing.assert_array_equal(out["coarse"], z["hard240"])
    np.savez_compressed(path, **out)
    ex.save(HERE / "frozen.json", dict(caps=dict(low=56, medium=280), private_checksum=ex.sha(path),
        area_km2=meta["combined_exposure_km2"], coarse_cells=meta["summed_searched_native_cells"],
        reconstructed_classical_matches_exactly=True, used_reference=False, counts=counts))


def assess():
    lock = ex.read(HERE / "frozen.json")
    path = WORK / "frozen.npz"
    assert ex.sha(path) == lock["private_checksum"] and not lock["used_reference"]
    refs = ex.ordinary_references(DAY)
    with np.load(path) as z:
        result = {k:ex.evaluate(z[k], refs, lock["caps"]) for k in ARMS}
    assert len(refs) == 14
    ex.save(HERE / "results.json", dict(registration=lock["private_checksum"], references=len(refs),
        area_km2=lock["area_km2"], bounds_are_not_identity_complete=True, modes=result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("map", "retain", "freeze", "assess"))
    p.add_argument("--group", type=int)
    args = p.parse_args()
    if args.stage in ("map", "retain"):
        map_group(args.group, retain_means=args.stage == "retain")
    else:
        (freeze if args.stage == "freeze" else assess)()
