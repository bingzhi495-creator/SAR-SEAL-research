"""Test azimuth-shaped focus confirmation on the unchanged ordinary West RD pool."""
import argparse
from hashlib import sha256
import json
from math import ceil
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
EARLY = ("20200719", "20200724")
LATE = ("20200824", "20200910")
ARMS = ("original", "along_azimuth", "equal_cell_circle", "rotated_azimuth")
PRODUCTS = {
    "20200719": (32632, "S1B_IW_SLC__1SDV_20200719T055553_20200719T055620_022536_02AC5E_ABAE"),
    "20200724": (32631, "S1A_IW_SLC__1SDV_20200724T053002_20200724T053032_033592_03E4A8_F5D5"),
    "20200824": (32631, "S1A_IW_SLC__1SDV_20200824T052155_20200824T052225_034044_03F3B6_EA99"),
    "20200910": (32631, "S1A_IW_SLC__1SDV_20200910T053004_20200910T053034_034292_03FC65_1F7A"),
}
FILES = ("lock.json", "results.json")
GRID_M = 20.
AXES_M = (320., 80.)
CELLS = 197
MIN_FRACTION = .9
DEDUCT = .5
PAD = 20


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)+"\n",
                    newline="\n", encoding="utf8")


def axis_heading(project, ordinary, day):
    from pyproj import Transformer

    zone, product = PRODUCTS[day]
    to_xy = Transformer.from_crs(4326, zone, always_xy=True)
    pair, sources = [], {}
    for iw in ("IW1", "IW2", "IW3"):
        path = ordinary(project/"engineering_local/safe_annotations"/product/f"{iw}.xml")
        xml = ET.parse(path)
        points = xml.findall(".//geolocationGridPoint")
        pixels = sorted({int(node.findtext("pixel")) for node in points})
        selected = sorted((p for p in points if int(p.findtext("pixel")) == pixels[len(pixels)//2]),
                          key=lambda p: int(p.findtext("line")))
        lon, lat = [np.array([float(node.findtext(label)) for node in (selected[0], selected[-1])])
                    for label in ("longitude", "latitude")]
        east, north = to_xy.transform(lon, lat)
        direction = np.array((east[1]-east[0], north[1]-north[0]))
        assert np.linalg.norm(direction) > 10000.
        pair.append(direction / np.linalg.norm(direction))
        sources[iw] = digest(path)
    average = np.mean(pair, axis=0)
    heading = average/np.linalg.norm(average)
    extreme = float(np.rad2deg(np.arccos(np.clip(np.min(np.asarray(pair)@heading), -1., 1.))))
    assert extreme < 1.
    return heading, dict(utm_epsg=zone, nominal_azimuth_clockwise_from_north_deg=
                         float(np.rad2deg(np.arctan2(heading[0], heading[1])) % 360.),
                         max_beam_deviation_deg=extreme, annotation_sha256=sources)


def stencils(axis):
    yy, xx = np.mgrid[-PAD:PAD+1, -PAD:PAD+1]
    half = (yy > 0) | ((yy == 0) & (xx > 0))
    rc = np.column_stack((yy[half], xx[half]))
    ground = GRID_M*np.column_stack((rc[:, 1], -rc[:, 0]))

    def centered_selection(metrics):
        ordering = np.lexsort((rc[:, 1], rc[:, 0], metrics))
        chosen = rc[ordering[:(CELLS-1)//2]]
        return np.vstack(([[0, 0]], chosen, -chosen))

    alignment = ground @ axis
    across = ground @ np.array([-axis[1], axis[0]])
    aligned = centered_selection((alignment/AXES_M[0])**2+(across/AXES_M[1])**2)
    circle = centered_selection(np.square(ground).sum(axis=1))
    orthogonal = np.column_stack((aligned[:, 1], -aligned[:, 0]))
    for item in (aligned, circle, orthogonal):
        assert len(np.unique(item, axis=0)) == CELLS
        assert int(abs(item).max()) < PAD
    return dict(along_azimuth=aligned, equal_cell_circle=circle, rotated_azimuth=orthogonal)


def check():
    sample = stencils(np.array([0., -1.]))
    assert np.array_equal(sample["rotated_azimuth"], sample["along_azimuth"][:, [1, 0]]*[1, -1])
    assert np.max(np.abs(sample["along_azimuth"][:, 0])) > np.max(np.abs(sample["along_azimuth"][:, 1]))
    for array in sample.values():
        assert set(map(tuple, array)) == set(map(tuple, -array))


def actual_plane(data, day, ordinary):
    root = data/"dense_polar_channels"/day
    meta = json.loads(ordinary(root/"grid.json").read_bytes())
    tiles = {}
    for name in meta["files"]:
        with np.load(ordinary(root/name), allow_pickle=False) as f:
            r0, c0 = f["offset"]
            sr, sc, h, w = f["core"]
            row, col = int(r0+sr), int(c0+sc)
            mask = f["domain"][sr:sr+h, sc:sc+w].copy()
        assert row % 512 == col % 512 == 0
        if day in EARLY:
            address = f"{day}/{row//512}/{col//512}".encode()
            if int.from_bytes(sha256(address).digest()[:4], "big") % 3 != 0:
                continue
            rr, cc = np.ogrid[:h, :w]
            mask &= (rr >= 32) & (rr < 480) & (cc >= 32) & (cc < 480)
        tiles[(row, col)] = mask
    beginning = np.asarray(list(tiles))
    end = beginning + np.asarray([mask.shape for mask in tiles.values()])
    lo, hi = beginning.min(axis=0)-PAD, end.max(axis=0)+PAD
    plane = np.zeros(tuple(hi-lo), dtype=bool)
    expected = 0
    for start, part in tiles.items():
        r, c = np.asarray(start)-lo
        h, w = part.shape
        plane[r:r+h, c:c+w] = part
        expected += int(part.sum())
    assert plane.sum() == expected
    prior = json.loads((PUBLIC/"paired_dense_teacher"/f"scan_{day}.json").read_bytes())
    assert expected == prior["cells"]
    return plane, lo


def neighborhood_counts(plane, points, relative):
    answer = np.empty(len(points), dtype=int)
    for begin in range(0, len(points), 1024):
        sl = slice(begin, begin+1024)
        row, col = (points[sl, None, :]+relative).transpose(2, 0, 1)
        assert (np.min(row) >= 0 and np.max(row) < plane.shape[0]
                and np.min(col) >= 0 and np.max(col) < plane.shape[1])
        answer[sl] = plane[row, col].sum(axis=1)
    return answer


def vectors(r, project, data, day, cutoff):
    ordinary = r.engine.audit.ordinary
    axis, heading = axis_heading(project, ordinary, day)
    windows = stencils(axis)
    domain, lo = actual_plane(data, day, ordinary)
    with np.load(ordinary(data/"paired_dense_teacher"/f"{day}_calls.npz"), allow_pickle=False) as f:
        base, focus = f["ordinary"], f["focused_teacher"]
    np.testing.assert_array_equal(r.engine.original(data, day, "full"), base)
    assert np.isfinite(base).all() and np.isfinite(focus).all()
    focus_idx = focus[focus[:, 0] >= cutoff, 1:]
    rd = base[:, 1:].astype(int)-lo
    foci = focus_idx.astype(int)-lo
    np.testing.assert_array_equal(base[:, 1:].astype(int), base[:, 1:])
    np.testing.assert_array_equal(focus_idx.astype(int), focus_idx)
    assert domain[tuple(rd.T)].all() and domain[tuple(foci.T)].all()
    marks = np.zeros_like(domain)
    marks[tuple(foci.T)] = True
    measured = {arm: neighborhood_counts(domain, rd, off) for arm, off in windows.items()}
    seen = {arm: neighborhood_counts(marks, rd, off) > 0 for arm, off in windows.items()}
    common = np.logical_and.reduce([items >= ceil(CELLS*MIN_FRACTION) for items in measured.values()])
    existing = base[:, 0] >= r.CUT
    coverage = dict(
        original_candidates=len(base), original_above_high=int(existing.sum()), fixed_focus_proposals=len(foci),
        common_support=int(common.sum()), common_support_above_high=int((common & existing).sum()),
        common_actual_coverage_fraction_ge=MIN_FRACTION, heading=heading,
        axes_semiwidth_m=AXES_M, footprint_cells=CELLS,
        per_arm={arm: dict(
            supported_cells_mean=float(measured[arm][common].mean()),
            confirmed_common=int((seen[arm]&common).sum()),
            confirmed_common_above_high=int((seen[arm]&common&existing).sum()),
            same_as_circle_in_common=int(((seen[arm] == seen["equal_cell_circle"]) & common).sum()))
            for arm in windows})
    changed = {"original": base}
    for arm in windows:
        copy = base.copy()
        suppress = common & ~seen[arm]
        copy[suppress, 0] -= DEDUCT
        np.testing.assert_array_equal(copy[:, 1:], base[:, 1:])
        np.testing.assert_array_equal(copy[~suppress], base[~suppress])
        assert np.all(copy[:,0] <= base[:,0])
        changed[arm] = copy
        coverage["per_arm"][arm]["demoted_across_original_high"] = int((existing & (copy[:, 0]<r.CUT)).sum())
    return base, changed, coverage, seen, common


def original_roles(graph, calls, seen, common, threshold):
    names = ("tp", "explicit_nonship", "unmatched", "duplicate", "ignored")
    high = calls[:, 0] >= threshold
    role = np.full(len(calls), "", dtype="<U18")
    for score, kind, _, idx in graph.mark(calls[high]):
        assert score == calls[idx, 0]
        role[idx] = kind
    return {name: dict(eligible=int((common & (role == name)).sum()),
                       by_geometry={arm: int((present & common & (role == name)).sum())
                                    for arm, present in seen.items()}) for name in names}


def run(project, data, output):
    check()
    sys.path[:0] = [str(project/key) for key in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC/"rd_native_spectral_filter/rd_filter.py")))
    cfar = SimpleNamespace(**runpy.run_path(str(PUBLIC/"west_joshi_rd_cfar_baseline/cfar.py")))
    api = r.engine.earlier_score
    focus_lock = PUBLIC/"paired_dense_teacher/thresholds.json"
    focus_cut = json.loads(focus_lock.read_bytes())["locks"]["focused_teacher"]["cal_recall80"]

    def dates(days):
        coverage, identity = {}, {}
        ranks = {arm: {} for arm in ARMS}
        for day in days:
            calls, corrected, coverage[day], seen, common = vectors(r, project, data, day, focus_cut)
            graph, _, _ = cfar.attach(r, data, project, day, "full", (calls, calls, None), day in EARLY)
            for arm in ARMS:
                ranks[arm][day] = graph.mark(corrected[arm])
            identity[day] = original_roles(graph, calls, seen, common, r.CUT)
            print(day, coverage[day]["common_support"], "/", len(calls), flush=True)
        return {arm: r.engine.rank_inputs(marks) for arm, marks in ranks.items()}, coverage, identity

    n, area = r.engine.EXPECTED_TRAIN_AND_LOCK
    cal, support, source_roles = dates(EARLY)
    keys = ("cal_recall80", "cal_strict", "area_precision90")
    thresholds = {}
    for arm, ranking in cal.items():
        cuts = api.summarize(ranking, n, area)
        thresholds[arm] = {k: api.snapshot(ranking, cuts[k], n, area) for k in keys}
    assert thresholds["original"]["cal_recall80"]["threshold"] == r.CUT
    strict = thresholds["original"]["cal_strict"]["threshold"]
    lock = output/"lock.json"
    write(lock, dict(area_km2=area, references=n, source_roles=source_roles,
                     coverage=support, thresholds=thresholds, focus_cnn_cut=focus_cut,
                     same_day_focus_required=True, ref_on_edited_position_used=False,
                     original_high=r.CUT, original_strict=strict, deductions=DEDUCT,
                     source_focus_lock_sha256=digest(focus_lock), protocol_sha256=digest(HERE/"PROTOCOL_ZH.md"),
                     reference_late_used_before_freeze=False, formal_confirmation_scored=False))
    print("July-only thresholds locked for all four candidate scores.", flush=True)

    late, target_support, original_known = dates(LATE)
    area, n = r.engine.SCOPES["full"]
    assert sum(q["original_candidates"] for q in target_support.values()) == 30606
    summary = {}
    for arm, ordering in late.items():
        picked = api.summarize(ordering, n, area)
        _, target = cfar.prefix_metrics(ordering, ceil(.8*n))
        summary[arm] = dict(
            original_high=api.snapshot(ordering, r.CUT, n, area),
            original_strict=api.snapshot(ordering, strict, n, area),
            july_locked={k: (api.snapshot(ordering, row["threshold"], n, area) if row else None)
                          for k, row in thresholds[arm].items()},
            late_same132=api.snapshot(ordering, target, n, area),
            late_area=api.snapshot(ordering, picked["area"], n, area),
            late_area_precision90=api.snapshot(ordering, picked["area_precision90"], n, area))
    orig = summary["original"]
    assert (orig["original_high"]["tp"], orig["original_high"]["fp"], orig["late_same132"]["fp"]) == (136,631,370)
    write(output/"results.json", dict(
        reference_ships=n, actual_area_km2=area, evaluated_candidates=30606, late_summary=summary,
        known_at_common_original_high=original_known, coverage=target_support,
        lock_sha256=digest(lock), formal_confirmation_scored=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", type=Path)
    cli.add_argument("data", type=Path)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if not args.verify and any((HERE/f).exists() for f in FILES):
        raise FileExistsError("Preserve the verified orientation confirmation trial.")
    with TemporaryDirectory(prefix="azimuth_focus_", dir=HERE) as p:
        out = Path(p)
        run(args.project, args.data, out)
        if args.verify:
            matched = {}
            for f in FILES:
                if (out/f).read_bytes() != (HERE/f).read_bytes():
                    raise ValueError(f"Independent replay differed in {f}")
                matched[f] = digest(HERE/f)
            write(HERE/"verification.json", dict(byte_exact=matched, formal_confirmation_scored=False))
        else:
            for f in FILES:
                (out/f).replace(HERE/f)
