"""Measure the proposal ceiling of the already scored historical October intensity rule."""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for folder in ("denmark_rd_blind_search", "october_reference_scoring", "tools_local"):
    sys.path.insert(0, str(ROOT / folder))
from pyproj import Transformer
from score import collect, match, read_instrument, read_manifest, references
from search import ring_sum, score_grid, suppress


def candidates(cache, meta):
    peaks = {"rd": [], "focused": []}
    grids = []
    for group in meta["groups"]:
        grid = json.loads((ROOT / "october_independent_pass" / f"grid_{group}.json").read_text())
        for part_index, part in enumerate(sorted(grid["parts"], key=lambda x: x["suffix"])):
            with np.load(cache / str(group) / f"sea_{part['suffix']}.npz", allow_pickle=False) as z:
                mask = z["mask"]
                xy = np.full((*mask.shape, 2), np.nan)
                xy[mask] = z["xy"]
                maps = {"rd": z["power"], "focused": z["reference"]}
            valid = mask.copy()
            for values in maps.values():
                valid &= np.isfinite(values) & (values > 0)
            count = ring_sum(valid.astype(np.int32))
            core = ndimage.binary_erosion(valid, np.ones((3, 3))) & (count >= 100)
            grids.append(np.column_stack((np.full(core.sum(), group), xy[core])))
            for name, values in maps.items():
                score = score_grid(values, valid, core, count)
                highest = ndimage.maximum_filter(score, 3, mode="constant", cval=-np.inf)
                rows, cols = np.where(core & (score > 0) & (score == highest))
                peaks[name].extend((name, float(score[r, c]), group, part_index, int(r), int(c),
                                    *xy[r, c]) for r, c in zip(rows, cols))
    return np.concatenate(grids), peaks


def edges_by_rank(points, refs, radius):
    ranked_edges = [[] for _ in refs]
    for group in np.unique(points[:, 0]):
        indices = np.flatnonzero(points[:, 0] == group)
        tree = cKDTree(points[indices, 1:])
        for row, positions in enumerate(refs.values()):
            if group in positions:
                nearby = tree.query_ball_point(positions[group], radius)
                ranked_edges[row].extend((indices[nearby] + 1).tolist())
    return [sorted(edges) for edges in ranked_edges]


def cardinality(edges, limit):
    """Assign each ship and each proposal at most once by augmenting paths."""
    owner = {}

    def visit(ship, visited):
        for rank in edges[ship]:
            if rank > limit:
                break
            if rank in visited:
                continue
            visited.add(rank)
            if rank not in owner or visit(owner[rank], visited):
                owner[rank] = ship
                return True
        return False

    for ship in range(len(edges)):
        visit(ship, set())
    return len(owner)


def stage_coverage(points, refs):
    counts = {}
    for radius in (120, 240):
        edges = edges_by_rank(points, refs, radius)
        counts[str(radius)] = cardinality(edges, len(points))
        # Non-neighbors cannot take part in a feasible matching. Recompute
        # the assignments independently on the union of all neighbor rows.
        ids = sorted({i - 1 for row in edges for i in row})
        count, _ = match(points[ids], refs, radius)
        assert count == counts[str(radius)]
    return dict(reports=len(points), reference_matches=counts)


def audit(ranked, refs, channel, frozen):
    points = np.asarray([(p[2], *p[-2:]) for p in ranked])
    cap = len(frozen[channel + "_capped"])
    assert np.array_equal(frozen[channel + "_capped"], points[:cap])
    cut = len(frozen[channel + "_z4"])
    assert np.array_equal(frozen[channel + "_z4"], points[np.array([p[1] >= 4 for p in ranked])])
    results = {}
    for radius in (120, 240):
        edges = edges_by_rank(points, refs, radius)
        limits = sorted(set([cap, cut, min(10 * cap, len(points)), len(points)]))
        counts = {n: cardinality(edges, n) for n in limits}
        for n in limits:
            original, _ = match(points[:n], refs, radius)
            assert counts[n] == original
        target = math.ceil(.8 * len(refs))
        first = None
        if counts[len(points)] >= target:
            lo, hi = 0, len(points)
            while lo < hi:
                mid = (lo + hi) // 2
                if cardinality(edges, mid) >= target:
                    hi = mid
                else:
                    lo = mid + 1
            first = lo
            assert cardinality(edges, first - 1) < target <= cardinality(edges, first)
        results[str(radius)] = dict(hits_by_total_proposal_count=counts, max_reference_hits=counts[len(points)],
                                    minimum_reports_for_80_percent_of_references=first)
    return dict(candidate_count=len(points), capped_alarms=cap, absolute_z4_alarms=cut, by_radius_m=results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    cache = args.data_root / "october_independent_pass/private"
    manifest = ROOT / "october_independent_pass/blind.json"
    meta, domains, frozen, area = read_manifest(manifest, cache)
    grids, all_peaks = candidates(cache, meta)
    instrument = read_instrument(args.data_root / "october_focus_reference/private/matched_bursts.geojson", meta["groups"])
    archive = args.data_root / "independent_pass_inventory/catalog_cache/aisdk-2024-10-26.zip"
    tracks, crc, row_count = collect(archive, [t for _, t in instrument.values()])
    refs, cohort = references(tracks, instrument, domains, Transformer.from_crs(4326,3035,always_xy=True).transform)
    frozen_results = json.loads((ROOT / "october_reference_scoring/results.json").read_text())
    assert (crc, row_count, cohort) == (frozen_results["day_archive_crc32"], frozen_results["rows_streamed"], frozen_results["cohort"])
    result = dict(area_km2=area, reference_count=len(refs), retrospective=True,
                  all_searched_grid_centres=stage_coverage(grids, refs), methods={})
    for channel, peaks in all_peaks.items():
        ranked = suppress(peaks)
        report = audit(ranked, refs, channel, frozen)
        report["all_positive_local_peaks_before_suppression"] = stage_coverage(
            np.asarray([(p[2], *p[-2:]) for p in peaks]), refs)
        for radius in (120, 240):
            for key, count in (("capped", report["capped_alarms"]), ("z4", report["absolute_z4_alarms"])):
                original = frozen_results["methods"][channel + "_" + key][f"within_{radius}m"]["reference_matches"]
                assert report["by_radius_m"][str(radius)]["hits_by_total_proposal_count"][count] == original
        result["methods"][channel] = report
    (HERE / "coverage.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
