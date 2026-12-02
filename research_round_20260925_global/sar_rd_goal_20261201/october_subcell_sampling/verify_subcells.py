"""Independent audit of cached October subpoint alarms, edge loss and score totals."""
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import minimum_filter, uniform_filter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
import shapely

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "candidate_suppression_scale"))
import external as ext  # Only historical admission/paths reused, not peak/match code.

GROUPS = (1, 4, 7, 10, 13, 16, 19)
ARMS = ("coarse", "subpoint_3", "subpoint_5", "sliding_mean_3", "sliding_mean_5")
ORDINARY = ext.DATA / HERE.name
ORIGINAL = ext.DATA / "october_independent_pass" / "private"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def box(values, width):
    return np.rint(uniform_filter(values.astype(float), width, mode="constant")
                   * width ** 2).astype(np.int32)


def core(values, permitted, outer, inner):
    ring = box(values, outer) - box(values, inner)
    return (permitted & minimum_filter(values, 3, mode="constant", cval=0)
            & (144 * ring >= 100 * (outer ** 2 - inner ** 2)))


def quartet(mask):
    return np.lib.stride_tricks.sliding_window_view(mask, (2, 2)).all(axis=(-1, -2))


def suppress(rows):
    order = np.lexsort((rows[:, 3], rows[:, 2], rows[:, 1], rows[:, 0], -rows[:, 6]))
    bins = defaultdict(list)
    keep = []
    for i in order:
        x, y = rows[i, 4:6]
        a, b = math.floor(x / 240), math.floor(y / 240)
        if any((x-p)**2 + (y-q)**2 <= 240**2
               for aa in (a-1, a, a+1) for bb in (b-1, b, b+1)
               for p, q in bins.get((aa, bb), ())):
            continue
        bins[a, b].append((x, y))
        keep.append(i)
    return rows[keep][:, [0, 4, 5, 6]]


def verify_masks(meta):
    proposals = {k: [] for k in ARMS}
    polygons, details = {}, []
    outside = {k: 0 for k in ARMS}
    coarse_cells = pb_cells = pc_cells = 0
    for entry in meta["parts"]:
        g = entry["group"]
        report = read(HERE / f"group_{g}.json")
        assert report["uses_broadcast"] is False
        file = ORIGINAL / f"domain_{g}.wkb"
        geometry = file.read_bytes()
        assert hashlib.sha256(geometry).hexdigest() == meta["private_file_commitments"][file.name]
        poly = shapely.from_wkb(geometry)
        polygons[g] = poly
        assert poly.is_valid and abs(poly.area / 1e6 - entry["group_union_km2"]) < 1e-7
        shapely.prepare(poly)
        with np.load(ORDINARY / str(g) / "peaks.npz", allow_pickle=False) as detected:
            arrays = {k: detected[k] for k in ARMS}
        for k, arr in arrays.items():
            assert (arr[:, 0] == g).all() and np.isfinite(arr).all() and (arr[:, 6] > 0).all()
            outside[k] += int((~shapely.intersects_xy(poly, arr[:, 4], arr[:, 5])).sum())
            proposals[k].append(arr)
        for idx, part in enumerate(entry["parts"]):
            suffix = part["suffix"]
            item = report["groups"][suffix]
            with np.load(ORIGINAL / str(g) / f"sea_{suffix}.npz", allow_pickle=False) as z:
                m = z["mask"]
                for key in ("power", "reference"):
                    vals = z[key][m]
                    assert np.isfinite(vals).all() and (vals > 0).all()
                xy = np.full((*m.shape, 2), np.nan)
                xy[m] = z["xy"]
            coarse = core(m, m, 13, 5)
            measured = m.repeat(2, axis=0).repeat(2, axis=1)
            allowed = coarse.repeat(2, axis=0).repeat(2, axis=1)
            pb = core(measured, allowed, 25, 9)
            pc = core(quartet(measured), quartet(allowed), 25, 9)
            c, p, s = (int(v.sum()) for v in (coarse, pb, pc))
            assert (c, p, s) == (part["searched_cells"], item["subpoint_core"], item["sliding_mean_core"])
            assert c == item["coarse_cells"] and c*4 >= p and c*4 >= s
            for k, arr in arrays.items():
                loc = arr[arr[:, 1] == idx]
                rr, cc = loc[:, 2:4].astype(int).T
                eligible = coarse if k == "coarse" else (pb if k.startswith("subpoint") else pc)
                assert eligible[rr, cc].all()
                if k == "coarse":
                    np.testing.assert_array_equal(xy[rr, cc], loc[:, 4:6])
            for family in ("subpoint", "sliding_mean"):
                w3, w5 = (arrays[f"{family}_{n}"] for n in (3, 5))
                assert set(map(tuple, w5[w5[:,1] == idx])).issubset(set(map(tuple, w3[w3[:,1] == idx])))
            coarse_cells += c
            pb_cells += p
            pc_cells += s
            details.append(dict(group=g, part=idx, coarse=c, subpoint=p, sliding_mean=s,
                                potential_quarter_cell_centres=4*c, subpoint_lost=4*c-p,
                                sliding_lost=4*c-s))
    area = shapely.union_all(list(polygons.values())).area / 1e6
    assert abs(area - meta["combined_exposure_km2"]) < 1e-7
    assert coarse_cells == meta["summed_searched_native_cells"]
    return proposals, dict(parts=details, coarse_cells=coarse_cells, subpoint_cells=pb_cells,
        sliding_cells=pc_cells, potential_quarter_centres=4*coarse_cells, original_union_km2=area,
        candidate_centres_outside_corresponding_original_strip_before_suppression=outside,
        independently_measured_fine_arm_unique_area_km2=None,
        area_scope="The verified polygon union is the original exposure. Per-arm qualified centres are counted with repeated observations; they are not unique area.")


def distances(rows, references):
    d = np.full((len(references), len(rows)), np.inf)
    for i, contacts in enumerate(references):
        for g, xy in contacts.items():
            mask = rows[:, 0] == g
            d[i, mask] = np.hypot(*(rows[mask, 1:3] - xy).T)
    return d


def first_prefix(d, radius, target=12):
    # Cardinality is monotone as ranked alerts are appended. Restrict binary
    # search to prefixes where a new graph edge actually appears.
    edges = d <= radius
    ranks = np.flatnonzero(edges.any(0)) + 1
    small = edges[:, ranks-1]
    def hits(n):
        if n == 0:
            return 0
        return int((maximum_bipartite_matching(csr_matrix(small[:, :n]), perm_type="column") >= 0).sum())
    if hits(len(ranks)) < target:
        return None
    low, high = 0, len(ranks)
    while high-low > 1:
        mid = (low+high)//2
        if hits(mid) < target:
            low = mid
        else:
            high = mid
    assert hits(high-1) < target and hits(high) == target
    return int(ranks[high-1])


def matching(points, references, n, r):
    edges = points[:, :n] <= r
    edges = edges[:, edges.any(0)]
    def card(graph):
        if not graph.size:
            return 0
        return int((maximum_bipartite_matching(csr_matrix(graph), perm_type="column") >= 0).sum())
    m = card(edges)
    # Mandatory references belong to every maximum-cardinality matching, so
    # m minus their count is independent of which maximum matching is returned.
    mandatory = sum(card(np.delete(edges, i, axis=0)) < m for i in range(len(references)))
    return dict(matches=m, misses=len(references)-m, unassociated=n-m,
                ambiguous_matched_identity_count=m-mandatory)


def run():
    required = [HERE / f"group_{g}.json" for g in GROUPS]
    required += [HERE / "frozen.json", HERE / "results.json", ORDINARY / "frozen.npz"]
    if any(not path.is_file() for path in required):
        raise SystemExit("Awaiting all registered groups and the completed score and lock.")
    assert __debug__, "Verification requires assertions enabled"
    lock, outcomes = read(HERE / "frozen.json"), read(HERE / "results.json")
    meta = read(ext.PROJECT / "october_independent_pass" / "domain.json")
    assert tuple(meta["groups"]) == GROUPS and meta["source_crs"] == "EPSG:3035"
    digest = hashlib.sha256((ORDINARY / "frozen.npz").read_bytes()).hexdigest()
    assert digest == lock["private_checksum"] == outcomes["registration"]
    assert not lock["used_reference"] and not meta["uses_broadcast"]
    proposed, area = verify_masks(meta)
    assert area["coarse_cells"] == lock["coarse_cells"]
    assert abs(area["original_union_km2"] - lock["area_km2"]) < 1e-7
    assert outcomes["area_km2"] == lock["area_km2"]
    assert lock["caps"] == dict(low=int(lock["area_km2"]//100),medium=int(lock["area_km2"]//20))
    prev = read(HERE.parent / "candidate_suppression_scale" / "external.json")["dates"]["20241026"]["methods"]["hard240"]
    # The same vetted historical public civil day reader returns anonymous
    # projected references in memory. No reference position or identity is written.
    refs = list(ext.ordinary_references("20241026").values())
    assert len(refs) == outcomes["references"] == 14
    stats, prefixes = {}, {}
    with np.load(ORDINARY / "frozen.npz", allow_pickle=False) as saved:
        for arm in ARMS:
            expected = outcomes["modes"][arm]
            raw = np.concatenate(proposed[arm])
            a = suppress(raw)
            np.testing.assert_array_equal(a, saved[arm])
            assert lock["counts"][arm] == dict(before=len(raw), after=len(a))
            if arm == "coarse":
                with np.load(ext.CACHE / "peaks_20241026.npz", allow_pickle=False) as prev_xy:
                    np.testing.assert_array_equal(prev_xy["hard240"], a)
            d = distances(a, refs)
            prefixes[arm] = {str(r): first_prefix(d, r) for r in (200, 240)}
            nearest = d.min(axis=1)
            bins = np.bincount(np.digitize(nearest, (120,200,240,360), right=True), minlength=5).tolist()
            assert bins == expected["all"]["nearest_same_burst_bins_0_120_200_240_360_above"]
            entries = {}
            for rule, n in dict(low=lock["caps"]["low"], medium=lock["caps"]["medium"],
                                z4=int((a[:,3]>=4).sum()), all=len(a)).items():
                assert n == expected[rule]["alarms"]
                count = {str(r): matching(d, refs, n, r) for r in (120,200,240)}
                assert count == expected[rule]["by_association_radius_m"]
                if arm == "coarse":
                    assert prev[rule]["by_association_radius_m"] == count and prev[rule]["alarms"] == n
                entries[rule] = dict(alarms=n, matches_at_120_200_240=[v["matches"] for v in count.values()])
            stats[arm] = dict(before=len(raw), after=len(a), observations=entries)
    previous_dir = "october_external_proposal_order"
    previous_lock = read(HERE.parent / previous_dir / "blind.json")
    prior = ext.DATA / previous_dir / "peaks_all_positive.npy"
    assert not previous_lock["used_references"] and previous_lock["date"] == "20241026"
    assert hashlib.sha256(prior.read_bytes()).hexdigest() == previous_lock["sha256"]["all_positive"]
    all_positive = np.load(prior, allow_pickle=False)
    assert (np.diff(all_positive[:, 3]) <= 0).all() and len(all_positive) == previous_lock["counts"]["all_positive"]["emitted"]
    d = distances(all_positive, refs)
    prefixes["previous_coarse_all_positive"] = {str(r): first_prefix(d, r) for r in (200, 240)}
    outcome = dict(verified=True, date="2024-10-26", physical_support=area, branches=stats,
        retrospective_first_ranked_alert_prefix_to_match_12_of_14=prefixes,
        prefix_scope="One-based retrospective first prefix; null when all alerts still match fewer than 12. Cutoffs were not calibration decisions.",
        reference_count=len(refs), number_of_association_tables_rebuilt=60,
        whole_sea_precision=None, true_false_alarm_density=None,
        limits="Cached grid masks, candidate scores, strip geometry and matching rebuilt. Echo projection and local 60 m peak scores were not recomputed. Original coarse alarm coordinates, scores and ordering match the preceding independent baseline.")
    (HERE / "verification.json").write_text(json.dumps(outcome,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__ == "__main__":
    run()
