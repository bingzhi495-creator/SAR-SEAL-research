"""Associate frozen offline alerts and historical voluntary civilian reports; publish counts only."""
from collections import Counter
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from shapely import from_wkb
from shapely.geometry import Point, shape
from shapely.ops import unary_union
from shapely.prepared import prep

from search import CHANNELS, SETTINGS, NEW, HERE, ROOT, peak_rss_mib, sha, write_json


def associate(points, reference, tolerance):
    """Optimal set of distinct same-burst edges, then least total separation."""
    ids = sorted(reference)
    n, m = len(ids), len(points)
    if n == 0 or m == 0:
        return [], []
    penalty = n + 1
    costs = np.full((n, m+n), 2.*penalty)
    costs[:, m:] = penalty
    for i, key in enumerate(ids):
        for burst, xy in reference[key].items():
            same = np.flatnonzero(points[:, 0] == burst)
            if same.size:
                distance = np.linalg.norm(points[same, 1:] - xy, axis=1)
                valid = distance <= tolerance
                costs[i, same[valid]] = distance[valid] / tolerance
    rows, cols = linear_sum_assignment(costs)
    take = cols < m
    assert np.all(costs[rows[take], cols[take]] <= 1)
    # Cross-check cardinality on the unweighted bipartite graph, independent of distance ties.
    graph = csr_matrix(costs[:, :m] <= 1)
    independent = maximum_bipartite_matching(graph, perm_type="column")
    assert np.count_nonzero(independent >= 0) == np.count_nonzero(take)
    return cols[take].tolist(), (costs[rows[take], cols[take]] * tolerance).tolist()


def read_frozen():
    manifest = HERE / "blind_search.json"
    log = json.loads(manifest.read_text())
    if log["groups"] != NEW or log["uses_broadcast"]:
        raise ValueError("Missing complete blind ten-burst domain")
    local = HERE / "private/new"
    names = {"blind_positions.npy"} | {f"domain_{g}.wkb" for g in NEW}
    if set(log["private_file_commitments"]) != names:
        raise ValueError("Incomplete local blind positions and coverage boundaries")
    for name, digest in log["private_file_commitments"].items():
        if sha(local/name) != digest:
            raise ValueError("Saved blind positions or coverage changed")
    domains = {g: from_wkb((local/f"domain_{g}.wkb").read_bytes()) for g in NEW}
    arrays = np.load(local/"blind_positions.npy", allow_pickle=False)
    return log, domains, arrays


def run():
    start = time.perf_counter()
    log, domains, arrays = read_frozen()
    # Import the archived public-data reader only after the full blind batch has verified.
    sys.path.extend([str(ROOT/"tools_local"), str(ROOT/"public_segment_geometry"), str(ROOT/"range_grid_validation")])
    from pyproj import Transformer
    from ais_extent import collect, seconds
    from ais_range import position
    geometry = json.loads((ROOT/"public_segment_geometry/private/matched_bursts.geojson").read_text())["features"]
    nominal = {g:shape(geometry[g]["geometry"]) for g in NEW}
    times = {g:sum(seconds(geometry[g]["properties"][k]) for k in ("raw_start", "raw_end"))/2 for g in NEW}
    raw, crc = collect(ROOT/"new_public_intake/private/aisdk-2024-04-03.zip",
                       prep(unary_union(list(nominal.values())).envelope.buffer(.05)))
    transform = Transformer.from_crs(4326, 32633, always_xy=True)
    references, n_nominal, n_core = {}, {}, {}
    nominal_ids = set()
    for g in NEW:
        core = prep(domains[g]) if domains[g].is_valid else None
        inside = prep(nominal[g])
        n_nominal[g] = n_core[g] = 0
        for key, series in raw.items():
            ll = position(series, times[g])
            if ll is None or not inside.covers(Point(*ll)):
                continue
            n_nominal[g] += 1
            nominal_ids.add(key)
            xy = np.asarray(transform.transform(*ll))
            if core is None or not core.covers(Point(*xy)):
                continue
            references.setdefault(key, {})[g] = xy
            n_core[g] += 1
    results = {}
    for ci, channel in enumerate(CHANNELS):
        results[channel] = {}
        for si, setting in enumerate(SETTINGS):
            points = arrays[(arrays[:,0] == ci) & (arrays[:,1] == si), 2:]
            assert len(points) == log["counts"][channel]["settings"][setting]["alarms"]
            area = log["combined_exposure_km2"]
            entry = {"alarms":len(points), "alarms_per_1000_projected_km2":len(points)*1000/area if area else None}
            for radius in (120, 240):
                cols, distances = associate(points, references, radius)
                groups = Counter(int(points[c,0]) for c in cols)
                entry[f"within_{radius}m"] = dict(reference_matches=len(cols),
                    unmatched_evaluable_references=len(references)-len(cols), unassociated_alerts=len(points)-len(cols),
                    matches_by_retained_burst={str(g):groups[g] for g in NEW},
                    median_match_separation_m=float(np.median(distances)) if distances else None)
            results[channel][setting] = entry
    data = {"historical_daily_archive_member_crc32":crc, "blind_manifest_sha256":sha(HERE/"blind_search.json"),
            "per_burst_nominal_bracketed":n_nominal, "per_burst_actual_interior_bracketed":n_core,
            "groups_without_valid_projected_boundary":[g for g,p in domains.items() if not p.is_valid],
            "unique_in_nominal":len(nominal_ids), "outside_all_actual_interiors":len(nominal_ids)-len(references),
            "unique_evaluable_references":len(references), "evaluable_burst_pairs":sum(n_core.values()),
            "unique_references_seen_in_more_than_one_searched_burst":sum(len(v)>1 for v in references.values()),
            "outcomes":results, "true_precision":None,"true_false_alarm_rate":None,
            "elapsed_s":round(time.perf_counter()-start,2), "process_peak_rss_mib":peak_rss_mib()}
    write_json(HERE/"results.json", data)


if __name__ == "__main__":
    run()
