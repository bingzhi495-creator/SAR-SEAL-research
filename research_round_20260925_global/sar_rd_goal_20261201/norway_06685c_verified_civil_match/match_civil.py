"""Associate a registry-verified civilian reference only after matching the old alert commitment."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
OLD = PUBLIC / "norway_06685c_blind_OS_CFAR"
REGISTRY = runpy.run_path(str(PUBLIC / "norway_06685c_civil_ferrybox_join/known_ais.py"))
BLIND = REGISTRY["MODEL"]
GROUPS = BLIND["G"]
RADII = (120, 200, 240)


def civil_keys(records, requested):
    accepted = set()
    for key in requested:
        classification = REGISTRY["lookup_types"](records, {key})
        if classification["normalized_registry_category_aggregate"] == {"civil_aquaculture_service": 1}:
            accepted.add(key)
    return accepted


def run(raw, ordinary_domain):
    raw = raw.resolve(strict=True)
    if raw.name != "private" or raw.parent.name != "norway_rd_search":
        raise ValueError("Only the previously registered ordinary public raw cache is accepted")
    protocol = sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest()
    committed = json.loads((OLD / "blind.json").read_bytes())
    before = json.loads((OLD / "prelock.json").read_bytes())
    old_audit = json.loads((OLD / "audit.json").read_bytes())
    old_geometry, geometry, _, area_digest = BLIND["geometry"]()
    assert area_digest == before["base_area_audit_sha256"]
    alerts, domains, echo = [], {}, {}
    for group in GROUPS:
        sizes, _ = BLIND["inventory"](group)
        compressed, proof = BLIND["range_data"](raw, group, old_geometry["packets"][group][0], sizes)
        candidates, domains[group], scan = BLIND["detect_group"](
            group, geometry[group], old_geometry["production"], old_geometry["packets"][group][0], compressed)
        del compressed
        orig = committed["public_group_physics_and_source"][str(group)]
        assert proof["ordered_group_sha256"] == orig["source"]["ordered_group_sha256"]
        assert scan == orig["scan"]
        alerts.extend(candidates)
        echo[group] = {"objects": proof["number_tiles"], "bytes": proof["cached_echo_bytes"],
                       "ordered_group_sha256": proof["ordered_group_sha256"]}
        print(f"Verified original blind contributions for group {group}.", flush=True)
    retained, counts = BLIND["dedup"](alerts)
    digest = sha256(np.asarray(retained, dtype="<f8").tobytes()).hexdigest()
    assert counts == committed["dedup"] and digest == committed["anonymous_blind_alert_commitment"]
    assert len(set.union(*domains.values())) == before["area_cells_union"]
    print("Full original blind commitment and area matched before reference access.", flush=True)
    m = BLIND["M"]
    old_area, ext, _ = m["old_regions"](ordinary_domain)
    track, receipt = BLIND["retry"](m["acquire"], ext)
    _, keys = m["historic_keys"](track, old_area, old_geometry["packets"])
    seats = REGISTRY["admissible"](track, geometry, keys)
    order = tuple(sorted(set.union(*seats.values())))
    assert len(order) == 4 and {str(g):len(x) for g,x in seats.items()} == {"30":1,"33":4}
    settings = REGISTRY["ROUTES"]["historic_static_registry"]
    meta, rows = REGISTRY["read_route"](settings, set(order))
    verified = civil_keys(rows, order)
    if len(verified) != 1:
        raise ValueError("The independently verified civil registry reference changed")
    index = order.index(next(iter(verified)))
    dist = np.full((len(retained), len(order)), np.inf)
    for i, (_, group, start, _, _, x, y) in enumerate(retained):
        t = geometry[group]["times"]
        utc = np.mean(t[[start, start + 63]])
        for j, key in enumerate(order):
            if key in seats[group] and (p := m["interpolated"](track[key], utc, 30.)) is not None:
                dist[i, j] = np.linalg.norm(np.asarray(p[0]) - [x, y])
    measures = {}
    for radius in RADII:
        ii, jj = linear_sum_assignment(np.where(dist <= radius, dist, 1_000_000))
        allowed = dist[ii, jj] <= radius
        original = old_audit["anonymous_results"]["prespecified_distances"][str(radius)]
        assert int(allowed.sum()) == original["known_keys_matched"]
        pair = dist[ii[allowed], jj[allowed]]
        assert original["ground_distance_min_max_m"] is None if not len(pair) else np.allclose(
            [min(pair), max(pair)], original["ground_distance_min_max_m"], rtol=0., atol=1.e-6)
        civil = dist[ii[allowed & (jj == index)], index]
        measures[str(radius)] = dict(original_all_references_matched=int(allowed.sum()),
                                     verified_civil_matched=bool(len(civil)),
                                     verified_civil_distance_m=float(civil[0]) if len(civil) else None,
                                     candidates_within_radius_of_verified_civil=int((dist[:, index] <= radius).sum()))
    return dict(protocol_sha256=protocol, original_blind_commitment=digest,
                measured_scope_km2=before["area_km2"], alerts=len(retained), echo=echo,
                anonymous_archive_position_source=receipt, registry_source=meta,
                qualified_known_refs=len(order), registry_confirmed_eligible=1,
                prespecified_results=measures, coordinates_persisted=False,
                formal_confirmation_scored=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ordinary_raw", type=Path)
    parser.add_argument("ordinary_domain", type=Path)
    args = parser.parse_args()
    out = HERE / "result.json"
    if out.exists():
        raise FileExistsError("Keep the original stage receipt")
    value = run(args.ordinary_raw, args.ordinary_domain)
    out.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    print(json.dumps(value["prespecified_results"]), flush=True)


if __name__ == "__main__":
    main()
