"""Test fixed physics gates against the exact old Norway alerts and an independent civil anchor."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
ASSOCIATION = runpy.run_path(str(PUBLIC / "norway_06685c_verified_civil_match/match_civil.py"))
SIGNAL_PATH = PUBLIC / "norway_06685c_blind_signal_controls"
SIGNAL = runpy.run_path(str(SIGNAL_PATH / "replay_signal.py"))
BLIND = ASSOCIATION["BLIND"]
REGISTRY = ASSOCIATION["REGISTRY"]
OLD = ASSOCIATION["OLD"]
ARMS = ("original", "range_os_at_same_doppler", "range_os_offset_doppler_sham", "phase_same_bin",
        "phase_shifted_8_bins_sham", "same_range_and_phase", "same_range_wrong_phase", "wrong_range_same_phase")
FILES = ("lock.json", "results.json")


def digest(rows):
    return sha256(np.asarray(rows, dtype="<f8").tobytes()).hexdigest()


def write(path, data):
    text = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.write_bytes(text.encode("utf8"))


def read(path):
    return json.loads(path.read_bytes())


def admit(original, measured):
    methods = {arm: [] for arm in ARMS}
    methods["original"] = original
    errors = []
    for row in original:
        ratio, phase, error = measured[row[1:5]]
        if ratio is None:
            raise ValueError("Expected all original alerts to have both background measurements")
        a, b = (row[0] * ratio[k] > 1. for k in ARMS[1:3])
        c, d = (phase[k] >= SIGNAL["PHASE_CUTOFF"] for k in ARMS[3:5])
        flags = a, b, c, d, a and c, a and d, b and c
        for arm, enabled in zip(ARMS[1:], flags, strict=True):
            if enabled:
                methods[arm].append(row)
        errors.append(error)
    if max(errors) > 1.e-12:
        raise ValueError("Half-aperture phase failed the same measured full-coefficient check")
    return methods


def reap(raw, stored, prior):
    initial, geometries, _, geometry_hash = BLIND["geometry"]()
    assert geometry_hash == prior["base_area_audit_sha256"]
    call_rows, domain, measurements = [], {}, {}
    sizes_read = {}
    grid_r, grid_d = BLIND["RSH"].tolist(), BLIND["DSH"].tolist()
    for group in BLIND["G"]:
        sizes, _ = BLIND["inventory"](group)
        h = initial["packets"][group][0]
        rc, proof = BLIND["range_data"](raw, group, h, sizes)
        alerts, domain[group], scan = BLIND["detect_group"](
            group, geometries[group], initial["production"], h, rc)
        part = stored["public_group_physics_and_source"][str(group)]
        assert scan == part["scan"] and proof["ordered_group_sha256"] == part["source"]["ordered_group_sha256"]
        sizes_read[group] = dict(objects=proof["number_tiles"], bytes=proof["cached_echo_bytes"],
                                 ordered_group_sha256=proof["ordered_group_sha256"])
        for _, g, start, k, r, _, _ in alerts:
            native = g, start, k, r
            if native not in measurements:
                measurements[native] = SIGNAL["measure_one"](rc, start, k, r, grid_r, grid_d)
        del rc
        call_rows.extend(alerts)
        print(f"Verified original raw source and scan for group {group}.", flush=True)
    original, counts = BLIND["dedup"](call_rows)
    assert counts == stored["dedup"] and digest(original) == stored["anonymous_blind_alert_commitment"]
    assert len(set.union(*domain.values())) == prior["area_cells_union"]
    return initial, geometries, original, sizes_read, measurements


def attach(domain, initial, geometries, original):
    m = BLIND["M"]
    old_area, ext, _ = m["old_regions"](domain)
    track, receipt = BLIND["retry"](m["acquire"], ext)
    _, keys = m["historic_keys"](track, old_area, initial["packets"])
    seats = REGISTRY["admissible"](track, geometries, keys)
    keys = tuple(sorted(set.union(*seats.values())))
    assert len(keys) == 4 and {str(g):len(v) for g,v in seats.items()} == {"30":1,"33":4}
    registry, rows = REGISTRY["read_route"](REGISTRY["ROUTES"]["historic_static_registry"], set(keys))
    verified = ASSOCIATION["civil_keys"](rows, keys)
    assert len(verified) == 1
    case = keys.index(next(iter(verified)))
    dist = np.full((len(original), len(keys)), np.inf)
    for i, (_, group, start, _, _, x, y) in enumerate(original):
        utc = np.mean(geometries[group]["times"][[start, start+63]])
        for j, key in enumerate(keys):
            if key in seats[group] and (lo := m["interpolated"](track[key], utc, 30.)) is not None:
                dist[i, j] = np.linalg.norm(np.asarray(lo[0]) - [x, y])
    return dist, case, receipt, registry


def assignment(dist, radius):
    i, j = linear_sum_assignment(np.where(dist <= radius, dist, 1_000_000))
    valid = dist[i, j] <= radius
    return i[valid], j[valid]


def match(original, methods, dist, case):
    indexes = {row: i for i, row in enumerate(original)}
    settings = ASSOCIATION["RADII"]
    baseline = {}
    for r in settings:
        points, refs = assignment(dist, r)
        ids = points[refs == case]
        assert len(ids) == 1
        baseline[r] = ids[0]
    orig = read(OLD/"audit.json")["anonymous_results"]["prespecified_distances"]
    recent = read(PUBLIC/"norway_06685c_verified_civil_match/result.json")["prespecified_results"]
    official = read(SIGNAL_PATH/"reference_comparison.json")["reference_matches"]
    results = {}
    for arm, rows in methods.items():
        subset = np.asarray([indexes[row] for row in rows], dtype=int)
        by_radius = {}
        for r in settings:
            pairs, refs = assignment(dist[subset], r)
            selected = subset[pairs[refs == case]]
            if arm == "original":
                assert len(pairs) == orig[str(r)]["known_keys_matched"]
                assert np.isclose(dist[selected[0], case], recent[str(r)]["verified_civil_distance_m"],
                                  atol=1.e-6, rtol=0.)
            if arm in official:
                assert len(pairs) == official[arm]["AIS"][str(r)]["known_keys_matched"]
            by_radius[r] = dict(all_known_refs_matched=len(pairs),
                registry_confirmed_matched=bool(len(selected)),
                registry_confirmed_distance_m=float(dist[selected[0], case]) if len(selected) else None,
                same_base_alert_retained=bool((subset == baseline[r]).any()),
                same_base_alert_matched=bool((selected == baseline[r]).any()),
                alerts_inside_radius_for_civil=int((dist[subset, case] <= r).sum()))
        results[arm] = by_radius
    return results


def run(raw, domain, output):
    raw = raw.resolve(strict=True)
    if raw.name != "private" or raw.parent.name != "norway_rd_search":
        raise ValueError("Use the already admitted ordinary public cache")
    old, regime = read(OLD/"blind.json"), read(OLD/"prelock.json")
    initial, geometries, original, source, measured = reap(raw, old, regime)
    methods = admit(original, measured)
    area = regime["area_km2"]
    summaries = {arm:dict(count=len(rows), alerts_per_km2=len(rows)/area,
                           digest=digest(rows)) for arm,rows in methods.items()}
    published = read(SIGNAL_PATH/"blind_signal.json")["candidate_variants"]
    for arm, item in published.items():
        assert summaries[arm]["count"] == item["candidates"]
        assert summaries[arm]["digest"] == item["anonymous_array_sha256"]
    lock = output / "lock.json"
    write(lock, dict(protocol_sha256=sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
        source=source, area_km2=area, cells=regime["area_cells_union"], variants=summaries,
        original_alert_commitment=summaries["original"]["digest"], reference_positions_read=False))
    print("All unchanged and combination alert digests committed before registry access.", flush=True)
    dist, case, receipt, registry = attach(domain, initial, geometries, original)
    ref = match(original, methods, dist, case)
    # Provider bodies can reorder during repeats, so record content-level counts
    # and exact published scope while preserving the independently fixed alert hash.
    receipt.pop("sha256", None)
    write(output/"results.json", dict(lock_sha256=sha256(lock.read_bytes()).hexdigest(),
         area_km2=area, independent_reference_count=4, civil_registry_type_count=1,
         ais_receipt=receipt, registry=registry, by_rule=ref,
         individual_positions_persisted=False, formal_confirmation_scored=False))
    print(json.dumps({a:(summaries[a]["count"], ref[a][120]["registry_confirmed_matched"])
                      for a in ARMS}), flush=True)


def main():
    from tempfile import TemporaryDirectory

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ordinary_raw", type=Path)
    parser.add_argument("ordinary_domain", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if any((HERE/name).exists() != args.verify for name in FILES):
        raise FileExistsError("Check existing anonymous records")
    checks = {}
    with TemporaryDirectory(prefix="norway_civil_filters_", dir=HERE.parent.parent) as tmp:
        root = Path(tmp)
        run(args.ordinary_raw, args.ordinary_domain, root)
        for name in FILES:
            if args.verify:
                first = (HERE/name).read_bytes()
                second = (root/name).read_bytes()
                changed = {}
                if first != second:
                    if name != "results.json":
                        raise ValueError("The pre-reference alert lock changed")
                    initial, rebuilt = json.loads(first), json.loads(second)
                    a, b = initial["ais_receipt"], rebuilt["ais_receipt"]
                    if a["bytes"] != b["bytes"]:
                        changed["ais_receipt.bytes"] = [a.pop("bytes"), b.pop("bytes")]
                    if initial != rebuilt or not changed:
                        differences = [key for key in sorted(initial.keys() | rebuilt.keys())
                                       if initial.get(key) != rebuilt.get(key)]
                        raise ValueError(f"Verification changed scientific or source fields: {differences}")
                checks[name] = dict(first_sha256=sha256(first).hexdigest(),
                                    replay_sha256=sha256(second).hexdigest(),
                                    byte_exact=first == second, provider_envelope_byte_variation=changed)
            else:
                (root/name).replace(HERE/name)
    if args.verify:
        write(HERE/"verification.json", dict(verification=checks, formal_confirmation_scored=False))


if __name__ == "__main__":
    main()
