"""Score fixed Savannah candidate banks using never-persisted independent AIS points."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from lock import ARMS, CLOCK, DOMAINS, PRODUCT, PROTOCOL, PUB, fingerprint, write
from rules import match_count

RADII = (50, 120, 200)
SUPPORT = 24.


def measurements(bank, references):
    distances = cdist(references, bank[:, 1:3])
    best = {}
    for r in RADII:
        matches = distances <= r
        ranks = [None if not valid.any() else int(np.flatnonzero(valid)[0]+1) for valid in matches]
        rank_hist = dict(first=min((n for n in ranks if n is not None), default=None),
                         within_twenty=sum(n is not None and n<=20 for n in ranks),
                         any_candidate=sum(n is not None for n in ranks))
        best[str(r)] = dict(rank_hist=rank_hist, top20_matches=match_count(distances[:, :20], r),
                            z4_matches=match_count(distances[:, bank[:, 0]>=4.], r),
                            all_peak_matches=match_count(distances, r))
    return best


def ready_references():
    from pyproj import Transformer
    project = Transformer.from_crs(4326, 32617, always_xy=True)
    source = PUB / "savannah_civil_ais_20241004" / "ais_reference.py"
    from lock import read_module
    load_reference = read_module("savannah_ais_reference", source).load_reference
    arms, ledger = load_reference()
    assert ledger is not None
    identity_arms = {name:{a.reference_index for a in rows} for name,rows in arms.items()}
    near = identity_arms["nearest_30s"]
    wide = identity_arms["bracket_120s"]
    unique = {row.reference_index: row for row in arms["nearest_30s"]}
    unique.update({row.reference_index: row for row in arms["bracket_120s"]})
    arms = dict(arms, unique_near_or_wide=tuple(unique.values()))
    result = {}
    for name, obs in arms.items():
        xy = np.column_stack(project.transform([a.lon for a in obs], [a.lat for a in obs]))
        speed = sorted(float(x.speed_kn) for x in obs if x.speed_kn is not None)
        result[name] = dict(xy=xy, speed_known=len(speed), speed_range_kn=[speed[0], speed[-1]] if speed else None)
    return result, ledger, dict(unique_near_or_wide=len(near | wide), overlapping_near_and_wide=len(near & wide))


def score(research, scratch, filename="score.json"):
    sys.path.insert(0, str(research / "tools_local"))
    lock_path = scratch / "lock.json"
    bank = scratch / "rank_bank.npz"
    frozen = json.loads(lock_path.read_bytes())
    assert lock_path.stat().st_mtime_ns >= bank.stat().st_mtime_ns >= PROTOCOL.stat().st_mtime_ns
    assert frozen["bank_sha256"] == fingerprint(bank)
    assert frozen["protocol_sha256"] == fingerprint(PROTOCOL)
    assert frozen["search_source_sha256"] == fingerprint(Path(__file__).with_name("lock.py"))
    assert frozen["actual_reference_read_before_lock"] is False
    assert frozen["orbital_clock_receipt_sha256"] == fingerprint(CLOCK)
    assert frozen["transport_source_sha256"] == fingerprint(Path(__file__).with_name("parallel_ranges.py"))
    scope, = [e for e in json.loads(CLOCK.read_bytes()) if e["product_id"] == PRODUCT]
    center = scope["tx"]["orbit_aligned_first_middle_last_utc"][1]
    delta_sec = abs(pd.Timestamp(center) - pd.Timestamp(frozen["orbit_corrected_nested_center_utc"])).value / 1e9
    if delta_sec > .005:
        raise ValueError("AIS clock association is not at the measured pulse window center")
    cohorts, receipt, overlap = ready_references()
    domain = {}
    with np.load(bank, allow_pickle=False) as locked:
        for k in DOMAINS:
            if frozen["domains"][k].get("skipped_reason"):
                domain[k] = dict(skipped_reason=frozen["domains"][k]["skipped_reason"])
                continue
            values = {}
            cells = locked[k+"_joint_xy"]
            alias = locked[k+"_alias_bins"]
            for name, profile in cohorts.items():
                xy = profile["xy"]
                dist = cdist(xy, cells)
                nearest = dist.min(axis=1) if len(xy) else np.empty(0)
                local = nearest <= SUPPORT
                less_than_bin = [int((alias[d<=120.]<1.).sum()) for d in dist]
                available = [int((d<=120.).sum()) for d in dist]
                row = dict(references=len(xy), within_24m_of_a_grid_center=int(local.sum()),
                           eligible_grid_distances_m=sorted(nearest.tolist()),
                           speed_known=profile["speed_known"], speed_range_kn=profile["speed_range_kn"],
                           n256_nearby_alias_lt_one_bins_count=sum(less_than_bin),
                           n256_nearby_any_bins_count=sum(available),
                           by_arm={arm:measurements(locked[k+"_"+arm], xy) for arm in ARMS})
                values[name] = row
            domain[k] = values
    result = dict(lock_sha256=fingerprint(lock_path), bank_sha256=frozen["bank_sha256"],
                  actual_window_center_diff_from_association_center_s=delta_sec,
                  reference_receipt=receipt, cohort_overlap=overlap, domains=domain,
                  reference_code_sha256=fingerprint(PUB / "savannah_civil_ais_20241004/ais_reference.py"),
                  positive_reference_evaluation_only=True, formal_confirmation_scored=False)
    write(scratch/filename, result)
    print("Independent brackets", {k:len(v["xy"]) for k,v in cohorts.items()}, overlap, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("research", type=Path)
    p.add_argument("scratch", type=Path)
    p.add_argument("--output", choices=("score.json", "score_replay.json"), default="score.json")
    a = p.parse_args()
    score(a.research, a.scratch, a.output)


