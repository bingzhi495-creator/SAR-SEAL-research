"""Score the replayed ordinary Aug 16 candidates with the public all-type NOAA day."""
import argparse
from collections import defaultdict, Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from pyproj import Transformer
import shapely

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
ORIGINAL = PUBLIC / "long_beach_aug16_blind_rd"
sys.path[:0] = [str(PUBLIC / "public_motion_rd_transfer"), str(PUBLIC / "long_beach_first_blind")]
from score_motion import match, references, stamp
import stream_ais

DAY = "2025-08-16"
URL = f"https://noaaocm.blob.core.windows.net/ais/csv2/csv2025/ais-{DAY}.csv.zst"
SIZE = 275_007_987
EXPECTED_MD5 = "59P+at0Zc823CChw9UJQjQ=="
EPSG = 32611
CIVIL = (set(range(60,90))| {30,31,32,33,34,36,37,50,52,53,54,58})
ARMS = ("central_rd", "static_repeat", "true_rd", "rotated_velocity_90deg",
        "wrong_frequency_8bin", "early_only")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def partition(rows):
    """Require a normal ship station and consistently civilian published ship types."""
    stations = defaultdict(list)
    excluded = Counter()
    for row in rows:
        key = row[0]
        if not (key.isdigit() and len(key)==9 and 201 <= int(key[:3]) <= 775):
            excluded["nonstandard_ship_station_rows"] += 1
            continue
        stations[key].append(row)
    cohorts = {"all_typed_civilian": [], "cargo_tanker": [], "other_civilian": []}
    for group in stations.values():
        types = {v[-1] for v in group}
        if not types <= CIVIL or len({v//10 for v in types}) != 1:
            excluded["stations_missing_excluded_or_inconsistent_type"] += 1
            continue
        class_name = "cargo_tanker" if min(types) >= 70 else "other_civilian"
        cohorts["all_typed_civilian"].extend(group)
        cohorts[class_name].extend(group)
    audit = {k:len({r[0] for r in v}) for k,v in cohorts.items()}
    audit["normal_ship_stations_in_padded_input"] = len(stations)
    return cohorts, {**audit, **excluded}


def compute(groups, domain, arms, to_xy, to_ll):
    result = {}
    for label, positions in groups.items():
        ll = np.asarray(positions,dtype=float).reshape(-1,2)
        all_rows = shapely.intersects_xy(domain,*to_xy.transform(*ll.T))
        selected = ll[all_rows]
        result[label] = dict(padded_domain_before_filtering=len(ll), searchable_references=len(selected),
            matches={k: {"top20":match(selected,a[:20],to_ll), "z4":match(selected,a[a[:,0]>=4],to_ll)}
                     for k,a in arms.items()})
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("replayed_wave_dir", type=Path)
    p.add_argument("verified_replay_dir", type=Path)
    p.add_argument("outdir", type=Path)
    a = p.parse_args()
    old = read(ORIGINAL / "lock.json")
    replay = read(a.replayed_wave_dir/"lock.json")
    second = read(a.verified_replay_dir/"lock.json")
    arrays = a.replayed_wave_dir/"locked_alerts.npz"
    confirmed = a.verified_replay_dir/"locked_alerts.npz"
    different = [k for k in old if old[k]!=replay[k]]
    observed_area_delta = replay["common_core_area_km2"] - old["common_core_area_km2"]
    selected_replay_equal = (read(a.replayed_wave_dir/"results.json")["references"]
                             ==read(ORIGINAL/"results.json")["references"])
    if (set(old)!=set(replay) or set(different)-{"candidate_lock_sha256","common_core_area_km2"}
            or abs(observed_area_delta)>1.e-8 or not selected_replay_equal or replay!=second
            or digest(arrays)!=replay["candidate_lock_sha256"] or digest(confirmed)!=digest(arrays)
            or replay["reference_read_during_lock"] is not False):
        raise ValueError("Current waveform replay or previous subset matches changed before the NOAA day")
    with np.load(arrays,allow_pickle=False) as f:
        domain = shapely.from_wkb(f["domain_wkb"].tobytes())
        arms = {name:f[name] for name in ARMS}
    to_ll = Transformer.from_crs(EPSG,4326,always_xy=True)
    to_xy = Transformer.from_crs(4326,EPSG,always_xy=True)
    config = read(PUBLIC/"long_beach_aug16_pvp_intake/intake.json")
    radar = config["metadata"]
    start = stamp(radar["collection_start_utc"])
    full = (start+radar["first_pvp_tx_elapsed_s"], start+radar["last_pvp_tx_elapsed_s"])
    clocks = tuple(map(stamp,replay["source_windows"][1]["first_middle_last_tx_utc"]))
    assert full[0]<=clocks[0]<clocks[1]<clocks[2]<=full[1]
    a.outdir.mkdir(exist_ok=True)
    lock_path = a.outdir/"lock.json"
    write(lock_path,dict(protocol_sha256=digest(HERE/"PROTOCOL_ZH.md"), scoring_code_sha256=digest(HERE/"score.py"),
                 radar_source_lock_sha256=digest(ORIGINAL/"lock.json"), candidate_sha256=digest(arrays),
                 original_candidate_sha256=old["candidate_lock_sha256"], reproduced_lock_differing_fields=different,
                 observed_area_delta_km2=observed_area_delta, subset_reference_matches_reproduced=selected_replay_equal,
                 exact_candidate_digest_on_two_current_waveform_replays=True,
                 common_area_km2=replay["common_core_area_km2"], common_cell_count=replay["common_core_centers"],
                 official_day_source=URL, expected_bytes=SIZE, metadata_whole_md5=EXPECTED_MD5,
                 allowed_civilian_codes=sorted(CIVIL), census_and_alerts_locked_before_official_rows=True,
                 formal_confirmation_scored=False))
    stream_ais.URL, stream_ais.DAY, stream_ais.SIZE = URL, DAY, SIZE
    print("Two current radar replays and the earlier subset matches verified. Reading the official NOAA archive.", flush=True)
    rows, receipt = stream_ais.read(clocks[1],to_ll.transform_bounds(*domain.bounds,densify_pts=21))
    if receipt["verified_whole_md5"]!=EXPECTED_MD5:
        raise ValueError("Verified NOAA archive revision differs")
    cohorts, audit = partition(rows)
    # The matcher independently verifies every match count via an additional assignment solver.
    results = {name:compute(references(part,clocks,full),domain,arms,to_xy,to_ll) for name,part in cohorts.items()}
    for group,value in results["all_typed_civilian"].items():
        assert value["searchable_references"] == sum(results[k][group]["searchable_references"]
                                                       for k in ("cargo_tanker","other_civilian"))
    write(a.outdir/"results.json",dict(lock_sha256=digest(lock_path), archive=receipt, scope=audit, cohorts=results,
        whole_sea_precision=None, whole_sea_recall=None, whole_sea_false_alarm_density=None, formal_confirmation_scored=False))
    print("Reference cohorts ",{k:{g:m["searchable_references"] for g,m in v.items()} for k,v in results.items()},flush=True)


if __name__=="__main__":
    main()
