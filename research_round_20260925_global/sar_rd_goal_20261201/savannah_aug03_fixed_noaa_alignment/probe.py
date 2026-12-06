"""Apply unchanged Savannah alert ranks to independent all-type NOAA reference sets."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import runpy
import sys

import numpy as np
import pandas as pd
import shapely
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
SCOPE = PUBLIC/"savannah_aug03_official_ais_scope"
PREFLIGHT = PUBLIC/"independent_cphd_band_preflight"
sys.path.insert(0,str(PUBLIC/"charleston_native_rd_trial"))
from rules import match_count

SOURCE = runpy.run_path(str(SCOPE/"probe.py"))
ALIGN = SOURCE["ALIGN"]
ORIGINAL = SOURCE["original"]
ARMS = ("true","opposite","shift16")
RADII = (50,100,200)
EARLIER_RADII = (50,120,200)
ROLES = ("nearest_30s","bracket_60s","bracket_120s")
NOAA_SHA = "b08302c13b40982b61688d81228a733a818df3556e0911490059b831f938b0ed"


def dump(path, result):
    with path.open("x",encoding="utf-8") as file:
        json.dump(result,file,indent=2,sort_keys=True,allow_nan=False)
        file.write("\n")


def check_match(distances, radius):
    count = match_count(distances,radius)
    graph = csr_matrix(distances<=radius)
    if graph.shape[0] and graph.shape[1]:
        assert int((maximum_bipartite_matching(graph,perm_type="column")>=0).sum())==count
    else:
        assert count==0
    return count


def exact_bank():
    base = SOURCE["EphemeralBank"]
    captured = []

    class Capture(base):
        def __init__(self):
            super().__init__()
            captured.append(self)

    replay = SOURCE["replay"]
    namespace = replay.__globals__
    try:
        namespace["EphemeralBank"] = Capture
        domain, provenance = replay()
    finally:
        namespace["EphemeralBank"] = base
    assert provenance["regenerated_bank_bytes_equal_published_digest"]
    bank, = captured
    with np.load(BytesIO(bank.read_bytes()),allow_pickle=False) as arrays:
        ranks = {arm:arrays[arm].copy() for arm in ARMS}
    return domain,ranks,provenance


def scored(frame, rad, stac, clock, domain, wgs, ranks):
    typed = frame.assign(vessel_type=70)
    groups, _ = ALIGN["extract_reference"](typed,None,stac,clock=clock)
    observed = {}
    for role in ROLES:
        refs = groups[role]
        projected = np.column_stack(wgs.transform([p.lon for p in refs],[p.lat for p in refs]))
        support = shapely.covers(domain,shapely.points(projected))
        locations = projected[support]
        comparisons = {}
        for arm, ranked in ranks.items():
            distances = cdist(locations,ranked[:,1:3])
            bins = {}
            fixed = dict(top20=distances[:,:20],z4=distances[:,ranked[:,0]>=4])
            for radius in rad:
                bins[str(radius)] = {
                    label:dict(alarms=matrix.shape[1],matched_distinct_vessels=check_match(matrix,radius))
                    for label,matrix in fixed.items()
                }
            comparisons[arm] = bins
        observed[role] = dict(nominal_reference_count=len(refs),
                              common_water_reference_count=len(locations),comparisons=comparisons)
    return observed


def verify_earlier(frame, stac, clock, domain, wgs, ranks):
    previous = ALIGN["read"](PREFLIGHT/"savannah_score.json")["cohort_results"]
    current = scored(frame,EARLIER_RADII,stac,clock,domain,wgs,ranks)
    for role in ROLES:
        target = previous[role]
        report = current[role]
        assert target["nominal"]==report["nominal_reference_count"]
        assert target["water_supported"]==report["common_water_reference_count"]
        for arm in ARMS:
            for radius in map(str,EARLIER_RADII):
                for rule in ("top20","z4"):
                    assert target["ranked"][arm][radius][rule] == (
                        report["comparisons"][arm][radius][rule]["matched_distinct_vessels"])
    return True


def main(folder):
    domain,ranks,verified = exact_bank()
    state = verified["current_public_replay"]
    prior_ref = (SCOPE/"receipt.json").read_bytes()
    prior_references = json.loads(prior_ref)
    cfg, = [x for x in ALIGN["read"](PREFLIGHT/"results.json")["results"] if x["date"]==SOURCE["DAY"]]
    stac, _ = ORIGINAL.footprint({"stac":cfg["provider_public_stac"]})
    wgs = SOURCE["Transformer"].from_crs(4326,32617,always_xy=True)
    clocks = state["pvp_clock"]
    dump(folder/"seal.json",dict(
        status="Before replaying the independently verified NOAA day archive",
        old_candidate_bank_digest_verified=True, radar=verified, evaluation_radii_m=RADII,
        alerts_from_original_arms=ARMS, fixed_alarm_rules=("first_20","z_ge_4"),
        expected_noaa_whole_body_sha=NOAA_SHA, previous_reference_aggregate_sha256=sha256(prior_ref).hexdigest(),
        only_matching_inputs_are_private_ephemeral_arrays=True, retained_waveform_bytes=0,
    ))
    print("Exact original bank seal and fixed radii persisted. Streaming official 2025-08-03 day.",flush=True)
    rows, archive = SOURCE["archive"](clocks[1],stac.bounds)
    assert archive["compressed_sha256"]==NOAA_SHA
    assert archive == prior_references["source_archive"]
    table = pd.DataFrame(rows,columns=ALIGN["BASE"])
    table["timestamp"] = pd.to_datetime(table.timestamp,unit="s",utc=True)
    groups, skipped = ALIGN["cohorts"](table)
    old_identical = verify_earlier(groups["cargo_tanker"],stac,clocks,domain,wgs,ranks)
    values={cohort:scored(group,RADII,stac,clocks,domain,wgs,ranks) for cohort,group in groups.items()}
    for cohort, measured in values.items():
        for role, compare in measured.items():
            prior = prior_references["cohorts"][cohort]["role_counts"][role]
            assert prior["official_nominal_footprint"]==compare["nominal_reference_count"]
            assert prior["common_modeled_water"]==compare["common_water_reference_count"]
    result=dict(
        controls_from_old_public_wave_rank_seal=True, earlier_subset_counts_and_matches_replayed=old_identical,
        every_new_count_crosschecked_by_independent_maximum_cardinality_matching=True,
        source_archive=archive, seal_sha256=sha256((folder/"seal.json").read_bytes()).hexdigest(),
        common_water_km2=state["valid_water_km2"],common_water_cells=state["valid_water_cells"],
        central_pvp_clock_utc=clocks, cross_platform_x_band_case_only=True,
        whole_water_false_alarm_rate_scored=False, formal_confirmation_scored=False,
        raw_and_station_locations_retained=0, excluded_station_summary=skipped,
        cohorts=values,
    )
    dump(folder/"receipt.json",result)
    print("Cargo/tanker historical matching fully reproduced.",flush=True)
    for role in ROLES:
        row=values["all_typed_civilian"][role]
        print(role,row["common_water_reference_count"],{
            arm:[row["comparisons"][arm][str(radius)]["top20"]["matched_distinct_vessels"] for radius in RADII]
            for arm in ARMS},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_directory",type=Path)
    args=parser.parse_args()
    main(args.output_directory)
