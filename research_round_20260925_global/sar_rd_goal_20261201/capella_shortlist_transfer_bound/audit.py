"""Verify shortlist limits across two ordinary Capella independent-reference replays."""
import ast
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
SCENES = ("charleston_native_rd_trial", "savannah_native_rd_trial")
DOMAINS = ("mixed", "water")
RADII = ("50", "120", "200")
TRUE = ("n64_true", "n128_true", "n256_true")


def function_source(path, name):
    tree = ast.parse(path.read_bytes())
    node, = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    return ast.dump(node)


def read(path):
    return json.loads(path.read_bytes())


def files(folder):
    directory = PUBLIC / folder
    verified = read(directory / "verification.json")
    assert verified["formal_confirmation_scored"] is False
    checked = {}
    for fname in ("score.json", "fixed_score.json", "lock.json"):
        path = directory / fname
        assert sha256(path.read_bytes()).hexdigest() == verified["files"][fname], fname
        checked[fname] = read(path)
    for fname in ("score.json", "fixed_score.json"):
        assert verified["files"]["lock.json"] == checked[fname]["lock_sha256"]
        assert checked[fname]["bank_sha256"] == checked["lock.json"]["bank_sha256"]
    assert checked["score.json"]["formal_confirmation_scored"] is False
    return checked, verified["files"]


def matching(results, cutoff_counts):
    out = {}
    for r in RADII:
        row = {}
        for arm, values in results.items():
            counts = values[r]
            top20 = counts["top20_matches"]
            z4 = counts["z4_matches"]
            assert top20 <= counts["all_peak_matches"]
            assert z4 <= counts["all_peak_matches"]
            if cutoff_counts[arm] <= 20:
                assert z4 <= top20
            else:
                assert top20 <= z4
            # The two selections are closed prefixes of one ranked arm.
            row[arm] = dict(top20=top20, z4=z4, either_prefix=max(top20, z4),
                            all_peaks=counts["all_peak_matches"])
        out[r] = row
    return out


def scene(rows):
    lock = rows["lock.json"]["domains"]
    score = rows["score.json"]["domains"]
    targets = rows["fixed_score.json"]["domains"]
    scopes = {}
    for scope in DOMAINS:
        if lock[scope].get("skipped_reason"):
            assert score[scope]["skipped_reason"] == targets[scope]["skipped_reason"]
            scopes[scope] = dict(skipped=True)
            continue
        report = score[scope]["unique_near_or_wide"]
        aids = targets[scope]
        n, n_aids = report["references"], aids["known_civil_fixed_aids"]
        peaks = lock[scope]["candidates"]
        cutoff_counts = lock[scope]["field_candidates_z4"]
        assert peaks.keys() == report["by_arm"].keys() == aids["by_arm"].keys() == cutoff_counts.keys()
        assert len(peaks) == 12
        ship = matching(report["by_arm"], cutoff_counts)
        fixed = matching(aids["by_arm"], cutoff_counts)
        merged = {
            r: dict(hindsight_best_single_arm_shortlist=max(x["either_prefix"] for x in by_arm.values()),
                    all_arm_shortlists_union_hits_upper=min(n,sum(x["either_prefix"] for x in by_arm.values())),
                    whole_rank_best_single_arm=max(x["all_peaks"] for x in by_arm.values()),
                    documented_aid_shortlist_hits_upper=min(n_aids,sum(x["either_prefix"] for x in fixed[r].values())))
            for r,by_arm in ship.items()
        }
        scopes[scope] = dict(area_km2=lock[scope]["sampled_area_km2"], known_low_speed_vessel_opportunities=n,
                             vessels_within_24m_of_valid_grid=report["within_24m_of_a_grid_center"],
                             documented_civil_fixed_aids=n_aids,
                             aids_within_24m_of_valid_grid=aids["within_24m_of_a_supported_center"],
                             candidates_if_allow_all_peaks=peaks, vessel_matches=ship, fixed_aid_matches=fixed,
                             hindsight_budgets=merged)
    return scopes


def audit():
    a, b = (PUBLIC / key for key in SCENES)
    assert (a/"rules.py").read_bytes() == (b/"rules.py").read_bytes()
    assert function_source(a/"score.py", "measurements") == function_source(b/"score.py", "measurements")
    for name in ("rank_domain","split_queries"):
        assert function_source(a/"lock.py",name) == function_source(b/"lock.py",name)
    source = {name: files(name) for name in SCENES}
    rows = {name: scene(bundle) for name,(bundle,_) in source.items()}
    mixed = [v["mixed"] for v in rows.values()]
    vessels = sum(x["known_low_speed_vessel_opportunities"] for x in mixed)
    fixed_aids = sum(x["documented_civil_fixed_aids"] for x in mixed)
    assert vessels == sum(x["vessels_within_24m_of_valid_grid"] for x in mixed) == 7
    assert fixed_aids == sum(x["aids_within_24m_of_valid_grid"] for x in mixed) == 17
    partial = {
        r: {metric: sum(x["hindsight_budgets"][r][metric] for x in mixed)
            for metric in ("hindsight_best_single_arm_shortlist","all_arm_shortlists_union_hits_upper",
                           "documented_aid_shortlist_hits_upper")}
        for r in RADII
    }
    true_opportunity = {
        arm: dict(whole_rank_candidate_events=sum(x["candidates_if_allow_all_peaks"][arm] for x in mixed),
                  pooled_hits_if_all_peaks_within_200m=sum(x["vessel_matches"]["200"][arm]["all_peaks"] for x in mixed),
                  pooled_aid_associations_if_all_peaks_within_200m=sum(x["fixed_aid_matches"]["200"][arm]["all_peaks"] for x in mixed),
                  pooled_shortlist_hits_by_radius={r:sum(x["vessel_matches"][r][arm]["either_prefix"] for x in mixed)
                                                   for r in RADII})
        for arm in TRUE
    }
    assert [partial[r]["all_arm_shortlists_union_hits_upper"] for r in RADII] == [2,3,4]
    assert all(x["hindsight_best_single_arm_shortlist"] == 1 for x in partial.values())
    assert all(x["pooled_hits_if_all_peaks_within_200m"] == vessels for x in true_opportunity.values())
    assert all(x["pooled_aid_associations_if_all_peaks_within_200m"] == fixed_aids for x in true_opportunity.values())
    return dict(comparable_mixed_support=dict(known_low_speed_vessel_opportunities=vessels,
                                               documented_fixed_aids=fixed_aids,
                                               sum_scored_area_km2=sum(x["area_km2"] for x in mixed),
                                               hindsight_upper_bounds_by_radius=partial,
                                               true_own_sign_readout=true_opportunity),
                scenes=rows, source_verified_sha256={k:hashes for k,(_,hashes) in source.items()},
                formal_confirmation_scored=False, original_candidate_bank_or_waveform_read=False)


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, sort_keys=True, allow_nan=False))

