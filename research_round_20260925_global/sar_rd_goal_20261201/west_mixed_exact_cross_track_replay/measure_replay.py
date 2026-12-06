"""Bounded public VH reads and fixed historical contrasts for the exact West replay."""
from collections import Counter
import importlib.util
import json
from pathlib import Path
import runpy
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
ROLES = ("tp", "explicit_nonship", "unmatched", "duplicate", "ignored")


def role_counts(role, selected):
    counts = Counter(role[selected])
    return {name: counts[name] for name in ROLES}


def save(path, obj):
    path.write_bytes((json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))

MIB = 1 << 20
SCIENTIFIC_CAP = 550 * MIB
PRODUCT_CAP = 160 * MIB
SUPPORT_ARMS = ("same", "same_rotated", "opposite", "opposite_rotated", "cross", "cross_rotated")
PRIMARY = 103
FALLBACK = {"20200824": 30, "20200910": 1}


def import_sampler():
    path = PUBLIC / "west_opposite_track_measured/sampling.py"
    spec = importlib.util.spec_from_file_location("west_registered_public_vh", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class BoundedRead:
    def __init__(self, sampler, archive, prior_bytes):
        self.sampler = sampler
        self.archive = archive
        self.prior_bytes = prior_bytes
        self.spent = prior_bytes
        self.records = []

    def report(self, stage):
        save(HERE / "read_budget.json", dict(status=stage, total_cap_bytes=SCIENTIFIC_CAP,
             inherited_public_coherence_bytes=self.prior_bytes,
             accounted_public_bytes=self.spent, reader_plans_and_receipts=self.records,
             caches_written=False, formal_confirmation_scored=False))

    def measure(self, requests):
        plans = []
        projected = self.spent
        first = len(self.records)
        for label, assets, zone, xy in requests:
            cap = SCIENTIFIC_CAP - self.spent
            readers = self.sampler.open_assets(assets, self.archive, zone, per_asset_cap=PRODUCT_CAP,
                                               total_cap=cap, network=True)
            plan = self.sampler.plan_open(readers, xy, per_asset_cap=PRODUCT_CAP, total_cap=cap)
            self.spent += plan.metadata_bytes
            projected += plan.metadata_bytes + plan.expected_range_bytes
            self.records.append(dict(view=label, plan=plan.report(full_intervals=False)))
            plans.append(plan)
        if projected > SCIENTIFIC_CAP or not all(plan.fits for plan in plans):
            self.report("planned_tiles_exceed_budget")
            raise RuntimeError(f"Registered VH tiles require at most {projected:,} B including inherited reads")
        print(f"Before VH tile reads ({len(plans)} views): upper {projected:,} of {SCIENTIFIC_CAP:,} B", flush=True)
        self.report("planned_before_tile_read")
        result = []
        for plan, record in zip(plans, self.records[first:], strict=True):
            pixels, receipts = self.sampler.measure(plan)
            record["reads"] = receipts
            self.spent += sum(a["network_bytes"] - a["metadata_network_bytes"] for a in receipts)
            if self.spent > SCIENTIFIC_CAP:
                raise ValueError("Scientific byte budget violation")
            result.append(pixels)
            self.report("measuring_registered_tiles")
            print(record["view"], int(np.isfinite(pixels).sum()), self.spent, flush=True)
        return result


def historical_groups(sampler, diagnose, day):
    groups = diagnose["metadata_for_down"](day)
    enriched = []
    for number, group in enumerate(groups):
        assets = []
        for asset in group:
            _, date, _, orbit = sampler.product_identity(asset["product"])
            if (number == 0 and date != day) or (number > 0 and date >= diagnose["CUT"]):
                raise ValueError("Current or historical same-track date outside protocol")
            assets.append(dict(**asset, date=date, relative_orbit=orbit, flight_direction="DESCENDING"))
        enriched.append(assets)
    if len({a["relative_orbit"] for group in enriched for a in group}) != 1:
        raise ValueError("Same track needs consistent relative orbit")
    return enriched


def opposite_groups(catalogue, diagnose, day, track):
    cases = catalogue["cases"][day]
    if track not in cases["selected_relative_orbits"]:
        raise ValueError("Only previously registered opposite-track observations are eligible")
    groups = sorted((g for g in cases["groups"] if int(g["relative_orbit"]) == track), key=lambda g: g["date"])
    if len(groups) != 2 or not groups[0]["date"] < groups[1]["date"] < diagnose["CUT"]:
        raise ValueError("Opposite history needs two distinct dates before July 19")
    return [[catalogue["assets"][key] for key in g["products"]] for g in groups]


def opposite_common(diagnose, profiles):
    """Couple support eligibility to the rotation before replacing a whole pair."""
    offsets = diagnose["sampling_offsets"]()
    disk, ring, _, rotations, _ = diagnose["layout"](offsets)
    usable = np.isfinite(profiles).all(axis=0)
    native = usable[:, disk]
    both = native & native[:, rotations[2]]
    return (both.mean(axis=1) >= .90) & (usable[:, ring].mean(axis=1) >= .90) & both[:, 0]


def acquire(scene, diagnose, reader):
    catalogue = json.loads((PUBLIC / "west_opposite_track_assets/assets.json").read_bytes())
    views = diagnose["VIEWS"]
    days = list(diagnose["LATE"])
    shapes = {d: scene[d]["points"].shape[:-1] for d in days}
    profiles = {d: np.full((5, *shapes[d]), np.nan, np.float32) for d in days}
    need = {d: np.ones(shapes[d][0], dtype=bool) for d in days}
    for day in days:
        prior = scene[day]["old_values"]
        if prior is not None:
            available = np.isfinite(prior).any(axis=(0, 2))
            profiles[day][:, available] = prior[:, available]
            need[day] = ~available

    requests = []
    desc_keys = []
    for day in days:
        data = scene[day]
        if data["zone"] != 31:
            raise ValueError("Late acquisition UTM zones disagree with the common orbit plan")
        if need[day].any():
            for i, (name, assets) in enumerate(zip(views, historical_groups(reader.sampler, diagnose, day), strict=True)):
                requests.append((f"{day}_{name}", assets, 31, data["points"][need[day]]))
                desc_keys.append((day, i))

    opposite_days = [d for d in days if need[d].any()]
    inverse = None
    if opposite_days:
        original = np.concatenate([scene[d]["points"][need[d]] for d in opposite_days])
        _, first, inverse = np.unique(original[:, 0], axis=0, return_index=True, return_inverse=True)
        unique = original[first]
        if not np.array_equal(unique[inverse], original):
            raise ValueError("Shared same-date candidate coordinate arrays are inconsistent")
        primary = opposite_groups(catalogue, diagnose, opposite_days[0], PRIMARY)
        if any(opposite_groups(catalogue, diagnose, d, PRIMARY) != primary for d in opposite_days):
            raise ValueError("Historical ascending pair differs despite a registered shared track")
        requests.extend((f"ascending_{PRIMARY}_{i+1}", group, 31, unique) for i, group in enumerate(primary))
    obtained = reader.measure(requests)
    for (day, i), samples in zip(desc_keys, obtained[:len(desc_keys)], strict=True):
        profiles[day][i, need[day]] = samples
    if opposite_days:
        sampled = np.stack(obtained[len(desc_keys):])[:, inverse]
        at = 0
        for day in opposite_days:
            end = at + int(need[day].sum())
            profiles[day][3:, need[day]] = sampled[:, at:end]
            at = end
        assert at == sampled.shape[1]

    selections = {}
    fallback_requests = []
    for day in days:
        primary_ready = opposite_common(diagnose, profiles[day])
        descent_ready = opposite_common(diagnose, profiles[day][:3])
        wanted = need[day] & descent_ready & ~primary_ready
        selections[day] = dict(primary_ready=primary_ready, wanted=wanted)
        if wanted.any():
            track = FALLBACK[day]
            fallback_requests.extend((f"{day}_fallback_{track}_{i+1}", group, 31, scene[day]["points"][wanted])
                                     for i, group in enumerate(opposite_groups(catalogue, diagnose, day, track)))
    fallback_profiles = iter(reader.measure(fallback_requests))
    ledger = {}
    for day in days:
        selection = selections[day]
        wanted = selection["wanted"]
        improved = 0
        if wanted.any():
            alternative = np.stack([next(fallback_profiles), next(fallback_profiles)])
            complete = opposite_common(diagnose, np.concatenate((profiles[day][:3, wanted], alternative)))
            profiles[day][3:, np.flatnonzero(wanted)[complete]] = alternative[:, complete]
            improved = int(complete.sum())
        ledger[day] = dict(common_before_fallback=int(selection["primary_ready"].sum()),
                           requested_fallback=int(wanted.sum()), added_fallback=improved,
                           complete_after_fallback=int(opposite_common(diagnose, profiles[day]).sum()))
    reader.report("measured_registered_tiles")
    return profiles, ledger


def audit(scene, diagnose, profiles):
    rank, cut, n, area = scene["scoring"]
    days = list(diagnose["LATE"])
    snapshot = rank.engine.earlier_score.snapshot
    compare = runpy.run_path(str(PUBLIC / "west_residual_coherence/study.py"))["compare"]
    daily = {}
    arms = (*SUPPORT_ARMS, "same_or_opposite", "same_or_opposite_rotated")
    hard = {name: {} for name in arms}
    soft = {name: {} for name in arms}
    for day in days:
        data = scene[day]
        calls, graph, role = (data[k] for k in ("calls", "graph", "role"))
        ready, values = diagnose["measure"](profiles[day])
        np.testing.assert_array_equal(ready, opposite_common(diagnose, profiles[day]))
        signal = {}
        for name, (confidence, gate, _) in ((k, v.T) for k, v in values.items()):
            active = ready & (confidence >= 8.) & (gate > 0.)
            penalty = np.nan_to_num(np.clip((confidence - 8.) / 8., 0., 1.) * gate, nan=0.)
            signal[name] = active, penalty
        for name, branch in (("same_or_opposite", "opposite"), ("same_or_opposite_rotated", "opposite_rotated")):
            same, same_penalty = signal["same"]
            opp, opp_penalty = signal[branch]
            signal[name] = same | opp, np.maximum(same_penalty, opp_penalty)
        roles = {}
        for name, (active, penalty) in signal.items():
            reduced = calls.copy()
            reduced[:, 0] -= penalty
            hard[name][day] = graph.mark(calls[~active])
            soft[name][day] = graph.mark(reduced[reduced[:, 0] >= cut])
            roles[name] = dict(hard_candidate_by_original_role=role_counts(role, active),
                               original_roles_below_cut_after_demotion=role_counts(role, reduced[:, 0] < cut))
        daily[day] = dict(common_support=role_counts(role, ready), outside_common_support=role_counts(role, ~ready),
                         geometric_disjoint_180_by_role={name: role_counts(role, ready & (values[name][:, 2] > 80))
                                                         for name in ("same", "opposite", "cross")}, arms=roles)

    def scores(arms):
        scored = {}
        for name, predictions in arms.items():
            identities = {d: compare(scene[d]["marks"], predictions[d]) for d in days}
            scored[name] = dict(point=snapshot(rank.engine.rank_inputs(predictions), cut, n, area),
                                true_ship_identities=identities)
        return scored

    estimates = {"hard_diagnostic_veto": scores(hard), "bounded_linear_demotion": scores(soft)}
    outside = {name: sum(daily[d]["outside_common_support"][name] for d in days)
               for name in ("explicit_nonship", "unmatched", "duplicate")}
    return dict(by_day=daily, **estimates, outside_common_support_original_extra_roles=outside,
                formal_confirmation_scored=False, prior_review_of_late_days=True,
                july_lock_for_new_method=False, changed_detection_rules=False,
                diagnostics_only=True, no_optical_input=True, minimum_history_contrast_db=8,
                common_support_fraction=.9)
