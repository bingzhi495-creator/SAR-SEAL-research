"""Retrospective one-to-one capacity of a geographically restricted decrement layer."""

from collections.abc import Mapping

import numpy as np

from west_native_window_transfer.bounds import _max_ship_matches


EXTRA_POLICIES = {
    "benchmark": ("explicit_nonship", "unmatched", "duplicate"),
    "explicit_only": ("explicit_nonship",),
    "count_ambiguous": ("explicit_nonship", "unmatched", "duplicate", "ignored"),
}
OTHER_ROLES = ("explicit_nonship", "unmatched", "ignored")


def catalog_ceiling(banks, protected, extra_budget, frozen_thresholds, *,
                    retain_anchors_at=None, maximum_decrement=np.inf):
    """Evaluate one common inclusive cutoff for all dates in one analysis scope.

    Each CandidateBank.adjustable mask must already encode verified catalog
    support and the registered location radius. A protected mask makes its rows
    unadjustable. When retain_anchors_at is supplied, protected rows emitted at
    that cutoff must still be emitted over the retrospective curve.

    The oracle can independently lower scores within the allowed interval.
    The decrement cap may be a scalar or a date-to-candidate-array mapping. At
    a cutoff, a maximum matching on mandatory rows can extend to a maximum
    matching on eligible rows while preserving every already matched mandatory
    row. Omitting all other optional rows minimizes extras simultaneously. This
    exact favorable assignment bounds the operational greedy judge.

    The returned curve contains each positive capacity at its highest admissible
    cutoff, which minimizes extras for every listed identity policy. The same
    role counts support all policy summaries. The benchmark remains primary.
    """
    if not banks or set(banks) != set(protected):
        raise ValueError("Supply matching nonempty date keys for banks and protected masks.")
    if not isinstance(extra_budget, (int, np.integer)) or extra_budget < 0:
        raise ValueError("The area budget must be a nonnegative integer.")
    has_row_caps = isinstance(maximum_decrement, Mapping)
    if has_row_caps and set(maximum_decrement) != set(banks):
        raise ValueError("Candidate decrement caps must use the bank date keys.")
    if retain_anchors_at is not None and not np.isfinite(retain_anchors_at):
        raise ValueError("The anchor retention cutoff must be finite.")

    prepared = {}
    highest_cutoff = np.inf
    for day, bank in banks.items():
        scores = np.asarray(bank.scores, dtype=float)
        support = np.asarray(bank.adjustable)
        anchors = np.asarray(protected[day])
        if (scores.ndim != 1 or not np.isfinite(scores).all()
                or support.dtype != bool or support.shape != scores.shape
                or anchors.dtype != bool or anchors.shape != scores.shape
                or len(bank.neighbors) != len(scores)):
            raise ValueError(f"Unaligned candidate fields for {day}.")
        roles = np.array(["ship" if len(ships) else other for ships, other in bank.neighbors], dtype=str)
        if len(roles) and not np.isin(roles, ("ship", *OTHER_ROLES)).all():
            raise ValueError(f"Unknown candidate role for {day}.")
        cap = np.asarray(maximum_decrement[day] if has_row_caps else maximum_decrement, dtype=float)
        if cap.shape != (scores.shape if has_row_caps else ()) or np.isnan(cap).any() or (cap < 0).any():
            raise ValueError(f"Invalid maximum decrement for {day}.")
        editable = support & ~anchors & (cap > 0.)
        required = anchors & (scores >= retain_anchors_at) if retain_anchors_at is not None else np.zeros_like(anchors)
        if required.any():
            highest_cutoff = min(highest_cutoff, float(scores[required].min()))
        lower = np.where(editable, scores - cap, scores)
        prepared[day] = dict(scores=scores, lower=lower, roles=roles, support=support,
                             anchors=anchors, editable=editable, required=required)

    def assess(cutoff):
        by_day = {}
        for day, row in prepared.items():
            scores, lower, roles = row["scores"], row["lower"], row["roles"]
            eligible = scores >= cutoff
            mandatory = lower >= cutoff
            eligible_ships = eligible & (roles == "ship")
            mandatory_ships = mandatory & (roles == "ship")
            upper = _max_ship_matches(banks[day], eligible_ships)
            floor = _max_ship_matches(banks[day], mandatory_ships)
            counts = {role: int(np.count_nonzero(mandatory & (roles == role))) for role in OTHER_ROLES}
            counts["duplicate"] = int(mandatory_ships.sum()) - floor
            by_day[day] = dict(ships=upper, mandatory_roles=counts, mandatory_ship_matches=floor,
                               eligible=int(eligible.sum()), mandatory=int(mandatory.sum()),
                               optional=int(np.count_nonzero(eligible & ~mandatory)))
        priors = (*OTHER_ROLES, "duplicate")
        return dict(threshold=float(cutoff) if np.isfinite(cutoff) else None,
                    anchor_emission_requirement_met=bool(cutoff <= highest_cutoff),
                    ships=sum(row["ships"] for row in by_day.values()),
                    mandatory_roles={role: sum(row["mandatory_roles"][role] for row in by_day.values())
                                     for role in priors},
                    by_day=by_day)

    # Relaxing the common threshold can only add eligible and mandatory calls.
    # Costs cannot improve until the threshold is raised, so ship breakpoints
    # alone suffice to enumerate the minimum-extra frontier.
    ship_breakpoints = np.unique(np.concatenate(
        [row["scores"][row["roles"] == "ship"] for row in prepared.values()]))[::-1]
    first = assess(highest_cutoff)
    curve = [first] if first["ships"] else []
    last_capacity = first["ships"]
    for cutoff in ship_breakpoints[ship_breakpoints < highest_cutoff]:
        point = assess(cutoff)
        if point["ships"] > last_capacity:
            curve.append(point)
            last_capacity = point["ships"]

    def summary(roles):
        eligible = []
        points = curve if first["ships"] else [first, *curve]
        for point in points:
            extras = sum(point["mandatory_roles"][role] for role in roles)
            if extras <= extra_budget:
                eligible.append(dict(ships=point["ships"], extras=extras, threshold=point["threshold"]))
        if not eligible:
            return dict(area=None, area_and_precision90=None)
        # Keeping the zero-alarm operating state records attainable zero recall.
        area = eligible[-1]
        joint = [p for p in eligible if p["ships"] > 0 and p["ships"] >= 9 * p["extras"]]
        return dict(area=area, area_and_precision90=joint[-1] if joint else None)

    frozen = {}
    for name, cutoff in frozen_thresholds.items():
        if cutoff is not None and not np.isfinite(cutoff):
            raise ValueError(f"Frozen cutoff {name} must be finite or None.")
        frozen[name] = None if cutoff is None else assess(cutoff)
    return dict(
        extra_budget=int(extra_budget),
        highest_cutoff_preserving_anchor_emissions=float(highest_cutoff) if np.isfinite(highest_cutoff) else None,
        bank_geometry={day: {field: int(row[field].sum()) for field in
                            ("support", "anchors", "editable", "required")} for day, row in prepared.items()},
        extra_policies=EXTRA_POLICIES.copy(),
        frozen=frozen,
        minimum_extra_curve=curve,
        retrospective={policy: summary(roles) for policy, roles in EXTRA_POLICIES.items()},
    )
