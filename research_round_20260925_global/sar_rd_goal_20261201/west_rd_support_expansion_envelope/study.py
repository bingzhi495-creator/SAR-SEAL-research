"""Compare exact fixed-pool score-feasibility bounds after widening West masks."""
import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np


HERE = Path(__file__).resolve().parent
MAIN = HERE.parent / "west_rd_missed_ship_opportunity"
spec = spec_from_file_location("west_missed_opportunity", MAIN / "study.py")
primary = module_from_spec(spec)
spec.loader.exec_module(primary)
shared = primary.shared
read = primary.base.read
write = shared.write
WIDTHS = (.5, 1., 2., None)
SUPPORTS = ("existing_joint", "any_short_vh", "short_vh_or_old")
CLASSES = ("explicit_nonship", "unmatched")
MODES = ("direction_at_original_cut", "free_bidirectional")
FILES = ("lock.json", "results.json")


def interval(score, above, mask, limit, free):
    lower, upper = score.copy(), score.copy()
    may_lower = mask if free else mask & above
    may_raise = mask if free else mask & ~above
    if limit is None:
        lower[may_lower], upper[may_raise] = -np.inf, np.inf
    else:
        lower[may_lower] -= limit
        upper[may_raise] += limit
    return lower, upper


def bound(frames, cut, mask, width, mode):
    intervals = {day: interval(part["scores"], part["above"], part["masks"][mask], width,
                               mode == "free_bidirectional") for day, part in frames.items()}

    def max_ships(threshold):
        return sum(primary.maximum(part["graph"], intervals[day][1] >= threshold, part["graph"].ship_ids)
                   for day, part in frames.items())

    def forced_background(threshold, charge):
        return sum(int(np.count_nonzero((intervals[day][0] >= threshold) & np.isin(part["roles"], charge)))
                   for day, part in frames.items())

    def removeable_limit(charge):
        minima = np.concatenate([intervals[day][0][np.isin(part["roles"], charge)] for day, part in frames.items()])
        finite = minima[np.isfinite(minima)]
        if len(finite) < 4:
            return dict(min_threshold_must_exceed=None, optimistic_one_to_one=max_ships(-np.inf))
        necessary = float(np.sort(finite)[::-1][3])
        threshold = np.nextafter(necessary, np.inf)
        assert forced_background(threshold, charge) <= 3
        return dict(min_threshold_must_exceed=necessary, optimistic_one_to_one=max_ships(threshold))

    return dict(
        fixed_threshold=dict(
            invariant_explicit_nonships=forced_background(cut, ("explicit_nonship",)),
            invariant_unassociated=forced_background(cut, ("unmatched",)),
            optimistic_one_to_one=max_ships(cut)),
        any_shared_threshold=dict(charged_background=removeable_limit(CLASSES),
                                  confirmed_nonships_only=removeable_limit(("explicit_nonship",))))


def check_interval():
    score = np.array([-.4, .2, .3, -.5])
    above = score >= 0
    support = np.array([True, True, False, False])
    lo, hi = interval(score, above, support, .5, False)
    np.testing.assert_allclose(lo, [-.4, -.3, .3, -.5])
    np.testing.assert_allclose(hi, [.1, .2, .3, -.5])
    lo, hi = interval(score, above, support, None, True)
    assert np.isneginf(lo[:2]).all() and np.isposinf(hi[:2]).all()
    np.testing.assert_array_equal(lo[2:], score[2:])
    np.testing.assert_array_equal(hi[2:], score[2:])


def run(project, data, output):
    check_interval()
    memory = {}
    original = primary.frame_report

    def take_frame(graph, scores, supported, raw, ready, cut):
        summary, frame = original(graph, scores, supported, raw, ready, cut)
        assert np.all(~supported | (raw & ready))
        frame["masks"] = dict(existing_joint=supported, any_short_vh=raw, short_vh_or_old=raw | ready)
        memory[["20200824", "20200910"][len(memory)]] = frame
        return summary, frame

    def save_with_scope(path, value):
        if path.name == "lock.json":
            value = dict(value, expansion_masks=SUPPORTS, expansion_modes=MODES, expansion_widths=WIDTHS,
                         baseline_audit_lock_sha256=sha256((MAIN/"lock.json").read_bytes()).hexdigest())
        write(path, value)

    with patch.multiple(primary, HERE=HERE, frame_report=take_frame):
        with patch.multiple(shared, NEW_FEATURES=primary.prior.FEATURES, measure=primary.prior.measurement,
                            write=save_with_scope):
            primary.run(project, data, output)

    intermediate = read(output / "results.json")
    earlier = read(MAIN / "results.json")
    assert intermediate["by_date"] == earlier["by_date"]
    cut = intermediate["old_high_point"]["threshold"]
    families = {}
    for name in SUPPORTS:
        families[name] = dict(
            eligible_candidates=sum(int(d["masks"][name].sum()) for d in memory.values()),
            eligible_high_at_original_cut=sum(int((d["masks"][name] & d["above"]).sum()) for d in memory.values()),
            bounds={mode: {("unbounded" if w is None else str(w)): bound(memory, cut, name, w, mode)
                           for w in WIDTHS} for mode in MODES})
    for w in (.5, 1., 2.):
        q = families["existing_joint"]["bounds"]["direction_at_original_cut"][str(w)]["any_shared_threshold"]
        old = earlier["single_threshold_envelopes"][str(w)]
        assert q["charged_background"]["optimistic_one_to_one"] == old["count_explicit_nonship_and_unassociated"]["optimistic_one_to_one"]
        assert q["confirmed_nonships_only"]["optimistic_one_to_one"] == old["count_only_explicit_nonships"]["optimistic_one_to_one"]
    r = dict(whole_candidate_count=sum(len(d["scores"]) for d in memory.values()),
             whole_candidate_geometric_ceiling=sum(x["full_pool_one_to_one"] for x in intermediate["by_date"].values()),
             locked_high=intermediate["old_high_point"], locked_strict=intermediate["old_strict_point"],
             support_sets=families, charged_extras_budget=3, reference_match_m=200,
             formal_confirmation_scored=False, optimistic_use_of_late_reference=True,
             lock_sha256=sha256((output/"lock.json").read_bytes()).hexdigest())
    write(output/"results.json", r)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify and any((HERE / name).exists() for name in FILES):
        raise FileExistsError("Preserve the existing support-expansion result.")
    with TemporaryDirectory(prefix="west_support_envelope_", dir=HERE) as scratch:
        output = Path(scratch)
        run(args.project, args.data, output)
        if args.verify:
            digests = {}
            for name in FILES:
                payload = (output / name).read_bytes()
                if payload != (HERE / name).read_bytes():
                    raise ValueError(f"Independent exact replay differs in {name}.")
                digests[name] = sha256(payload).hexdigest()
            write(HERE/"verification.json", dict(byte_exact=digests, formal_confirmation_scored=False))
        else:
            for name in FILES:
                (output/name).replace(HERE/name)


if __name__ == "__main__":
    main()
