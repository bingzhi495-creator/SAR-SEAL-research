"""Replay the paired predicted-scale azimuth triplet on an inherited historical RD rank."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import os
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from sklearn.metrics import roc_auc_score


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
STACK = "west_existing_gate_stack"
EPOINT = (71, 252)
LPOINT = (136, 447)
EARLY = ("20200719", "20200724")
LATE = ("20200824", "20200910")
ARMS = ("azimuth_triplet", "rotation_triplet", "azimuth_parent_only", "rotation_parent_only")
FILES = ("lock.json", "results.json")
ZERO = np.zeros((1, 2), dtype=int)
DISK = np.asarray(sorted(((i, j) for i in range(-6, 7) for j in range(-6, 7)
                          if i*i + j*j <= 36), key=lambda p: (p[0]**2+p[1]**2, *p)))
RING = np.asarray([(i, j) for i in range(-5, 6) for j in range(-5, 6) if 9 <= i*i+j*j <= 25])


def load(relative):
    return SimpleNamespace(**runpy.run_path(str(PUBLIC / relative)))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def companion_centers(candidate, parents):
    return 2 * parents - candidate[:, None, None, :]


def choose_slots(parent, nearby, other_nearby):
    common = nearby.all(axis=1) & other_nearby.all(axis=1)
    qualified = common.sum(axis=-1) >= 16
    strength = np.where(common[:, None], parent, -np.inf)
    slots = np.argmax(strength, axis=-1)
    chosen = np.take_along_axis(parent, slots[..., None], axis=-1)[..., 0]
    return chosen, slots, qualified


def score_triplet(sampler, calls, offset, sample):
    start = calls[:, 1:].astype(int)
    anchors, exists = sampler.read(start, ZERO, "rd")
    if not exists.all():
        raise ValueError("An inherited comparison center has no measured RD value")
    parents = sample.parent_centers(start, offset)
    replica = companion_centers(start, parents)
    power, parent_exists = sampler.read(parents, DISK, "rd")
    near, near_exists = sampler.read(replica, 2 * DISK, "rd")
    chosen, slots, qualified = choose_slots(power, parent_exists, near_exists)
    this_peak = np.take_along_axis(near, slots[..., None], axis=-1)[..., 0]
    fixed_replica = replica + 2 * DISK[slots]
    small, ring_exists = sampler.read(fixed_replica, RING, "rd")
    joint = ring_exists.all(axis=1)
    good = qualified & (joint.sum(axis=-1) >= 12)
    present = good.any(axis=1)
    parent_delta = chosen - anchors[:, None]
    replica_delta = np.full(this_peak.shape, np.nan)
    for i, sign in zip(*np.nonzero(good), strict=True):
        background = np.median(small[i, :, sign][:, joint[i, sign]], axis=1)
        replica_delta[i, :, sign] = this_peak[i, :, sign] - background
    triplet = np.minimum(parent_delta, replica_delta)
    out = np.full((len(calls), len(ARMS)), np.nan)
    for k, field in enumerate((triplet, parent_delta)):
        out[present, 2*k:2*k+2] = np.where(good[:, None], field, -np.inf)[present].max(axis=2)
    counters = {
        "shared_parent_and_replica_choice_per_sign": qualified.sum(axis=0).tolist(),
        "complete_matched_background_per_sign": good.sum(axis=0).tolist(),
        "both_signs": int(good.all(axis=1).sum()),
        "either_sign": int(present.sum()),
    }
    return out, counters


def bounded_runtime(project):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    modules = ("west_azimuth_ambiguity", "west_burst_dual_look", "west_native_window_transfer")
    sys.path[:0] = [str(PUBLIC / x) for x in modules]
    sys.path[:0] = [str(project / x) for x in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    burst = load("west_burst_dual_look/burst_coverage.py")
    geometry = load("west_azimuth_ambiguity/geometry.py")
    def isolated(loader):
        before = set(sys.modules)
        ordered = sys.path[:]
        try:
            return loader()
        finally:
            for name in set(sys.modules) - before:
                source = getattr(sys.modules[name], "__file__", None)
                if source and any(Path(source).is_relative_to(root) for root in (PUBLIC, project)):
                    del sys.modules[name]
            sys.path[:] = ordered

    api = isolated(lambda: burst.native.bind(project))
    sample = isolated(lambda: load("west_azimuth_ambiguity/sample.py"))
    return burst, geometry, sample, api


def observed(data, project, day, high, runtime):
    burst, geometry, sample, api = runtime
    view, height, configs = burst.iterate(data, project, day, api)
    assignment = geometry.Assignment(len(view.xy))
    for chart, _, params, idx, coordinates, margin, lower, upper, _, _ in configs:
        assignment.retain(view, chart, params, idx, coordinates, margin, lower, upper)
    source, support = next((calls, ix) for scope, calls, ix in burst.scope_indexes(view) if scope == "full")
    indexes = {tuple(row[1:]): k for row, k in zip(source, support, strict=True)}
    idx = np.array([indexes[tuple(row[1:])] for row in high], dtype=int)
    has_geometry = assignment.width[0][idx] > 0
    agrees = assignment.owner[0] == assignment.owner[1]
    competitor = np.where(agrees, assignment.runner_width, assignment.width[1])
    rival_margin = np.where(agrees, assignment.runner_margin, assignment.margin[1])
    rival_owner = np.where(agrees, assignment.runner_owner, assignment.owner[1])
    guaranteed = geometry.outranks(assignment.width[0], assignment.margin[0], assignment.owner[0],
                                  competitor, rival_margin, rival_owner)
    use = has_geometry & guaranteed[idx]
    bank = "ossdd_dense_detector" if day in EARLY else "dense_later_replay"
    sparse, coverage = score_triplet(sample.TileSampler(data / bank / day), high[use], assignment.offset[idx[use]], sample)
    dense = np.full((len(high), len(ARMS)), np.nan)
    dense[use] = sparse
    dist = np.linalg.norm(assignment.offset[idx[use]], axis=1)
    coverage.update(input_alerts=len(high), geometry=int(has_geometry.sum()),
                    guaranteed_geometry=int(use.sum()), geometry_header_height_bounds=list(height),
                    nominal_offset_metres=[float(dist.min()), float(dist.max())] if len(dist) else None)
    return dense, coverage


def marks(frames, arm=None, threshold=None):
    result = {}
    for day, (graph, calls, values) in frames.items():
        chosen = np.ones(len(calls), dtype=bool) if threshold is None else ~(values[:, arm] > threshold)
        result[day] = graph.mark(calls[chosen])
    return result


def fit_guard(frames, cohorts, archive):
    baseline = {day: archive.seen(rows) for day, rows in cohorts.items()}
    output = {}
    for k, name in enumerate(ARMS):
        values = frames[EARLY[1]][2][:, k]
        trials = [None, *np.unique(np.r_[0., values[np.isfinite(values) & (values >= 0.)]]).tolist()]
        eligible = []
        for cut in trials:
            chosen = marks(frames, k, cut)
            if not all(baseline[d] <= archive.seen(rows) for d, rows in chosen.items()):
                continue
            nonship = sum(row[1] == "explicit_nonship" for rows in chosen.values() for row in rows)
            removed = sum(len(cohorts[d]) - len(rows) for d, rows in chosen.items())
            eligible.append((nonship, removed, cut is not None, -(cut or 0.), cut))
        negative, removed, _, _, cut = min(eligible)
        output[name] = dict(threshold=cut, removed_rows=removed, confirmed_nonships_remaining=negative,
                            ship_safe_choices=len(eligible), all_choices=len(trials))
    return output


def diagnose(frame):
    graph, calls, scores = frame
    indexed = {row[3]: row[1] for row in graph.mark(calls)}
    roles = np.array([indexed[graph.order[tuple(row[1:])]] for row in calls])
    observed = np.isfinite(scores).all(axis=1)
    if not np.array_equal(np.isfinite(scores), np.broadcast_to(observed[:, None], scores.shape)):
        raise ValueError("Physical conditions had uneven support")
    out = {}
    for i, name in enumerate(ARMS):
        value = scores[:, i]
        labeled = observed & np.isin(roles, ("tp", "explicit_nonship"))
        nonship = roles[labeled] == "explicit_nonship"
        out[name] = {
            "positive_by_role": dict(Counter(roles[observed & (value > 0)])),
            "known_auc_nonship": float(roc_auc_score(nonship, value[labeled]))
                if nonship.any() and not nonship.all() else None,
        }
    return dict(observed=dict(Counter(roles[observed])), missing=dict(Counter(roles[~observed])), arms=out)


def run(project, data, output):
    shared = load("west_static_sideband_handedness/study.py")
    archive = load("west_native_slant_crosslook_gate/study.py")
    runtime = bounded_runtime(project)
    stack = load(f"{STACK}/study.py")
    frozen = {}

    def callback(phase, r, cfar, frames, cuts, n, area):
        print("Triplet source stage", phase, flush=True)
        cohort, support = {}, {}
        for day, (graph, fields, masks) in frames.items():
            stacked = fields["stacked"]
            original = stacked[(~masks["either"]) & (stacked[:, 0] >= cuts["stacked"])]
            if day == EARLY[0]:
                values = np.full((len(original), len(ARMS)), np.nan)
            else:
                values, support[day] = observed(data, project, day, original, runtime)
                print(day, support[day]["either_sign"], "/", len(original), flush=True)
            cohort[day] = graph, original, values
        baseline = marks(cohort)
        reference = shared.points(archive, baseline)
        fixed = tuple(reference["fixed"][key] for key in ("ships", "extras"))
        if fixed != (EPOINT if phase == "calibration" else LPOINT):
            raise ValueError(f"Inherited work point changed: {phase}/{fixed}")
        diagnostics = {day: diagnose(cohort[day]) for day in support}
        if phase == "calibration":
            frozen.update(fit_guard(cohort, baseline, archive))
            archive.write(output / "lock.json", dict(protocol_sha256=digest(HERE / "PROTOCOL_ZH.md"),
                prior_lock_sha256=digest(PUBLIC / STACK / "lock.json"), inherited_cut=cuts["stacked"],
                predates_new_late_view=True, baseline=reference, coverage=support,
                gates=frozen, diagnosis=diagnostics))
            print("Triplet frozen", {k: a["threshold"] for k, a in frozen.items()}, flush=True)
            return
        if not frozen or not (output / "lock.json").is_file():
            raise ValueError("Missing July artifact before historical diagnostics")
        results = {}
        for i, k in enumerate(ARMS):
            selected = marks(cohort, i, frozen[k]["threshold"])
            ids = {}
            for day, values in selected.items():
                old, new = archive.seen(baseline[day]), archive.seen(values)
                ids[day] = dict(lost=len(old-new), gained=len(new-old))
            results[k] = dict(working_points=shared.points(archive, selected), identity_change=ids)
        archive.write(output / "results.json", dict(lock=digest(output / "lock.json"),
            prior_results_sha256=digest(PUBLIC / STACK / "results.json"), baseline=reference, coverage=support,
            outcomes=results, diagnosis=diagnostics, new_waveforms_read=False, new_weights_trained=False,
            official_confirmation_scored=False))

    with TemporaryDirectory(prefix="baseline_stack_", dir=output) as scratch:
        stack.run(project, data, Path(scratch), observer=callback)
        for f in FILES:
            if (PUBLIC / STACK / f).read_bytes() != (Path(scratch) / f).read_bytes():
                raise ValueError(f"Baseline changed {f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify:
        run(args.project, args.data, HERE)
        return
    with TemporaryDirectory(prefix="triplet_independent_", dir=HERE) as temp:
        run(args.project, args.data, Path(temp))
        if any((Path(temp) / f).read_bytes() != (HERE / f).read_bytes() for f in FILES):
            raise ValueError("Two clean runs gave different receipts")
    receipt = dict(byte_identical_independent=True,
                   sha256={f: digest(HERE / f) for f in (*FILES, "PROTOCOL_ZH.md", "study.py")})
    (HERE / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
