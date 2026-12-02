"""Train and compare complete RD routing with hand-measured local fallback features."""

import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "west_pulse_mamba"))
from pulse_model import PulseHead, model
from score_ground import metrics


HEADS = ("dense", "native64", "wrong64", "native_scalar")
LATER = ("20200824", "20200910")


def dense_features(patches, observed):
    n = len(patches)
    pixels = patches.reshape(n, 2, 25).astype("f8")
    mask = observed.reshape(n, 25)
    assert mask[:, 12].all() and np.all(mask.sum(1) >= 4)
    outer = mask.copy()
    outer[:, 12] = False
    median = np.ma.median(np.ma.array(pixels, mask=np.broadcast_to(~outer[:, None], pixels.shape)),
                          axis=2).filled(0)
    contrast = pixels[:, :, 12] - median
    safe = np.where(mask[:, None], pixels, 0.)
    average = safe.sum(axis=2) / mask.sum(axis=1)[:, None]
    centered = np.where(mask[:, None], safe - average[:, :, None], 0.)
    energy = np.linalg.norm(centered, axis=2).prod(axis=1)
    correlation = np.sum(centered[:, 0] * centered[:, 1], axis=1) / np.maximum(energy, 1e-12)
    top = np.argsort(-np.where(mask[:, None], pixels, -np.inf), axis=2, kind="stable")[:, :, :3]
    coincident = np.any(top[:, 0, :, None] == top[:, 1, None, :], axis=2).mean(axis=1)
    return np.column_stack((contrast, correlation, coincident)).astype("f4")


def routes(base, dense, native, repeated, wrong, scalar, support, nine):
    assert len(base) == len(support) == len(nine)
    assert np.all(nine <= support)
    return dict(ordinary=base, dense_only=dense, single_no_fallback=np.where(support, native, base),
                single_plus_dense=np.where(support, native, dense),
                three_stage=np.where(nine, repeated, np.where(support, native, dense)),
                three_stage_wrong=np.where(nine, repeated, np.where(support, wrong, dense)),
                three_stage_scalar=np.where(nine, repeated, np.where(support, scalar, dense)))


def bank(data, day, scope):
    prefix = scope + "_"
    with np.load(data/"rd_masked_patch_rank"/f"{day}_patches.npz", allow_pickle=False) as z:
        calls = z[prefix+"calls"]
        dense = dense_features(z[prefix+"patches"], z[prefix+"mask"])
    np.testing.assert_array_equal(calls, model.original(day, data, scope))
    raw = np.zeros((len(calls), 2, 4), "f4")
    ready = np.zeros(len(calls), bool)
    long = ready.copy()
    if day != "20200719":
        with np.load(data/HERE.name/f"{day}_native.npz", allow_pickle=False) as physical:
            np.testing.assert_array_equal(calls, physical[prefix+"calls"])
            raw = physical[prefix+"features"]
            ready = physical[prefix+"measured"]
            long = physical[prefix+"long"]
            assert np.all(long <= ready)
            assert raw.shape == (len(calls), 2, 4)
    return calls, dense, raw, ready, long


def labeled(data, day):
    calls, dense, raw, valid, _ = bank(data, day, "train")
    anchors, labels, weak, _ = model.prior.samples(day, data)
    with np.load(data/"peak_aligned_identity"/f"{day}_blind.npz", allow_pickle=False) as old:
        np.testing.assert_array_equal(old["calls"], calls)
        feature = old["features"][:, :24].astype("f8")
    lookup = {x.tobytes(): i for i, x in enumerate(feature)}
    assert len(lookup) == len(feature)
    all_rows = np.vstack((anchors, weak["random"]))
    rows = np.array([lookup[v.tobytes()] for v in all_rows])
    assert len(rows) == len(set(rows))
    ids = np.r_[labels.astype(int), np.full(len(weak["random"]), 2)]
    return calls[rows], dense[rows], raw[rows], ids, valid[rows]


def design(score, x):
    return np.column_stack((score, x)).astype("f4")


def fit(data, cutoff):
    a = [labeled(data, day) for day in model.prior.EARLY]
    total_score = np.concatenate([v[0][:, 0] for v in a])
    total_raw = np.vstack([v[1] for v in a])
    total_target = np.concatenate([v[3] for v in a])
    calls, _, features, role, supported = a[-1]
    native = features[supported]
    scores = calls[supported, 0]
    ids = role[supported]
    examples = dict(dense=(total_score, total_raw, total_target),
                    native64=(scores, native[:, 0], ids), wrong64=(scores, native[:, 1], ids),
                    native_scalar=(scores, np.zeros((len(scores), 4)), ids))
    parameters = {}
    summary = {}
    for arm, (original, feat, target) in examples.items():
        array = design(original, feat)
        mean, scale = array.mean(axis=0), np.maximum(array.std(axis=0), .1)
        parameters[arm+"_mean"], parameters[arm+"_scale"] = mean, scale
        x = torch.from_numpy(model.standardize(array, mean, scale))
        y = torch.from_numpy(target)
        base = torch.from_numpy(array[:, 0].copy())
        active = base >= cutoff
        boats = active & (y == 1)
        nonships = active & (y == 0)
        assert boats.any() and nonships.any()
        buffer = torch.minimum((base[boats]-cutoff)/2, torch.full_like(base[boats], .1))

        def protected(score, unused_y, unused_arm, unused_pairs):
            keep = F.softplus((cutoff + buffer - score[boats])/.15).mean()
            reject = F.softplus((score[nonships] - cutoff + .10)/.15).mean()
            return (8*keep + reject)/9

        summary[arm] = dict(roles=Counter(target.tolist()), active_boats=int(boats.sum()),
                            active_nonships=int(nonships.sum()), seeds={})
        for seed in model.SEEDS:
            values, report = model.fit(x, base, y, arm, None, seed, primary=protected)
            parameters.update({f"{arm}_{seed}_{k}": v for k,v in values.items()})
            summary[arm]["seeds"][str(seed)] = report
    np.savez(data/HERE.name/"head_weights.npz", **parameters)
    model.prior.put("training.json", dict(architectures=summary, updates=model.UPDATES,
        reference_threshold=cutoff, old_sequence_source="west_long_pulse_mamba repeat64",
        native_training_day="20200724", dense_training_days=model.prior.EARLY))


def head(score, raw, w, name):
    x = model.standardize(design(score, raw), w[name+"_mean"], w[name+"_scale"])
    penalty = np.mean([model.MAX_PENALTY * expit(model.predict(x, w, name, seed))
                       for seed in model.SEEDS], axis=0)
    return score - penalty


def repeated_models(data):
    location = data/"west_long_pulse_mamba"
    received = torch.load(location/"weights.pt", map_location="cpu", weights_only=True)
    nets = []
    for seed in model.SEEDS:
        net = PulseHead("mamba")
        net.load_state_dict(received[f"repeat64_{seed}"])
        nets.append(net.eval())
    return tuple(nets)


def sequence(data, day, scope, calls, nets):
    base = calls[:, 0].copy()
    if day == "20200719":
        return base, np.zeros(len(calls), bool)
    with (np.load(data/"west_long_pulse_mamba"/"scales.npz", allow_pickle=False) as s,
          np.load(data/"west_pulse_mamba"/f"{day}_features.npz", allow_pickle=False) as v):
        np.testing.assert_array_equal(calls, v[scope+"_calls"])
        available = v[scope+"_measured"]
        values = np.clip((v[scope+"_features"][available]-s["center"])/s["scale"], -5, 5).astype("f4")
        orig = np.clip((base[available]-s["s_center"])/s["s_scale"], -5, 5).astype("f4")
    with torch.inference_mode():
        delta = np.concatenate([torch.stack([net(torch.from_numpy(np.tile(values[i:i+384], (1, 4, 1))),
                      torch.from_numpy(orig[i:i+384])) for net in nets]).mean(0).numpy()
                      for i in range(0, len(values), 384)])
    base[available] -= delta
    return base, available


def replay(data, day, nets):
    cache = data/HERE.name
    scopes = ("full",) if day in model.prior.EARLY else ("full", "sub")
    coverage = {}
    for scope in scopes:
        calls, dense, raw, valid, long = bank(data, day, scope)
        base = calls[:, 0]
        old, nine = sequence(data, day, scope, calls, nets)
        assert np.all(nine <= valid)
        with np.load(cache/"head_weights.npz", allow_pickle=False) as w:
            d = head(base, dense, w, "dense")
            n = head(base, raw[:, 0], w, "native64")
            wrong = head(base, raw[:, 1], w, "wrong64")
            scalar = head(base, np.zeros((len(base), 4)), w, "native_scalar")
        options = routes(base, d, n, old, wrong, scalar, valid, nine)
        result = {}
        for name, score in options.items():
            assert np.isfinite(score).all() and np.all(score <= base) and np.all(base-score <= 2.50001)
            order = np.argsort(-score, kind="stable")
            ranked = np.column_stack((score[order], calls[order, 1:]))
            np.testing.assert_array_equal(ranked[np.argsort(order), 1:], calls[:, 1:])
            result[name] = ranked
        where = dict(nine_track=int(nine.sum()), single_track_only=int((valid & ~nine).sum()),
                     measured_RD_ground_only=int((~valid).sum()))
        assert sum(where.values()) == len(calls)
        coverage[scope] = dict(total=len(calls), full_route=where, eligible_long256=int(long.sum()))
        suffix = "" if scope == "full" else "_sub"
        np.savez_compressed(cache/f"{day}{suffix}_calls.npz", **result)
    metadata = model.prior.get(HERE.parent/"candidate_background_control"/f"scan_{day}.json")
    model.prior.put(f"scan_{day}.json", dict(metadata, inference_coverage=coverage))


def common_threshold(data, cutoff):
    cells = defaultdict(Counter)
    reference = defaultdict(list)
    day_map = {}
    for day in LATER:
        cases, transform, inverse = model.SCORE.reference_sets(day, data)
        day_map[day] = {}
        for scope, subtitle in (("full_supported", ""), ("external_supported", "_sub")):
            refs, area = cases[scope]
            count = sum(k == "ship" for k,_ in refs)
            reference[scope].append((count, area))
            part = {}
            with np.load(data/HERE.name/f"{day}{subtitle}_calls.npz", allow_pickle=False) as z:
                for name in z.files:
                    marked = model.SCORE.mark(z[name], refs, transform, inverse)
                    tallies = Counter(k for score,k in marked if score >= cutoff)
                    cells[scope,name].update(tallies)
                    part[name] = metrics(tallies, count, area, cutoff)
            day_map[day][scope] = part
    by_scope = defaultdict(dict)
    for (scope, arm), tallies in cells.items():
        count, area = np.array(reference[scope]).sum(axis=0)
        by_scope[scope][arm] = metrics(tallies, int(count), float(area), cutoff)
    previous = model.prior.get(HERE.parent/"west_long_pulse_mamba"/"common_cutoff.json")["results"]
    assert all(values["ordinary"] == previous[scope]["ordinary"] for scope,values in by_scope.items())
    model.prior.put("common_cutoff.json", dict(results=by_scope, by_day=day_map, old_cutoff=cutoff))


def run(data, stage, deps):
    if deps:
        sys.path.insert(0, str(deps))
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    model.prior.HERE = model.SCORE.HERE = HERE
    main = model.prior.get(HERE.parent/"dense_polar_channels"/"thresholds.json")
    cutoff = main["locks"]["aligned"]["cal_recall80"]
    if stage == "calibrate":
        fit(data, cutoff)
        nets = repeated_models(data)
        for day in model.prior.EARLY:
            replay(data, day, nets)
        model.SCORE.calibrate(data)
        return
    lock = HERE/"thresholds.json"
    digest = hashlib.sha256(lock.read_bytes()).hexdigest()
    assert model.prior.get(lock)["ships"] == 88
    nets = repeated_models(data)
    for day in LATER:
        replay(data, day, nets)
    model.SCORE.evaluate(data)
    common_threshold(data, cutoff)
    assert hashlib.sha256(lock.read_bytes()).hexdigest() == digest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("calibrate", "evaluate"))
    cli.add_argument("data", type=Path)
    cli.add_argument("--deps", type=Path)
    args = cli.parse_args()
    run(args.data, args.stage, args.deps)

