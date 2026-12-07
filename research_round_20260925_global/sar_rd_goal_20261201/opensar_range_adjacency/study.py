"""Evaluate range-adjacent power-spectrum similarity against fixed coordinate controls."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
INTAKE = PUBLIC / "opensar_2228_targeted_intake"
sys.path.insert(0, str(INTAKE))
import frozen_study as source
from geojoin import load_join

TAIL = runpy.run_path(str(PUBLIC / "opensar_spectral_tail_holdout" / "study.py"))
REFERENCE = runpy.run_path(str(PUBLIC / "rd_disjoint_spectral_rank" / "study.py"))
ORIGINAL_FEATURE = REFERENCE["feature_sets"]
FEATURE_MODE = {"baseline": "zero", "adjacent": "adjacent", "range_shuffle": "range_shuffle",
                "frequency_shift": "frequency_shift"}
PROTOCOL_SHA = "4b57d1015c80c42807f25577ed65efdae94f4c153a5c67c4eda7f35870216aa9"
RANGE_GROUPS = (np.arange(8, 25), np.arange(8), np.arange(25, 33))
HANN = np.hanning(64)


def permutations():
    rng = np.random.default_rng(20261207)
    return tuple(tuple(np.r_[group[0], rng.permutation(group[1:-1]), group[-1]]
                       for group in RANGE_GROUPS) for _ in range(7))


SHUFFLES = permutations()


def structure(left, right, middle):
    wing = np.median(np.r_[left, right])
    core = np.median(middle)
    return np.array((core, wing))


def similarity(spectrum, groups, offsets=(0,)):
    result = []
    for columns in groups:
        a, b = spectrum[:, columns[:-1]], spectrum[:, columns[1:]]
        affinities = [np.sqrt(a * np.roll(b, k, axis=0)).sum(axis=0) for k in offsets]
        result.append(np.mean(affinities, axis=0))
    middle, left, right = result
    return structure(left, right, middle)


def get_features(signal, shift):
    inherited = ORIGINAL_FEATURE(signal, shift)
    p = np.abs(np.fft.fft(signal[32:96] * HANN[:, None], axis=0, norm="ortho"))**2
    common = np.median(np.c_[p[:, :8], p[:, 25:]], axis=1)
    excess = np.maximum(p - common[:, None], 0)
    energy = excess.sum(axis=0)
    q = np.divide(excess, energy, where=energy > 0, out=np.full_like(excess, 1 / 64))
    intact = inherited["zero"]
    shuffled = np.median([similarity(q, g) for g in SHUFFLES], axis=0)
    return inherited | {
        "adjacent": np.r_[intact, similarity(q, RANGE_GROUPS)],
        "range_shuffle": np.r_[intact, shuffled],
        "frequency_shift": np.r_[intact, similarity(q, RANGE_GROUPS, offsets=(-8, 8))],
    }


def calibrated(project, data):
    if sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest() != PROTOCOL_SHA:
        raise ValueError("Frozen protocol changed")
    # Reuse the exact existing waveform joins. The same feature callback serves fit and validation.
    REFERENCE["training"].__globals__["feature_sets"] = get_features
    train, _ = REFERENCE["training"](project, data)
    val, _ = REFERENCE["validation"](project)
    groups_train, groups_val = ({r[0] for r in rows} for rows in (train, val))
    if (len(groups_train) != 10 or len(groups_val) != 2 or groups_train & groups_val
            or Counter(r[2] for r in train) != {0: 86, 1: 265}
            or Counter(r[2] for r in val) != {0: 111, 1: 87}
            or {p[-4:] for p in groups_train | groups_val} & set(source.study.SCENES)):
        raise ValueError("Source split differs from the prior study")
    locked = json.loads((PUBLIC / "rd_disjoint_spectral_rank" / "lock.json").read_bytes())
    fitted, calibration = {}, {}
    vy = np.array([r[2] for r in val])
    vg = np.array([r[0][-4:] for r in val])
    for name, feature in FEATURE_MODE.items():
        weights, predict = REFERENCE["fit"](train, feature)
        digest = sha256(weights.astype("<f8").tobytes()).hexdigest()
        scores = REFERENCE["score"](val, feature, predict)
        cuts = TAIL["lock_threshold"](vy, scores, vg)
        if name == "baseline":
            if digest != locked["model"]["zero"]["model_parameters_sha256"]:
                raise ValueError("Inherited baseline changed")
            cuts["original_foldout_recall80"] = locked["model"]["zero"]["threshold"]
        x = np.vstack([r[3][feature] for r in train])
        rank = np.linalg.matrix_rank(x - x.mean(axis=0), tol=1e-8)
        fitted[name] = feature, predict
        calibration[name] = {"sha256": digest, "feature_slots": x.shape[1], "centered_rank": int(rank),
                             "thresholds": cuts,
                             "scenes": {g: TAIL["evaluate"](y, s, cuts)
                                        for g, (y, s) in TAIL["group_values"](vy, scores, vg).items()}}
    ordinary = sum(len(g) - 1 for g in RANGE_GROUPS) * len(SHUFFLES)
    original = sum(int(np.sum(np.abs(np.diff(g)) == 1)) for perm in SHUFFLES for g in perm)
    return fitted, {"protocol_sha256": PROTOCOL_SHA, "fits": calibration,
                    "train_scopes": len(groups_train), "calibration_scopes": sorted({p[-4:] for p in groups_val}),
                    "train_counts": {"ship": 265, "explicit_nonship": 86},
                    "calibration_counts": {"ship": 87, "explicit_nonship": 111},
                    "shuffled_original_adjacent_edges": original, "shuffled_edges": ordinary}


def paired_ranking(role, score, bright):
    cut = np.quantile(bright, (.25, .5, .75)) if len(bright) else []
    quartile = np.searchsorted(cut, bright, side="right")
    wins, ties, pairs = 0, 0, 0
    for k in range(4):
        group = quartile == k
        f = REFERENCE["rank_counts"](role[group], score[group])
        wins += f["wins"]
        ties += f["ties"]
        pairs += f["pairs"]
    return dict(pairs=pairs, wins=wins, ties=ties, auc=(wins + .5 * ties) / pairs if pairs else None)


def count_changes(y, flag, reference):
    return {name: {"added": int(np.sum((y == role) & flag & ~reference)),
                   "removed": int(np.sum((y == role) & reference & ~flag))}
            for role, name in enumerate(("explicit_nonship", "ship"))}


def test(fitted, lock):
    old_file = INTAKE / "frozen_receipt.json"
    parent = json.loads(old_file.read_bytes())
    frozen = runpy.run_path(str(PUBLIC / "opensar_test_frozen_spectral_readout" / "study.py"))
    body, labels_proof = source.study.COMMON["fetch"]("test_labels.tar.zst", source.study.COMMON["LABEL_BYTES"])
    if labels_proof != parent["source_labels"]:
        raise ValueError("Previously authenticated public test labels differ")
    labels = source.study.COMMON["read_labels"](body)
    join = load_join(source.study.input_csv(), test_labels=labels)
    print("Calibration lock reproduced; opening public held-out stream", flush=True)
    transport = source.RangedDownload(parent["source_url"], source.study.LIMIT)
    prefix = source.study.CheckedPrefix(transport, source.study.LIMIT)
    prefix.deadline = transport.deadline
    try:
        selected, _, decoded, count, target, stop = source.collect(frozen, prefix, labels, join)
    finally:
        transport.close()
    proof = prefix.proof()
    decoded = {scene: {str(sw): n for sw, n in g.items()} for scene, g in decoded.items()}
    intact = (count == target == parent["expected_crops"] and decoded == parent["decoded"]
              and proof["prefix_sha256"] == parent["prefix_sha256"]
              and proof["actual_compressed_bytes"] == parent["actual_compressed_bytes"])
    result = {}
    for scene, strata in selected.items():
        result[scene] = {}
        for swath, by_id in strata.items():
            members = list(by_id.values())
            y = np.array([r[1] for r in members], dtype=int)
            result[scene][swath] = {}
            for shift in (0, 1):
                values = [get_features(r[3][shift:shift+128], 0.) for r in members]
                bright = np.array([x["brightness"][0] for x in values])
                arms, decisions = {}, {}
                for name, (feature, predict) in fitted.items():
                    scores = predict(np.vstack([x[feature] for x in values])) if values else np.array([])
                    cuts = lock["fits"][name]["thresholds"]
                    arms[name] = TAIL["evaluate"](y, scores, cuts)
                    arms[name]["within_brightness_quartile"] = paired_ranking(y, scores, bright)
                    decisions[name] = scores >= cuts["fpr5"]
                old = parent["local_scores"][scene][swath][str(shift)]["zero"]["score"]
                observed = arms["baseline"]["locked"]["original_foldout_recall80"]
                if intact and any(old[k] != observed[k] for k in ("tp", "fp", "ships", "explicit_nonships")):
                    raise ValueError("Old baseline unable to reproduce")
                for name in arms.keys() - {"baseline"}:
                    arms[name]["fixed_fpr5_change_vs_baseline"] = count_changes(y, decisions[name], decisions["baseline"])
                result[scene][swath][str(shift)] = arms
    return proof | {"decoded": decoded, "decoded_crops": count, "eligible_crops": target, "stop": stop,
                    "full_original_stream_reproduced": intact, "range_requests": transport.ranges_opened,
                    "network_retries": transport.retries, "test": result, "formal_scored_water_km2": 0,
                    "test_training_updates": 0}


def save(path, payload, compact=False):
    layout = {"separators": (",", ":")} if compact else {"indent": 2}
    path.write_text(json.dumps(payload, allow_nan=False, sort_keys=True, **layout) + "\n",
                    encoding="utf-8", newline="\n")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for arg in ("project", "data", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument("--calibrate-only", action="store_true")
    p.add_argument("--lock", type=Path)
    args = p.parse_args()
    models, cal = calibrated(args.project, args.data)
    if args.calibrate_only:
        save(args.output, cal)
        print("Calibrated four predeclared arms on two author validation acquisitions", flush=True)
    else:
        if args.lock is None or json.loads(args.lock.read_bytes()) != cal:
            raise ValueError("Precompute and reproduce calibration before replay")
        report = test(models, cal)
        save(args.output, {"calibration_sha256": sha256(args.lock.read_bytes()).hexdigest()} | report, compact=True)
        print(json.dumps({k: report[k] for k in ("decoded_crops", "stop", "full_original_stream_reproduced")}),
              flush=True)
