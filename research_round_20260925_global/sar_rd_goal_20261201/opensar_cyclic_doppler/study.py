"""Run the pre-registered native RD Doppler-boundary and training-set factorial."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from model import SpectrumHead, encode, shift_waveform

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
INTAKE = PUBLIC / "opensar_2228_targeted_intake"
sys.path.insert(0, str(INTAKE))
import frozen_study as source
from geojoin import load_join

REFERENCE = runpy.run_path(str(PUBLIC / "rd_disjoint_spectral_rank/study.py"))
TAIL = runpy.run_path(str(PUBLIC / "opensar_spectral_tail_holdout/study.py"))
BUDGET = runpy.run_path(str(PUBLIC / "opensar_swath_false_budget/study.py"))
PROTOCOL = "7f9e5d4c3ec050d2dc47a3265d445bae3010e4589a58b7a4d026bf4ff285322b"
SEEDS = (271, 619, 907)
STEPS = 1130
CLASSIC = ("brightness", "zero", "average")
ARMS = ("standard_original", "cyclic_original", "standard_iw3", "cyclic_iw3")
SHIFTS = (8, 16, 24, 32)
TRANSPORT_SECONDS = 840


def callback(waveform, rate):
    maps, hand = encode(waveform, rate)
    return {**hand, "map": maps}


def tensors(rows, mean, std):
    maps = torch.from_numpy(np.stack([r[3]["map"] for r in rows]))
    manual = np.vstack([r[3]["zero"] for r in rows])
    hand = torch.from_numpy(((manual - mean) / std).astype(np.float32))
    return maps, hand


def sample(groups, rng, number):
    selected = rng.integers(len(groups), size=number)
    return [groups[g][rng.integers(len(groups[g]))] for g in selected]


def by_mother(rows, label):
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        if row[2] == label:
            groups[row[0]].append(index)
    return [np.asarray(indices) for _, indices in sorted(groups.items())]


def slots(old, additions, seed):
    shared = np.random.default_rng(seed)
    expanded = np.random.default_rng(seed + 7301)
    positive = by_mother(old, 1)
    negative = by_mother(old, 0)
    new_negative = by_mother(additions, 0)
    original, iw3 = [], []
    for _ in range(STEPS):
        pos = sample(positive, shared, 16)
        neg = sample(negative, shared, 16)
        extra = [len(old) + i for i in sample(new_negative, expanded, 8)]
        original.append(pos + neg)
        iw3.append(pos + neg[:8] + extra)
    return np.asarray(original), np.asarray(iw3)


def state_digest(model):
    return sha256(b"".join(t.detach().numpy().astype("<f4").tobytes()
                           for t in model.parameters())).hexdigest()


def train_models(old, added, means, deviations, on_arm=None):
    maps, hand = tensors(old + added, means, deviations)
    labels = torch.tensor([1.] * 16 + [0.] * 16)
    audit, families = {}, {}
    for name in ARMS:
        fits = []
        traces = []
        periodic = name.startswith("cyclic_")
        replace = name.endswith("_iw3")
        for seed in SEEDS:
            torch.manual_seed(seed)
            model = SpectrumHead(periodic)
            before = state_digest(model)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS - 1,
                                                                 eta_min=.0001)
            ids = slots(old, added, seed)[int(replace)]
            for step, batch in enumerate(ids):
                optimizer.zero_grad(set_to_none=True)
                logits = model(maps[batch], hand[batch])
                loss = F.binary_cross_entropy_with_logits(logits, labels)
                loss.backward()
                optimizer.step()
                if step + 1 < STEPS:
                    schedule.step()
            traces.append({"seed": seed, "start_sha256": before, "fit_sha256": state_digest(model),
                           "updates": STEPS, "positive_slots": STEPS * 16,
                           "negative_slots": STEPS * 16,
                           "new_iw3_negative_slots": STEPS * 8 if replace else 0,
                           "batch_index_sha256": sha256(ids.astype("<i4").tobytes()).hexdigest(),
                           "last_balanced_batch_loss": float(loss.detach())})
            fits.append(model.eval())
        audit[name] = {"parameters": sum(p.numel() for p in fits[0].parameters()), "seeds": traces}
        families[name] = fits
        if on_arm:
            on_arm(name)
    if any(len({audit[k]["seeds"][j]["start_sha256"] for k in ARMS}) != 1
           for j in range(len(SEEDS))):
        raise ValueError("Initialization mismatch")
    return families, audit


def score(rows, classical, families, mean, std):
    maps, hand = tensors(rows, mean, std)
    result = {mode: REFERENCE["score"](rows, mode, predict)
              for mode, (predict, _) in classical.items()}
    with torch.inference_mode():
        for name, models in families.items():
            result[name] = np.mean([np.concatenate([model(a, b).numpy().astype(np.float64)
                                                     for a, b in zip(maps.split(128), hand.split(128))])
                                    for model in models], axis=0)
    return result


def calibration(project, data):
    REFERENCE["training"].__globals__["feature_sets"] = callback
    old, _ = REFERENCE["training"](project, data)
    val, _ = REFERENCE["validation"](project)
    additional = runpy.run_path(str(PUBLIC / "opensar_train_iw3_nonship_intake/intake.py"))
    if "additional_rows" in additional:
        extra = additional["additional_rows"](project, data, callback)
    else:
        expanded = additional["rows"](project, data, callback)
        if [r[:3] for r in expanded[:len(old)]] != [r[:3] for r in old]:
            raise ValueError("Expected exact original training order before new rows")
        extra = expanded[len(old):]
    initial = {r[0] for r in old}
    validation = {r[0] for r in val}
    if (len(initial) != 10 or len(validation) != 2 or initial & validation
            or {r[-4:] for r in initial | validation} & set(source.study.SCENES)
            or Counter(r[2] for r in old) != {0: 86, 1: 265}
            or Counter(r[2] for r in val) != {0: 111, 1: 87}
            or not extra or any(m not in initial or s != "3" or label != 0 for m,s,label,_ in extra)):
        raise ValueError("Unexpected study split or new IW3 population")
    # The same aggregation parameters and legacy references are fitted on old rows only.
    manual = np.stack([r[3]["zero"] for r in old])
    mean, std = manual.mean(axis=0), manual.std(axis=0)
    std[std < 1e-8] = 1
    original = json.loads((PUBLIC / "rd_disjoint_spectral_rank/lock.json").read_bytes())
    classical = {}
    for mode in CLASSIC:
        weights, predict = REFERENCE["fit"](old, mode)
        digest = sha256(weights.astype("<f8").tobytes()).hexdigest()
        prior = original["model"][mode]
        if digest != prior["model_parameters_sha256"]:
            raise ValueError("Legacy classical score parameter digest changed")
        classical[mode] = predict, prior["threshold"]
    families, audit = train_models(old, extra, mean, std,
                                   on_arm=lambda name: print("Trained", name, flush=True))
    model_state = classical, families, mean, std
    values = score(val, *model_state)
    y = np.array([r[2] for r in val])
    scene = np.array([r[0][-4:] for r in val])
    record = {}
    for name, s in values.items():
        cuts = BUDGET["lock"](y, s, scene)
        record[name] = {"thresholds": cuts, "validation": {
            g: TAIL["evaluate"](yg, sg, cuts)
            for g,(yg,sg) in TAIL["group_values"](y, s, scene).items()}}
    counts = Counter(m[-4:] for m, *_ in extra)
    return model_state, {"protocol_sha256": PROTOCOL, "old_train": {"ships": 265, "explicit_nonships": 86},
                         "added_iw3_nonships": dict(counts),
                         "validation": {"ships": 87, "explicit_nonships": 111},
                         "training": audit, "evaluation": record}


def replay(model_state, lock):
    prior = json.loads((INTAKE / "frozen_receipt.json").read_bytes())
    common = source.study.COMMON
    body, proof = common["fetch"]("test_labels.tar.zst", common["LABEL_BYTES"])
    if proof != prior["source_labels"]:
        raise ValueError("Previously validated public label package changed")
    labels = common["read_labels"](body)
    join = load_join(source.study.input_csv(), test_labels=labels)
    incoming = runpy.run_path(str(PUBLIC / "opensar_test_frozen_spectral_readout/study.py"))
    transport = source.RangedDownload(prior["source_url"], source.study.LIMIT)
    transport.deadline = time.monotonic() + TRANSPORT_SECONDS
    prefix = source.study.CheckedPrefix(transport, source.study.LIMIT)
    prefix.deadline = transport.deadline
    try:
        selected, _, decoded, count, total, stop = source.collect(incoming, prefix, labels, join)
    finally:
        transport.close()
    stream = prefix.proof()
    decoded = {scene: {str(k): v for k, v in group.items()} for scene, group in decoded.items()}
    if not (count == total == 220 and decoded == prior["decoded"]
            and stream["prefix_sha256"] == prior["prefix_sha256"]
            and stream["actual_compressed_bytes"] == prior["actual_compressed_bytes"]):
        raise ValueError(f"Held-out archive {stop}: {count}/{total} crop members, "
                         f"{stream['actual_compressed_bytes']} compressed bytes, "
                         f"{transport.retries} retries; matches old fingerprint: "
                         f"{stream['prefix_sha256'] == prior['prefix_sha256']}")
    report = {}
    for scene, groups in selected.items():
        unique = list(groups["all"].values())
        y = np.array([r[1] for r in unique])
        swath = np.array([r[2].split("/")[0] for r in unique])
        report[scene] = {}
        for center in (0, 1):
            waves = [r[3][center:center + 128] for r in unique]
            rows = [(scene, s, label, callback(wave, 0.0))
                    for s, label, wave in zip(swath, y, waves)]
            initial = score(rows, *model_state)
            shifts = {}
            for offset in SHIFTS:
                shifted_rows = [(m, s, label, callback(shift_waveform(wave, offset), 0.0))
                                for (m, s, label, _), wave in zip(rows, waves)]
                for name, value in score(shifted_rows, *model_state).items():
                    error = np.abs(value - initial[name])
                    shifts.setdefault(name, {})[str(offset)] = [float(np.max(error)),
                                                                float(np.median(error))]
            arms = {}
            for name, value in initial.items():
                thresholds = dict(lock["evaluation"][name]["thresholds"])
                if name in CLASSIC:
                    old = prior["local_scores"][scene]["all"][str(center)][name]["score"]
                    threshold = model_state[0][name][1]
                    legacy = TAIL["counts"](y, value, threshold)
                    if any(legacy[k] != old[k] for k in ("tp", "fp", "ships", "explicit_nonships")):
                        raise ValueError("Historical baseline counts changed")
                arms[name] = {"all": TAIL["evaluate"](y, value, thresholds),
                              "subswaths": {k: TAIL["evaluate"](y[swath==k], value[swath==k], thresholds)
                                            for k in ("1","2","3")},
                              "common_frequency_shift_max_median": shifts[name]}
            report[scene][str(center)] = arms
    return stream | {"historical_acquisitions": report, "decoded": decoded, "stop": stop,
                     "range_requests": transport.ranges_opened, "network_retries": transport.retries,
                     "transport_deadline_s": TRANSPORT_SECONDS,
                     "test_training_updates": 0, "formal_scored_water_km2": 0}


def write(path, value, compact=False):
    style = {"separators": (",", ":")} if compact else {"indent": 2}
    path.write_text(json.dumps(value, allow_nan=False, sort_keys=True, **style) + "\n",
                    encoding="utf8", newline="\n")


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("project", "data", "lock"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    if sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest() != PROTOCOL:
        raise ValueError("Registered feature and analysis scope changed")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    model_state, lock = calibration(args.project, args.data)
    if args.lock.is_file():
        if lock != json.loads(args.lock.read_bytes()):
            raise ValueError("Existing threshold lock did not reproduce")
    else:
        write(args.lock, lock)
    print("Frozen scores and thresholds on two author validation acquisitions", flush=True)
    if args.receipt is not None:
        observed = replay(model_state, lock)
        observed["lock_sha256"] = sha256(args.lock.read_bytes()).hexdigest()
        write(args.receipt, observed, compact=True)
        print("All historical windows and 12 old working points reproduced", flush=True)


if __name__ == "__main__":
    main()
