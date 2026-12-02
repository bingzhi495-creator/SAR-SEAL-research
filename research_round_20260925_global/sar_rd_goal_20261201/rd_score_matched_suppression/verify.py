"""Independently check training pairs, learned scores and the non-promotion rule."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from model import HERE, K, MAX_PENALTY, METHODS, SEEDS, original, prior, training_set


def check_training(data):
    features, labels, counts = training_set(data)
    stored = prior.get(HERE / "training.json")
    offset = 0
    checked = 0
    for date in prior.EARLY:
        n = sum(counts[date].values())
        score, role = features[offset:offset + n, 0], labels[offset:offset + n]
        ship = [i for i, v in enumerate(role) if v == 1]
        expected = [abs(float(score[i]) - float(score[j])) for i, v in enumerate(role) if v == 0
                    for j in sorted(ship, key=lambda x: (abs(float(score[x]) - float(score[i])), x))[:K]]
        old = stored["known_object_pairing"][date]
        assert len(expected) == old["pair_count"]
        assert sum(x <= .25 for x in expected) == old["matched"]["within_quarter_logit"]
        np.testing.assert_allclose(np.quantile(expected, [.5, .90, 1.]),
            old["matched"]["median_p90_max"], rtol=0., atol=2e-7)
        checked += len(expected)
        offset += n
    assert offset == len(labels)
    return checked


def apply(x, store, method, seed):
    prefix = f"{method}_{seed}_layer"
    first = np.einsum("nf,hf->nh", x, store[prefix + "0_weight"])
    hidden = np.tanh(first + store[prefix + "0_bias"])
    value = hidden @ store[prefix + "1_weight"].T + store[prefix + "1_bias"]
    return (MAX_PENALTY / (1. + np.exp(-value)))[:, 0]


def check_scores(data, folder, methods):
    digest = hashlib.sha256((folder / "thresholds.json").read_bytes()).hexdigest()
    count = 0
    error = 0.
    preserved = {}
    with np.load(data / folder.name / "weights.npz", allow_pickle=False) as w:
        for day in (*prior.EARLY, *prior.LATER):
            late = day in prior.LATER
            if late:
                evidence = prior.get(folder / f"scores_{day}.json")
                assert evidence["july_locks_sha256"] == digest
            path = data / prior.prior.HERE.name / f"{day}_features.npz"
            for scope in (("full", "sub") if late else ("full",)):
                source = original(day, data, scope)
                order = np.lexsort((source[:, 2], source[:, 1]))
                with np.load(path, allow_pickle=False) as f:
                    x = np.column_stack((source[:, 0], f[scope + "_features"][:, :24])).astype("f8")
                x = np.clip((x - w["mean"]) / w["scale"], -5, 5)
                tail = "_sub" if scope == "sub" else ""
                with np.load(data / folder.name / f"{day}{tail}_calls.npz", allow_pickle=False) as z:
                    np.testing.assert_array_equal(z["ordinary"], source)
                    preserved[f"{day}_{scope}"] = {}
                    for name in methods:
                        expected = np.mean([apply(x, w, name, s) for s in SEEDS], axis=0)
                        result = z[name]
                        ix = np.lexsort((result[:, 2], result[:, 1]))
                        np.testing.assert_array_equal(result[ix, 1:], source[order, 1:])
                        got = source[order, 0] - result[ix, 0]
                        assert np.all((got >= 0) & (got <= MAX_PENALTY + 1e-6))
                        error = max(error, float(np.max(np.abs(got - expected[order]))))
                        count += len(got)
                        preserved[f"{day}_{scope}"][name] = len(got)
    assert error < 1e-5
    return dict(checkpoint_input_score_rows=count, max_absolute_score_error=error,
                score_rows_with_no_promotion=preserved, july_thresholds_sha256=digest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("--folder", type=Path, default=HERE)
    args = cli.parse_args()
    folder = args.folder.resolve()
    prior.HERE = folder
    methods = tuple(name for name in prior.get(folder / "thresholds.json")["locks"]
                    if name != "ordinary")
    report = check_scores(args.data, folder, methods)
    if folder == HERE:
        assert methods == METHODS
        report["same_day_training_pairs_recomputed"] = check_training(args.data)
    prior.put("verification.json", report)
