"""Reproduce all score changes and use the sealed geometry to verify every fallback."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from features import HERE, WIDTH_ARMS, model


def estimate(x, weights, name, seed):
    x = np.clip((x - weights[name+"_mean"]) / weights[name+"_scale"], -5, 5)
    key = f"{name}_{seed}_layer"
    a = (x[:, None] * weights[key+"0_weight"]).sum(axis=-1) + weights[key+"0_bias"]
    b = (np.tanh(a) * weights[key+"1_weight"]).sum(axis=1) + float(weights[key+"1_bias"][0])
    return 2.5 / (1 + np.exp(-b))


def check(data, folder=HERE, widths=WIDTH_ARMS, nominal_arm="real256"):
    cache = data / folder.name
    sensitivity = nominal_arm + "_nominal"
    files = ("20200719", "20200724", "20200824", "20200910")
    lock = hashlib.sha256((folder / "thresholds.json").read_bytes()).hexdigest()
    geometric = model.prior.get(HERE.parent / "west_nested_rd_observability" / "results.json")
    error = 0.
    matched = fallback = 0
    same_pixels = {}
    with np.load(cache / "weights.npz", allow_pickle=False) as weights:
        for day in files:
            known = day != "20200719"
            late = day in model.prior.LATER
            if late:
                geometry = model.prior.get(folder / f"geometry_{day}.json")["fixed_scopes"]["full"]
                independent = geometric["dates"][day]["geometry"]["ordinary_candidates"]
                assert geometry["measured"] == independent["complete_measured_windows"]["256"]
                assert geometry["chosen_crop_also_nominal"] == independent["also_within_nominal_aperture"]["256"]
                assert model.prior.get(folder / f"scores_{day}.json")["july_locks_sha256"] == lock
                same_pixels[day] = geometry
            for scope in (("full", "sub") if late else ("full",)):
                base = model.original(day, data, scope)
                baseline_order = np.lexsort((base[:, 2], base[:, 1]))
                tail = "_sub" if scope == "sub" else ""
                if known:
                    with np.load(cache / f"{day}_features.npz", allow_pickle=False) as f:
                        spectra = f[scope+"_features"]
                        full_windows = f[scope+"_measured"]
                        within = f[scope+"_nominal"]
                with np.load(cache / f"{day}{tail}_calls.npz", allow_pickle=False) as rows:
                    np.testing.assert_array_equal(rows["ordinary"], base)
                    for name in rows.files:
                        if name == "ordinary":
                            continue
                        if not known:
                            np.testing.assert_array_equal(rows[name], base)
                            fallback += len(base)
                            continue
                        current = rows[name]
                        ix = np.lexsort((current[:, 2], current[:, 1]))
                        np.testing.assert_array_equal(current[ix, 1:], base[baseline_order, 1:])
                        corrected = (base[baseline_order, 0]-current[ix, 0])[np.argsort(baseline_order)]
                        actual_name = nominal_arm if name == sensitivity else name
                        chosen = within if name == sensitivity else full_windows
                        a = (np.zeros((int(chosen.sum()), 4)) if name == "scalar"
                             else spectra[chosen, widths.index(actual_name)])
                        x = np.column_stack((base[chosen, 0], a)).astype(np.float64)
                        expected = np.mean([estimate(x, weights, actual_name, seed)
                                            for seed in model.SEEDS], axis=0)
                        if len(expected):
                            error = max(error, float(abs(corrected[chosen]-expected).max()))
                        assert (corrected >= 0).all() and not np.any(corrected[~chosen])
                        matched += len(expected)
                        fallback += int((~chosen).sum())
    assert error < 1e-5
    model.prior.HERE = folder
    model.prior.put("verification.json", dict(score_rows_computed=matched,
        unchanged_fallback_rows=fallback, largest_difference=error,
        independently_recounted_geometry=same_pixels, july_thresholds_sha256=lock))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    args = cli.parse_args()
    check(args.data)
