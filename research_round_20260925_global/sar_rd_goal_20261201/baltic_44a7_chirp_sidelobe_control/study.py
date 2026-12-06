"""Read whether range sidelobes explain fixed native RD alarms."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.signal import fftconvolve

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PARENT = ROOT / "baltic_44a7_cross_group_alarm_union"
ARMS = ("physical", "phase_plus_90", "phase_minus_90")
THRESHOLDS = (3, 6)
FILES = ("lock.json", "alarms.json", "results.json")
OFFSETS = np.r_[np.arange(-16, -4), np.arange(5, 17)]


def chirp_response(tx):
    return fftconvolve(tx, tx[::-1].conj(), mode="full")


def cancellation(half, center, response):
    width = len(response) // 2
    if width < max(abs(OFFSETS)) or center < 16 or center + 16 >= half.shape[1]:
        raise ValueError("The registered side bins or LFM response is missing")
    rotations = np.array([1, 1j, -1j])
    lags = np.arange(-1, 2)
    basis = response[width + lags]
    denom = np.vdot(basis, basis).real
    if denom <= 0:
        raise ValueError("Degenerate measured chirp")
    directional = []
    for discovery, test in ((0, 1), (1, 0)):
        side = int(OFFSETS[np.abs(half[discovery, center + OFFSETS]).argmax()])
        side_source = center + side
        amplitude = np.vdot(basis, half[test, side_source + lags]) / denom
        predicted = amplitude * response[width - side]
        central = half[test, center]
        power = abs(central)**2
        if power <= 0:
            return np.zeros(3)
        residual = np.maximum(abs(central - rotations * predicted)**2, power * 1e-12)
        directional.append(10 * (np.log10(power) - np.log10(residual)))
    return np.minimum(*directional)


def new_waveforms(search, held, parent, extension, detector, group, source, plans):
    _, src, native, _, _, _, sizes = source
    original_row = search["row_values"]
    props = {}
    q = native["q"]
    t = np.arange(native["chirp"]) / native["fs"]
    tx = np.exp(2j * np.pi * (q["tx_pulse_start_freq"] * t + q["tx_ramp_rate"] * t**2 / 2))
    response = chirp_response(tx / np.sqrt(len(tx)))

    def read_row(src, native, start, x, sizes):
        power, halves, receipts, errors, _ = held["full_and_half_range"](src, native, start, x, sizes)
        # Associate each immutable array with its held measurements for the original row judge.
        return (power, halves), receipts, errors

    def row_values(nor, x, s, products, domain, native):
        power, halves = products
        a, b, detail = original_row(nor, x, s, power, domain, native)
        start_range = x * native["block_shape"][1]
        for v in b:
            key = v[1:5]
            if key not in props:
                props[key] = cancellation(halves[:, v[3]], v[4] - start_range, response)
        return a, b, detail

    with patch.dict(original_row.__globals__, {"G": group}):
        with patch.dict(search, dict(row_values=row_values, read_row=read_row)):
            raw, final, proof = parent["receive"](group, search, extension, detector, source, plans)
    return raw, final, proof, props


def branches(old, properties):
    variant = {"separate": old}
    for i, arm in enumerate(ARMS):
        for db in THRESHOLDS:
            variant[f"{arm}_{db}db"] = [v for v in old if properties[v[1:5]][i] <= db]
    return variant


def run(chart, archive, folder):
    parent = runpy.run_path(str(PARENT / "study.py"))
    read, save, sha = (parent[k] for k in ("read", "save", "sha"))
    search = runpy.run_path(str(parent["G1"] / "study.py"))
    extension = runpy.run_path(str(parent["G4"] / "study.py"))
    prior = runpy.run_path(str(search["EARLIER"] / "study.py"))
    detector = runpy.run_path(str(search["OLD"]))
    paired = runpy.run_path(str(ROOT / "baltic_44a7_group1_paired_identity" / "study.py"))
    held = runpy.run_path(str(ROOT / "baltic_44a7_held_ship_gate" / "study.py"))
    known = read(PARENT / "alarms.json")
    source, plans, geo, overlap, proof = parent["plan_sources"](search, extension, prior, detector, chart)
    lock = save("lock.json", dict(
        protocol_sha256=sha(HERE / "PROTOCOL_ZH.md"), source_sha256=sha(Path(__file__)),
        original_alarms_sha256=sha(PARENT / "alarms.json"), geometries=proof,
        conditional_water_km2=len(geo[1] | geo[4]) * .0625, threshold_db=THRESHOLDS,
        original_support_and_score_unchanged=True, before_wave_and_ais=True,
    ), folder)
    print("Locked common waveform support", flush=True)
    raw, final, waves, features = {}, {}, {}, {}
    for group in parent["G"]:
        raw[group], final[group], waves[group], observed = new_waveforms(
            search, held, parent, extension, detector, group, source[group], plans[group]
        )
        features.update(observed)
    pool, _ = parent["joint"](raw, final, overlap, search, detector, paired)
    old = pool["matched_gate"]["samepass_dedup"]
    if search["fingerprint"](old) != known["output_sha256"]["matched_gate"]["samepass_dedup"]:
        raise ValueError("The original same-pass alarms have changed")
    options = branches(old, features)
    by_group = {str(g): {k: sum(v[1] == g for v in values) for k, values in options.items()}
                for g in parent["G"]}
    measured = save("alarms.json", dict(
        lock_sha256=lock, original_exact=True, read_before_ais=True,
        counts={name: len(calls) for name, calls in options.items()}, by_group=by_group,
        removed_overlap_each_db={db: {name: len((set(old) - set(options[f"physical_{db}db"])) &
                                                 (set(old) - set(options[f"{name}_{db}db"])))
                                       for name in ARMS[1:]} for db in THRESHOLDS},
        branch_sha256={name: search["fingerprint"](calls) for name, calls in options.items()},
        channel="VV", waves=waves, formal_confirmation_scored=False,
    ), folder)
    print("Anonymous locked alarm counts", {name: len(calls) for name, calls in options.items()}, flush=True)
    result = parent["official"](source, geo, {"matched_gate": options}, prior, search, paired, archive)
    prior_score = read(PARENT / "ais.json")
    if json.loads(json.dumps(result["official_archive"])) != prior_score["official_archive"]:
        raise ValueError("Original official archive cohort changed")
    for cohort, sc in result["all_arms"]["matched_gate"].items():
        for rad, scores in sc["radii"].items():
            before = prior_score["all_arms"]["matched_gate"][cohort]["radii"][str(rad)]["samepass_dedup"]
            if any(scores["separate"][key] != before[key] for key in ("matched", "unresolved_alarms")):
                raise ValueError("The original same-pass sparse reference count changed")
    save("results.json", dict(alarm_sha256=measured, optimizer_updates=0, **result), folder)
    print("Original and new sparse matches", result["all_arms"]["matched_gate"]["all"]["radii"][240], flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("ocean", type=Path)
    parser.add_argument("official_ais_zip", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if any((HERE / name).exists() != args.verify for name in FILES):
        parser.error("Check result files for first run or independent verification")
    if args.verify:
        parent = runpy.run_path(str(PARENT / "study.py"))
        with TemporaryDirectory(prefix="baltic_chirp_verify_", dir=HERE) as folder:
            out = Path(folder)
            run(args.ocean, args.official_ais_zip, out)
            for name in FILES:
                if (out / name).read_bytes() != (HERE / name).read_bytes():
                    raise ValueError(f"Independent replay changed {name}")
        parent["save"]("verification.json", dict(
            byte_exact={name: parent["sha"](HERE / name) for name in FILES},
            formal_confirmation_scored=False,
        ), HERE)
    else:
        run(args.ocean, args.official_ais_zip, HERE)


if __name__ == "__main__":
    main()

