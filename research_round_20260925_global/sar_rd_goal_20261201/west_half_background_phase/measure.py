"""Measure disjoint half-aperture phase agreement with matched water controls."""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_background_ranking"))
import context_bank as prior
import rank_study as stage

PHASE = prior.PHASE
INCOHERENT = prior.INCOHERENT
ARMS = ("rd_trim", "full_power", "half_power", "center_phase", "local_phase",
        "swapped_ring", "quadrature")
TAPER = np.hanning(128)
TAPER /= np.linalg.norm(TAPER)
N_ORIGINAL = len(prior.native.phase.ARMS)


def trace_strength(raw, coordinates, params, radar, kernel):
    def observe(samples, cycles):
        assert samples.shape[1] == 256
        corrected = samples * np.exp(-2j * np.pi * cycles)
        halves = corrected.reshape(-1, 2, 128) @ TAPER
        scalar = np.asarray([sum(sample * weight * np.exp(-2j * np.pi * phase)
                                 for sample, weight, phase in zip(raw_half, TAPER, phase_half, strict=True))
                             for raw_half, phase_half in zip(samples[0].reshape(2, 128),
                                                             cycles[0].reshape(2, 128), strict=True)])
        np.testing.assert_allclose(halves[0], scalar, rtol=1e-8, atol=1e-10)
        amplitude = np.abs(halves)
        denominator = amplitude.prod(axis=1)
        relative = np.full(len(halves), complex(np.nan, np.nan), dtype=complex)
        np.divide(halves[:, 1] * halves[:, 0].conj(), denominator,
                  out=relative, where=denominator > 0)
        columns.append(np.column_stack((amplitude ** 2, relative.real, relative.imag)))

    columns = []
    legacy, error = prior.native.phase.strength(raw, coordinates, params, radar, kernel, observe)
    return np.column_stack((legacy, columns[0])), error


def pack(entry, day, scope, data, route, phase_cut):
    calls, _, _, _, _, old, support, _, _, _ = entry
    accept = (~support) | (old[:, PHASE] >= phase_cut)
    calls, old, support = calls[accept], old[accept], support[accept]
    count = len(calls)
    features = np.zeros((count, 9))
    beams = np.full(count, -1, dtype=int)
    available = np.zeros(count, dtype=bool)
    nominal_ok = available.copy()
    if day != "20200719":
        values, nominal, beams = prior.chamber(
            day, calls, support, read_strength=trace_strength, output_count=N_ORIGINAL + 4)
        for item, origin in zip(values[support, :, :prior.NEAR_N, :N_ORIGINAL],
                                old[support], strict=True):
            original = prior.native.phase.numerical_contrasts(item).mean(axis=0)
            np.testing.assert_allclose(original, origin, atol=1e-10, rtol=0)
        power = values[:, :, :, [PHASE, INCOHERENT, N_ORIGINAL, N_ORIGINAL + 1]]
        phases = values[:, :, :, N_ORIGINAL + 2:]
        good = (np.isfinite(power) & (power > 0)).all((1, 3)) & np.isfinite(phases).all((1, 3))
        ring_sizes = np.stack([good[:, ring].sum(1) for ring in prior.GROUPS], axis=1)
        available = support & good[:, :prior.CORE_N].all(1) & (ring_sizes >= prior.MIN_RING).all(1)
        nominal_counts = np.stack([(good[:, ring] & nominal[:, ring]).sum(1)
                                   for ring in prior.GROUPS], axis=1)
        nominal_ok = available & (nominal_counts >= prior.MIN_RING).all(1)
        for i in np.flatnonzero(available):
            local = 10 * np.log10(np.where(good[i][None, :, None], power[i], np.nan))
            phase = np.where(good[i][None, :, None], phases[i], np.nan)
            center_power = local[:, :prior.CORE_N].max(axis=1)
            ring_power = np.mean([np.nanquantile(local[:, ring], .9, axis=1)
                                  for ring in prior.GROUPS], axis=0)
            center_phase = phase[:, :prior.CORE_N].mean((0, 1))
            ring_phase = np.mean([np.nanquantile(phase[:, ring], .9, axis=1)
                                  for ring in prior.GROUPS], axis=(0, 1))
            features[i] = (*(center_power - ring_power).mean(0),
                           ring_sizes[i].mean() / prior.POINTS_PER_RING, *center_phase, *ring_phase)
    assert np.isfinite(features).all()
    return dict(calls=calls, x=old, features=features, fit_avail=available, beams=beams,
                nominal_ok=nominal_ok, support=support, tight=calls[:, 0] >= route["compact"])


def measure(data, project):
    scorer, old, route, _ = prior.native.prepare(data, project)
    calibration = prior.native.get(PUBLIC / "echo_native_confirmation" / "calibration.json")
    phase_cut = prior.gate_source()(data, project, scorer, old, route, calibration)
    cache = data / HERE.name
    cache.mkdir(exist_ok=True)
    days = {}
    for day in prior.native.DAYS:
        _, values = next(prior.native.mask_banks(day, data))
        entry = prior.native.raw_entry(day, values, route, True)
        rec = pack(entry, day, "full", data, route, phase_cut)
        np.savez_compressed(cache / f"{day}_rows.npz", **rec)
        days[day] = receipt(rec)
        print(day, days[day], flush=True)
    prior.dump(HERE / "measurement.json", dict(days=days, formal_confirmation_scored=False))


def swapped(rec):
    use = rec["fit_avail"]
    rank = rec["calls"][use, 0]
    beam = rec["beams"][use]
    nominal = rec["nominal_ok"][use]
    donor = np.arange(len(beam))
    for b in np.unique(beam):
        for mode in (False, True):
            group = np.flatnonzero((beam == b) & (nominal == mode))
            group = group[np.argsort(-rank[group], kind="stable")]
            pairs = group[:len(group) - len(group) % 2].reshape(-1, 2)
            donor[pairs] = pairs[:, ::-1]
            if len(group) >= 3 and len(group) % 2:
                donor[group[-3:]] = np.roll(group[-3:], 1)
    np.testing.assert_array_equal(np.sort(donor), np.arange(len(donor)))
    return donor


def receipt(rec):
    valid, tight = rec["fit_avail"], rec["tight"]
    donor = swapped(rec)
    shifted = donor != np.arange(len(donor))
    rank = rec["calls"][valid, 0]
    return dict(candidates=len(valid), compact_candidates=int(tight.sum()),
                full_windows=int(rec["support"].sum()), ring_support=int(valid.sum()),
                compact_ring_support=int((tight & valid).sum()),
                nominal_ring_support=int(rec["nominal_ok"].sum()), changed_ring_donors=int(shifted.sum()),
                donor_rd_delta_median=float(np.median(np.abs(rank[shifted] - rank[donor[shifted]])))
                if shifted.any() else None)


def design(rec, arm, day):
    good = rec["fit_avail"]
    x = rec["features"][good]
    out = np.column_stack((rec["x"][good][:, [PHASE, INCOHERENT]], x[:, [0, 1, 4]],
                           np.zeros((len(x), 3))))
    if arm == "full_power":
        return out
    out[:, 5:7] = x[:, 2:4]
    if arm == "center_phase":
        out[:, 7] = x[:, 5]
    elif arm == "local_phase":
        out[:, 7] = x[:, 5] - x[:, 7]
    elif arm == "swapped_ring":
        out[:, 7] = x[:, 5] - x[swapped(rec), 7]
    elif arm == "quadrature":
        out[:, 7] = x[:, 6] - x[:, 8]
    return out


def score(rec, arm, day, model, gain):
    value = rec["calls"][:, 0].copy()
    good = rec["fit_avail"]
    if model is not None and good.any():
        value[good] += gain * np.clip(stage.predict(design(rec, arm, day), model), -1., 1.)
    np.testing.assert_array_equal(value[~good], rec["calls"][~good, 0])
    return value


def pairs(data, project):
    scorer, _, _, _ = prior.native.prepare(data, project)
    reports = {}
    locks = prior.native.get(HERE / "calibration.json")["locks"]["compact"]
    private = prior.native.get(data / HERE.name / "private_calibration.json")
    for day in prior.native.DAYS:
        _, (_, refs, _, aff, inv) = next(prior.native.mask_banks(day, data))
        with np.load(data / HERE.name / f"{day}_rows.npz", allow_pickle=False) as values:
            keep = values["tight"]
            full = {name: values[name] for name in values.files}
        rec = {name: value[keep] for name, value in full.items()}
        calls = rec["calls"]
        roles = np.asarray([label for _, label in scorer.mark(calls, refs, aff, inv)])
        flags = rec["fit_avail"] & np.isin(roles, prior.native.phase.KNOWN)
        matching = prior.native.phase.pairs(roles, flags, rec["beams"], calls[:, 0])
        original = rec["calls"][:, 0]
        vectors = {"original": original}
        for arm in ARMS:
            if arm == "rd_trim" or not locks[arm]["feasible"]:
                continue
            vectors[arm] = score(full, arm, day, private["models"][arm], locks[arm]["gain"])[keep]
            if arm in ARMS[3:]:
                features = np.zeros(len(full['calls']))
                features[full["fit_avail"]] = design(full, arm, day)[:, 7]
                vectors[f"{arm}_term"] = features[keep]
        results = {}
        for name, vector in vectors.items():
            diff = vector[matching[:, 0]] - vector[matching[:, 1]]
            results[name] = dict(ship_higher=int((diff > 0).sum()), ties=int((diff == 0).sum()),
                                 median_ship_minus_nonship=float(np.median(diff)) if len(diff) else None)
        reports[day] = dict(pairs=len(matching), scores=results, full_receipt=receipt(full))
    prior.dump(HERE / "pairs.json", dict(dates=reports, original_score_delta_max=.15, same_beam=True,
                                        formal_confirmation_scored=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("measure", "calibrate", "evaluate", "pairs"))
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    if args.stage == "measure":
        measure(args.data, args.project)
    elif args.stage == "calibrate":
        stage.calibrate(args.data, args.project, directory=HERE, build=pack, arms=ARMS,
                        design_builder=design, score_builder=score,
                        extra_receipt=lambda rows: {"ring_receipts": {date: receipt(rec)
                                                                    for date, (rec, _, _) in rows.items()}})
    elif args.stage == "evaluate":
        stage.evaluate(args.data, args.project, directory=HERE, score_builder=score)
    else:
        pairs(args.data, args.project)
