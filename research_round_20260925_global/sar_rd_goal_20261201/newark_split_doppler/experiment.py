"""Validate the residual Doppler selected on a disjoint part of one real aperture."""

import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HALF = 128
OFFSETS = np.arange(-8, 9)
SHIFT = 4
WINDOW = np.hanning(HALF)
WEIGHT = .25


def frequency_grid(clock):
    return OFFSETS / (HALF * np.median(np.diff(clock)))


def split_powers(traces, clock):
    samples = traces.reshape(-1, 2, HALF)
    time = clock.reshape(2, HALF)
    offset = time - time[:, :1]
    kernel = np.exp(-2j*np.pi*offset[:, :, None]*frequency_grid(clock))
    weighted = samples * WINDOW
    numerator = np.abs(np.einsum("nht,htf->nhf", weighted, kernel))**2
    denominator = np.square(WINDOW).sum() * np.square(np.abs(samples)).sum(axis=2)
    assert np.all(denominator > 0.)
    return numerator / denominator[:, :, None]


def split_scores(traces, clock):
    spectra = split_powers(traces, clock)
    assert np.all((spectra >= 0.) & (spectra <= 1. + 1e-13))
    pilot = spectra.argmax(axis=2)
    hold = spectra[:, ::-1]
    def read(index):
        return np.take_along_axis(hold, index[:, :, None], axis=-1)[:, :, 0]
    count = len(OFFSETS)
    left, right = pilot-SHIFT, pilot+SHIFT
    left_valid, right_valid = left >= 0, right < count
    displaced = (np.where(left_valid, read(left.clip(0, count-1)), 0.)
                 + np.where(right_valid, read(right.clip(0, count-1)), 0.))
    displaced /= left_valid.astype(int) + right_valid.astype(int)
    score = dict(same_frequency=read(pilot).min(axis=1),
        mirror_frequency=read(count-1-pilot).min(axis=1),
        displaced_frequency=displaced.min(axis=1),
        zero_frequency=hold[:, :, count//2].min(axis=1))
    return score, pilot


def independent_checks(traces, clock):
    time = clock.reshape(2, HALF)
    freq = frequency_grid(clock)
    expected = split_powers(traces[:8], clock)
    reference = np.empty_like(expected)
    for i in range(len(reference)):
        for h in range(2):
            signal = traces[i, h*HALF:(h+1)*HALF]
            for j, f in enumerate(freq):
                value = sum(z * w * np.exp(-2j*np.pi*f*(t-time[h, 0]))
                            for z, w, t in zip(signal, WINDOW, time[h], strict=True))
                norm = np.dot(WINDOW, WINDOW) * np.vdot(signal, signal).real
                reference[i, h, j] = abs(value)**2 / norm
    np.testing.assert_allclose(reference, expected, rtol=0., atol=8e-15)
    return reference.size, float(np.max(abs(reference-expected)))


def prepare(base, phase, day):
    ctx, xy, score, xyz, original = base.fixed_candidates(phase, day)
    pvp, source, sign = phase.read_source(day)
    traces, valid, geo_checked, geo_error = phase.slow_traces(xyz, pvp, source, sign)
    assert len(traces) == len(xy) and valid.all()
    time = pvp["TxTime"]
    values, pilot = split_scores(traces, time)
    energy = phase.measures(traces, time)["window_energy"]
    expected, max_error = independent_checks(traces, time)
    raw = dict(window_energy=energy, **values)
    prior = phase.prior
    p0 = prior.ranks(score)
    percentile = {k: prior.ranks(v) for k, v in raw.items()}
    mixed = {"original": p0}
    mixed.update({k:(1.-WEIGHT)*p0+WEIGHT*v for k,v in percentile.items()})
    for k in ("same_frequency", "displaced_frequency"):
        mixed["energy_plus_"+k] = (1.-WEIGHT)*p0+WEIGHT*.5*(percentile[k]+percentile["window_energy"])
    choices = {}
    for k, v in mixed.items():
        ix = np.lexsort((np.arange(len(v)), -v))
        assert len(np.unique(ix)) == len(score)
        choices[k] = dict(cap5=ix[:5], cap20=ix[:20], z4=ix[score[ix]>=4.])
    assert np.array_equal(np.argsort(-p0, kind="stable"), np.arange(len(score)))
    assert all(len(choices["original"][k]) == original[k] for k in choices["original"])
    assert all(set(v["z4"]) == set(choices["original"]["z4"]) for v in choices.values())
    center = len(OFFSETS)//2
    summary = dict(fixed_candidates=len(score), complete_real256=int(valid.sum()),
        agreement_pilots_exact=int(np.sum(pilot[:,0]==pilot[:,1])),
        agreement_pilots_within_one_bin=int(np.sum(abs(pilot[:,0]-pilot[:,1])<=1)),
        both_pilots_zero=int(np.all(pilot==center, axis=1).sum()),
        first_pilots_zero=int((pilot[:,0]==center).sum()),
        second_pilots_zero=int((pilot[:,1]==center).sum()),
        either_pilot_edge=int(np.any((pilot==0)|(pilot==len(OFFSETS)-1),axis=1).sum()),
        true_highest_frequency_bin_hz=float(frequency_grid(time)[-1]),
        score_quantiles={k:np.quantile(v,[.05,.5,.95]).tolist() for k,v in raw.items()},
        directly_recomputed_half_frequency_powers=expected,
        power_scalar_relative_to_normalized_max_absolute_difference=max_error,
        native_geometric_power_checks=geo_checked, native_maximum_relative_power_error=geo_error)
    return ctx, xy, score, raw, choices, summary


def evaluate(base, phase, day, prepared):
    ctx, xy, score, raw, choices, result = prepared
    ctx, area = phase.prior.attach_reference_geometry(ctx)
    refs = phase.prior.source_refs(ctx)
    table = {rule:{name:{k:phase.cross_check_association(xy[ix], rows)
                           for k,ix in chosen.items()} for name,chosen in choices.items()}
             for rule,rows in refs.items()}
    older = phase.prior.READ(HERE.parent/"newark_pulse_phase_link"/"results.json")["days"][day]
    assert np.isclose(area, older["exact_common_chart_clipped_geodesic_km2"], rtol=0., atol=1e-10)
    for rule in refs:
        for name in ("original","window_energy"):
            assert table[rule][name] == older["matched_one_to_one"][rule][name]
    base.matched_controls(phase, xy, score, refs, result, raw)
    result.update(exact_exposure_km2=area, reference={k:len(v) for k,v in refs.items()},
        all_fixed_candidate_ceiling=older["all_fixed_candidate_match_ceiling"],
        matches=table, cross_checked_match_cells=len(refs)*len(choices)*3*len(phase.prior.GATES),
        reproduced_prior_match_cells=len(refs)*2*3*len(phase.prior.GATES))
    return result


def run():
    file = HERE.parent/"newark_phase_curvature"/"experiment.py"
    spec = importlib.util.spec_from_file_location("newark_fixed_phase_probe", file)
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    file = HERE.parent/"newark_pulse_phase_link"/"experiment.py"
    spec = importlib.util.spec_from_file_location("newark_prior_native_phase", file)
    phase = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(phase)
    chosen = {day:prepare(base, phase, day) for day in phase.prior.DAYS}
    print("Fixed candidate scores prepared before opening reference lists.", flush=True)
    by_day = {day:evaluate(base, phase, day, work) for day,work in chosen.items()}
    for day,v in by_day.items():
        print(day, {k:r["cap20"]["120"] for k,r in v["matches"]["bracket60"].items()},
              v["agreement_pilots_exact"],v["both_pilots_zero"],v["either_pilot_edge"],
              v["compared_features"], flush=True)
    report = dict(days=by_day, samples_per_half=HALF, frequency_offsets=OFFSETS.tolist(),
        displaced_bins=SHIFT, total_new_readout_weight=WEIGHT,
        fixed_candidate_positions=True, matched_to_qualified_broadcast_reference_only=True,
        true_false_alarm_density=None, downloaded_new_bytes=0, formal_confirmation="unscored")
    (HERE/"results.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    run()

