"""Test whether power-exponent agreement improves complete-pool West RD decisions."""
from functools import cache
from importlib.util import module_from_spec, spec_from_file_location
from math import ceil
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
spec = spec_from_file_location("west_waveform_fit", PUBLIC / "west_rd_lag_phase_closure/study.py")
shared = module_from_spec(spec)
spec.loader.exec_module(shared)
base = shared.base
ARMS = ("mean_and_guard", "changed_neighborhood", "same_neighborhood")
FEATURES = 7
HANN = np.hanning(64)[None, :, None]
CORE = np.r_[7:10]
GUARD = np.r_[0:5, 12:17]
BIN_WIDTH = .25
SEED = 10321
EXPECTED_LATE = {"20200824": 7591, "20200910": 23015}


def moment_logs(power):
    qhalf = 2 * np.log(np.maximum(np.sqrt(power).mean(axis=(1, 2)), 1e-30))
    q1 = np.log(np.maximum(power.mean(axis=(1, 2)), 1e-30))
    q2 = .5 * np.log(np.maximum((power**2).mean(axis=(1, 2)), 1e-60))
    return np.column_stack((qhalf, q1, q2))


def measurement(windows):
    power = abs(np.fft.fft(windows.astype(np.complex128) * HANN, axis=1))**2
    anchor = np.argmax(power[:, :, CORE].sum(axis=2), axis=1)
    band = (anchor[:, None] + np.arange(-2, 3)) % 64
    peak = np.take_along_axis(power, band[:, :, None], axis=1)
    c, g = moment_logs(peak[:, :, CORE]), moment_logs(peak[:, :, GUARD])
    contrast = c - g
    excess = np.tanh((contrast[:, [0, 2]] - contrast[:, 1:2]) / 2.)
    return np.column_stack((np.tanh(contrast[:, 1] / 4.), g[:, 0] - g[:, 1],
                            g[:, 2] - g[:, 1], excess, excess))


def exchanged(x, score, prior_support):
    ok = np.isfinite(x).all(axis=1)
    admitted = prior_support & ok
    output = np.full_like(x, np.nan)
    score_bin = np.floor(score / BIN_WIDTH).astype(int)
    strata = score_bin * 2 + (x[:, 2] >= np.log(2))
    rng = np.random.default_rng(SEED)
    gaps, real_change = [], 0
    for key in np.unique(strata[admitted]):
        ids = np.flatnonzero(admitted & (strata == key))
        if len(ids) < 2:
            continue
        ordered = rng.permutation(ids)
        donors = np.roll(ordered, 1)
        output[ordered] = x[ordered]
        output[ordered, -2:] = x[donors, -2:]
        gaps.extend(abs(score[ordered] - score[donors]))
        real_change += int(np.any(x[ordered, -2:] != x[donors, -2:], axis=1).sum())
    assert all(d < BIN_WIDTH for d in gaps)
    return output, dict(raw_short_waveform=int(ok.sum()), overlap_old_and_raw=int(admitted.sum()),
                        with_matched_donor=len(gaps), numerically_changed=int(real_change),
                        donor_logit_gap_median=float(np.median(gaps)) if gaps else None,
                        donor_logit_gap_max=float(np.max(gaps)) if gaps else None)


def check():
    tone = np.exp(2j*np.pi*5*np.arange(64)/64)
    data = np.broadcast_to(tone[None, :, None], (1, 64, 17))
    z = measurement(data).copy()
    np.testing.assert_allclose(z[:, [0, 3, 4, 5, 6]], 0., atol=1e-14)
    np.testing.assert_allclose(measurement(data * (2+4j)), z, atol=1e-14)
    a = np.ones((2, 3, 5))
    a[1, 0, 0] = 16
    a[1, 1:] = 0
    m = moment_logs(a)
    np.testing.assert_allclose(m[0], 0.)
    assert m[1, 0] < m[1, 1] < m[1, 2]
    test = np.tile(np.arange(7), (6, 1)).astype(float) + np.arange(6)[:, None]
    test[:, 2] = [0, 0, 0, 3, 3, 0]
    v, report = exchanged(test, np.array([.0, .05, .17, .02, .04, .28]), np.ones(6, dtype=bool))
    assert (report["with_matched_donor"], report["numerically_changed"]) == (5, 5)
    np.testing.assert_array_equal(np.sort(v[:3, -2:], axis=0), np.sort(test[:3, -2:], axis=0))
    np.testing.assert_array_equal(np.sort(v[3:5, -2:], axis=0), np.sort(test[3:5, -2:], axis=0))
    assert np.isnan(v[-1]).all()


def design(x, arm):
    common = x[:, :-4]
    if arm == "mean_and_guard":
        phase = np.zeros((len(x), 2), dtype=x.dtype)
    elif arm == "same_neighborhood":
        phase = x[:, -4:-2]
    else:
        phase = x[:, -2:]
    return np.column_stack((common, phase))


def complete_replay(project, data, output):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / name) for name in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter/rd_filter.py")))
    cfar = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_joshi_rd_cfar_baseline/cfar.py")))
    core, raw_training, ids, labels, _ = base.prepare_training(r, project, data)
    core.finish(np.vstack([raw for _, raw in raw_training]), ids, labels)
    import study_local as local

    ordinary, ordinary_fit = local.train(data, project)
    local_lock = base.read(base.confirm.LOCAL / "lock.json")
    assert ordinary_fit == local_lock["fit"]
    parent = base.read(base.neighbors.CONFIRM / "lock.json")["bases"]["local"]
    inherited = parent["methods"]["aligned_global"]["chosen"]
    cut = parent["frozen_threshold"]
    local_width = local_lock["selected"]["all_local"]["cal_recall80"]["strength"]
    inherited_width = inherited["width"]
    coverage = {}

    def frame_inputs(day, scope, raw=None):
        return base.detector_inputs(r, local, data, project, day, scope, raw, core, ordinary,
                                    inherited_width, local_width)

    input_train = [frame_inputs(day, "train", raw) for day, raw in raw_training]
    local_train = np.vstack([bank.variables[ready, 1:] for _, bank, _, ready in input_train])
    lo, med, hi = np.quantile(local_train, [.25, .5, .75], axis=0)
    spread = np.maximum(hi-lo, .125)

    def input_frame(day, scope, arrays):
        raw, bank, scores, ready = arrays
        hw = shared.read_observations(r, project, data, day, bank.calls)
        physical, counts = exchanged(hw, bank.calls[:, 0], ready)
        supported = np.isfinite(physical).all(axis=1)
        cov = dict(candidates=len(scores), old_support=int(ready.sum()), **counts)
        high = scores[:, 0] >= cut
        cov["inherited_above_cut"] = int(high.sum())
        cov["joint_above_cut"] = int((high & supported).sum())
        cov["joint_below_cut"] = int((~high & supported).sum())
        coverage[f"{day}_{scope}"] = cov
        design_rows = base.input_matrix(raw, bank, scores, cut, core, med, spread)
        assert np.isfinite(design_rows[supported]).all()
        matrix = np.column_stack((design_rows, physical.astype(np.float32)))
        if scope == "full":
            np.testing.assert_array_equal(bank.calls, r.engine.original(data, day, "full"))
            if day in EXPECTED_LATE:
                assert len(bank.calls) == EXPECTED_LATE[day]
        print(day, scope, cov, flush=True)
        return matrix, scores, bank.calls, supported

    train = [input_frame(day, "train", arrays) for (day, _), arrays in zip(raw_training, input_train, strict=True)]
    full = np.vstack([u[0] for u in train])
    score_train = np.concatenate([u[1][:, 0] for u in train])
    eligible_labels = np.concatenate([u[3] for u in train])[ids]
    selected, y = ids[eligible_labels], labels[eligible_labels]
    fitted, details = shared.fit(full[selected], score_train[selected]-cut, y, exposure_rounds=300)
    fit_day = np.concatenate([np.repeat(day, len(raw)) for day, raw in raw_training])[selected]
    composition = {}
    for day in np.unique(fit_day):
        same_day = fit_day == day
        composition[day] = dict(ship=int((same_day & y).sum()), nonship=int((same_day & ~y).sum()),
                                below_cut=int((same_day & (score_train[selected] < cut)).sum()))

    def date(day):
        x, ranked, ordinary_calls, supported = input_frame(day, "full", frame_inputs(day, "full"))
        penalties = {arm: shared.score(x, head, False) for arm, head in fitted.items()}
        for value in penalties.values():
            assert np.all(value[~supported] == 0)
            assert np.all((value[supported] > 0) & (value[supported] <= 1))
        graph, _, _ = cfar.attach(r, data, project, day, "full",
                                  (ordinary_calls, ordinary_calls, None), day in local.EARLY)
        return graph, {"stacked": ranked}, penalties

    early = {day: date(day) for day in local.EARLY}
    early_ranking, _ = base.confirm.ranked(r, early, "stacked", "baseline", 0., cut)
    n, area = r.engine.EXPECTED_TRAIN_AND_LOCK
    s = r.engine.earlier_score
    base.neighbors.alignment.baseline_difference(inherited["point"], s.snapshot(early_ranking, cut, n, area))

    @cache
    def late():
        return {day: date(day) for day in local.LATE}

    training = dict(details=details, per_day=composition, seed_order=base.SEEDS, batch_size=base.BATCH)
    shared.recalibrate.study(r, cfar, early, late, cut, coverage, training, output,
                             methods=ARMS, widths=base.WIDTHS, protocol=HERE / "PROTOCOL_ZH.md")
    file = output / "results.json"
    report = shared.json.loads(file.read_bytes())
    assert sum(coverage[f"{d}_full"]["candidates"] for d in local.LATE) == 30606
    area, n = r.engine.SCOPES["full"]
    report["fixed_half_deduction"] = {}
    for arm in ARMS:
        rows, _ = base.confirm.ranked(r, late(), "stacked", arm, .5, cut)
        same = cfar.prefix_metrics(rows, ceil(.8*n))[1]
        report["fixed_half_deduction"][arm] = dict(
            inherited=s.snapshot(rows, cut, n, area), retrospective_same132=s.snapshot(rows, same, n, area))
    shared.write(file, report)


def run(project, data, output):
    check()
    with patch.multiple(shared, ARMS=ARMS, NEW_FEATURES=FEATURES, measure=measurement, design=design):
        complete_replay(project, data, output)


if __name__ == "__main__":
    with patch.multiple(shared, HERE=HERE, run=run):
        shared.main()
