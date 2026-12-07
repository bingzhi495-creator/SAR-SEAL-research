"""Measure range-edge connectivity in native VH range-Doppler spectra."""
from pathlib import Path
import runpy
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.ndimage import label

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ARMS = ("same_frequency", "marginal_even", "marginal_odd", "pooled64", "longest_ridge")
LEVELS = (.1, .2, .3, .4, .5, .6, .7)


def attachment(p, root_range):
    peak = p[8, root_range]
    for level in reversed(LEVELS):
        groups, _ = label(p >= level * peak)
        centre = groups[8, root_range]
        if centre in groups[:, 0] or centre in groups[:, -1]:
            return level
    return 0.


def preserve_marginals(p, phase):
    output = p.copy()
    for rng in (slice(0, 15), slice(18, 33)):
        region = output[:, rng]
        height, width = (n - (n - phase) % 2 for n in region.shape)
        a = region[phase:height:2, phase:width:2]
        b = region[phase:height:2, phase+1:width:2]
        c = region[phase+1:height:2, phase:width:2]
        d = region[phase+1:height:2, phase+1:width:2]
        delta = np.minimum(b,c) - np.minimum(a,d)
        a += delta
        d += delta
        b -= delta
        c -= delta
    return output


def measures(waves):
    result = np.full((len(waves), 3), -1.e10)
    if waves.shape[1:] != (64, 33):
        return result
    power = np.abs(np.fft.fft(waves * np.hanning(64)[None,:,None],axis=1))**2
    for i, p in enumerate(power):
        if not np.isfinite(p).all() or not (p[:,15:18]>0).any():
            continue
        f, col = np.unravel_index(p[:,15:18].argmax(), (64,3))
        p = p[(f + np.arange(-8,9))%64]
        control = tuple(preserve_marginals(p, phase) for phase in (0,1))
        result[i] = [attachment(a,col+15) for a in (p,*control)]
    return result


def main():
    shared = SimpleNamespace(**runpy.run_path(str(BASE/"west_rd_flank_complex_prediction"/"study.py")))
    toolkit = SimpleNamespace(**runpy.run_path(str(BASE/"west_native_flank_spectral_specificity"/"specificity.py")))
    upstream = toolkit.load(toolkit.ANCESTOR)
    lighter = toolkit.load(toolkit.POOLED, "two_flank.py")
    ridge = toolkit.load(toolkit.RIDGE)
    nested = toolkit.load(toolkit.NESTED, "nested_flank.py")
    chosen = {}

    def features(waves, *args):
        short = nested.nested(waves, 64)
        return np.column_stack((measures(short), lighter.spectrum_scores(short)[:,2], ridge.measure(waves)[:,0]))

    def compare(context):
        report = shared.gather(context, chosen, toolkit)
        def renamed(table):
            return {label: table[old] for label,old in zip(ARMS[:3], shared.ARMS[:3], strict=True)}
        for key in ("thresholds","frozen","trials"):
            report[key] = renamed(report[key])
        report["diagnostics_equal_number"] = {k:renamed(v) for k,v in report["diagnostics_equal_number"].items()}
        return report

    with patch.dict(upstream.run.__globals__, dict(HERE=HERE, ARMS=ARMS, ACTIVE_ARMS=(),
            EXTRA_REPORT=compare, measure=features, MATCHED=(), LIMITS=())):
        upstream.main()


if __name__ == "__main__":
    main()
