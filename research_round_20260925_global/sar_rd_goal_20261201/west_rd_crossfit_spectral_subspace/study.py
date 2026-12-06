"""Project the measured local reference spectrum across disjoint pulse halves."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
ARMS = ("no_projection", "crossfit", "rotated_subspace")
NAMES = ("lock.json", "results.json")
EPS = 1e-25


def load(name):
    return SimpleNamespace(**runpy.run_path(str(PUBLIC / name)))


def project_fraction(samples, modes):
    power = np.sum(abs(samples) ** 2, axis=-1)
    removed = abs(np.einsum("...rf,...f->...r", samples, modes.conj())) ** 2
    return np.maximum(power - removed, 0.), removed / np.maximum(power, EPS)


def estimate_background(background):
    norm = np.maximum(np.linalg.norm(background, axis=-1, keepdims=True), EPS)
    normalized = background / norm
    covariance = np.einsum("...rf,...rg->...fg", normalized, normalized.conj())
    values, vectors = np.linalg.eigh(covariance)
    return vectors[..., -1], values[..., -1] / np.maximum(values.sum(-1), EPS)


def stack_spectra(cfar, traces):
    _, scale = cfar.reference_mask(traces)
    floor = np.maximum(scale.mean(axis=1, keepdims=True) * 1e-12, cfar.POWER_EPS)
    traces = traces / np.maximum(scale, floor)[:, None, :]
    batch, n, ranges = traces.shape
    full = abs(np.fft.fft(traces * cfar.TAPER, axis=1)) ** 2
    outside = full[:, :, cfar.REF]
    rank = int(np.ceil(.75 * outside.shape[-1])) - 1
    ordered = np.partition(outside, rank, axis=-1)[..., rank]
    ratio = cfar.ratio(full[:, :, cfar.CUT], ordered[:, :, None])
    frequency, pos = np.unravel_index(np.argmax(ratio.reshape(batch, -1), axis=1), ratio.shape[1:])
    column = np.flatnonzero(cfar.CUT)[pos]
    halves = traces.reshape(batch, 2, n // 2, ranges)
    spectrum = np.fft.fft(halves * np.hanning(n // 2)[None, None, :, None], n=n, axis=2)
    spectrum = spectrum.transpose(0, 2, 3, 1)
    idx = np.arange(batch)
    window = (frequency[:, None] + np.arange(-3, 4)) % n
    columns = column[:, None] + np.arange(-1, 2)
    center = spectrum[idx[:, None, None], window[:, :, None], columns[:, None, :], :].transpose(0, 3, 2, 1)
    outside = spectrum[idx[:, None], window][:, :, cfar.REF].transpose(0, 3, 2, 1)
    return center, outside


def physical_readout(cfar, traces):
    center, background = stack_spectra(cfar, traces)
    mode, share = estimate_background(background)
    test_mode = mode[:, ::-1]
    shifted = np.roll(test_mode, 2, axis=-1)
    def contrast(tested, reference):
        signal = tested.mean(-1)
        noise = np.median(reference, axis=-1)
        return np.min(10 * np.log10(np.maximum(signal, EPS) / np.maximum(noise, EPS)), axis=-1)
    original = contrast((abs(center)**2).sum(-1), (abs(background)**2).sum(-1))
    center_clean, removed_center = project_fraction(center, test_mode)
    clean, removed_ref = project_fraction(background, test_mode)
    naive_center, _ = project_fraction(center, shifted)
    naive_ref, _ = project_fraction(background, shifted)
    return np.column_stack((original, contrast(center_clean, clean),
        contrast(naive_center, naive_ref), share.mean(1), removed_center.mean((1,2)),
        removed_ref.mean((1,2))))


def marked_labels(graph, high):
    rows = sorted(graph.mark(high), key=lambda x: x[3])
    if len(rows) != len(high) or not np.array_equal([r[0] for r in rows], high[:,0]):
        raise ValueError("Role map changed its frozen order")
    return np.array([row[1] for row in rows])


def pair_diagnostic(graph, high, features):
    label = marked_labels(graph, high)
    finite = np.isfinite(features).all(1)
    ship, = np.nonzero(finite & (label == "tp"))
    other, = np.nonzero(finite & (label == "explicit_nonship"))
    distance = abs(high[ship,None,0] - high[None,other,0])
    a, b = linear_sum_assignment(np.where(distance <= .10, distance, 1e5))
    valid = distance[a,b] <= .10
    a, b = a[valid], b[valid]
    if not len(a):
        return dict(pairs=0)
    diff = features[ship[a]]-features[other[b]]
    return dict(pairs=len(a), median_score_gap=float(np.median(distance[a,b])),
                wins=(np.sum(diff > 0, axis=0)+.5*np.sum(diff == 0, axis=0)).tolist(),
                median_delta=np.median(diff,axis=0).tolist())


def conditional(r, cfar, frames, n, area):
    result = {}
    for i, arm in enumerate(ARMS):
        marked = {}
        for day, (graph, high, features, _) in frames.items():
            mask = np.isfinite(features).all(1)
            candidate = high[mask].copy()
            candidate[:,0] = features[mask,i]
            marked[day] = graph.mark(candidate)
        rank = r.engine.rank_inputs(marked)
        ap, cutoff = cfar.prefix_metrics(rank, 99)
        result[arm] = dict(ap=ap, same_99=r.engine.earlier_score.snapshot(rank,cutoff,n,area))
    return result


def run(project, data, work):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project/n) for n in ("tools_local","power_rd_projection","local_rd_input","")]
    ridge = load("west_rd_half_local_ridge_gate/study.py")
    cfar = load("west_joshi_rd_cfar_baseline/cfar.py")
    r = load("rd_native_spectral_filter/rd_filter.py")
    parent = ridge.read(PUBLIC/"west_rd_half_local_ridge_gate/results.json")
    early_parent = ridge.read(PUBLIC/"west_rd_half_local_ridge_gate/lock.json")
    with patch.dict(ridge.measure.__globals__, {"half_contrast": physical_readout,
                "ARMS": (*ARMS, "mode_fraction", "projected_center")}):
        early, old_aff = ridge.observations(r,cfar,data,project,r.wind["EARLY"])
        assert old_aff == early_parent["support"]
        n, area = r.engine.EXPECTED_TRAIN_AND_LOCK
        with patch.dict(ridge.lock_points.__globals__, {"ARMS": ARMS}):
            choice, original = ridge.lock_points(r,early,n,area)
        path = work/"lock.json"
        r.engine.save(path, dict(choices=choice, original=original, support=old_aff,
                    protocol_sha256=ridge.digest(HERE/"PROTOCOL_ZH.md"), late_used_for_lock=False))
        print("July-only gate saved.", flush=True)
        late, support = ridge.observations(r,cfar,data,project,r.wind["LATE"])
    if support != parent["support"]:
        raise ValueError("Common candidate support failed to match the registered input")
    baseline = ridge.marks(late)
    area,n = r.engine.SCOPES["full"]
    original = r.engine.earlier_score.snapshot(r.engine.rank_inputs(baseline),r.CUT,n,area)
    if original != parent["original"]:
        raise ValueError("Original high point changed")
    replay = {}
    for i, (arm, rule) in enumerate(choice.items()):
        replay[arm] = {key:ridge.compare(r,late,baseline,i,rule[key]["gate"],n,area)
                      for key in ("identities","counts_only")}
    r.engine.save(work/"results.json", dict(original=original, frozen=replay,
                measurement_names=(*ARMS, "mode_share","projected_center","projected_reference"),
                matching=conditional(r,cfar,late,n,area), role_summary=ridge.role_diagnostic(late),
                within_score_pairs={d:pair_diagnostic(*day[:3]) for d,day in late.items()},
                support=support, lock_sha256=ridge.digest(path), formal_confirmation_scored=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("data",type=Path)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    if any((HERE/n).exists()!=args.verify for n in NAMES):
        raise FileExistsError("Check previous study receipts.")
    with TemporaryDirectory(prefix="west_crossfit_spectral_",dir=args.data) as scratch:
        work = Path(scratch)
        run(args.project,args.data,work)
        if args.verify:
            digests = {}
            for name in NAMES:
                payload = (work/name).read_bytes()
                if payload != (HERE/name).read_bytes():
                    raise ValueError(f"Independent repeat changed {name}")
                digests[name] = sha256(payload).hexdigest()
            (HERE/"verification.json").write_text(json.dumps({"byte_exact":digests,
                "formal_confirmation_scored":False},indent=2)+"\n",encoding="utf8")
        else:
            for name in NAMES:
                (work/name).replace(HERE/name)


if __name__ == "__main__":
    main()
