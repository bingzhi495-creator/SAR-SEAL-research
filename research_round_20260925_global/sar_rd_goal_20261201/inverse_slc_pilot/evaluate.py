"""Assess adjoint-generated, normalized local RD powers against actual early paired measurements."""
import argparse
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
import tifffile
import torch

from operator_pair import ROOT, LocalFocus

sys.path.insert(0, str(ROOT / "local_rd_input"))
from frames import analyze
from phase_projection import project

OUT = Path(__file__).resolve().parent


def packed(k):
    folders = ("rolling_origin/private/new_power_vh",
               "power_rd_dual/private/packs_vh_train",
               "third_development_signal/private/packs",
               "third_development_signal/additional/20200514/private/packs")
    return next(p for d in folders if (p := ROOT / d / (k + ".npz")).is_file())


def inner(x, y):
    return torch.sum(x.to(torch.complex128).conj() * y.to(torch.complex128))


def independent_check(op, xml, safe, rng):

    def random(size):
        return (rng.standard_normal(size) +
                1j * rng.standard_normal(size)).astype(np.complex64)

    rx = random((op.height, 512))
    x = torch.as_tensor(rx, device=op.device)
    y = torch.as_tensor(random((512, 512)), device=op.device)
    fx = op.forward(x)
    lhs, rhs = inner(fx, y), inner(x, op.adjoint(y))
    relative = float((abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-12)).item())
    reference = project(rx, xml, safe, 1, True, device=op.device)
    amp = fx.abs().cpu().numpy()
    parity = float(
        np.sqrt(
            np.square(amp - reference, dtype=np.float64).sum() /
            np.square(reference, dtype=np.float64).sum()))
    assert relative < 5e-4 and parity < 5e-4, (relative, parity)
    return dict(relative_complex_dot_error=relative,
                relative_forward_amplitude_error=parity)


def block(power, g, centers):
    rows = np.arange(64, 449, 32)
    i = np.abs(g.pulse(rows)[:, None] - centers[None, :]).argmin(1)
    lo = np.arange(64, 448, 16)
    mask = g.valid(centers[i][:, None], lo[None, :]) & g.valid(
        centers[i][:, None], (lo + 15)[None, :])
    mask &= (centers[i, None] - 32 >= 0) & (centers[i, None] + 31
                                            < g.rc_height)
    selected = power[i, :, 64:448].astype(np.float64)
    tab = selected.reshape(len(rows), 8, 8, len(lo),
                           16).mean(axis=(2, 4)).transpose(0, 2, 1)
    return tab, mask


def chart(k, product, height, summarize=block):
    xml = ET.parse(
        ROOT /
        f"intake_local/full_labels/train/DB_OPENSAR_VD_{k}.xml").getroot()
    safe = ROOT / "engineering_local/safe_annotations"
    assert xml.findtext("SARData/SARProduct") == product
    with np.load(packed(k), allow_pickle=False) as p:
        real = p["power"]
        centers = p["centers"]
        count = int(p["sample_count"])
        clean = ET.fromstring(str(p["header"].item()))
    assert count == height and clean.findtext("SARData/SARProduct") == product
    assert xml.findtext("SARData/SLCSwath") == clean.findtext(
        "SARData/SLCSwath")
    for f in ("SARData_Line", "SARData_Sample", "Latitude", "Longitude"):
        assert np.array_equal(
            np.fromstring(clean.findtext("ProcessingData/Corner_Coord/" + f),
                          sep=" "),
            np.fromstring(xml.findtext("ProcessingData/Corner_Coord/" + f),
                          sep=" "))
    assert real.shape == (len(centers), 64,
                          512) and np.isfinite(real).all() and np.all(
                              real >= 0)
    slc = tifffile.imread(ROOT /
                          f"slc_local/train/DB_OPENSAR_VD_{k}_SLC_VH.tiff")
    assert slc.shape == (
        512, 512) and np.iscomplexobj(slc) and np.isfinite(slc).all()
    normalized = slc.astype(np.complex64) / np.sqrt(
        np.mean(abs(slc.astype(np.complex128))**2))
    rng = np.random.default_rng(20261201 + int(k))
    scramble = abs(normalized) * np.exp(
        1j * rng.permutation(np.angle(normalized).ravel()).reshape(512, 512))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    op = LocalFocus(xml, safe, height, device)
    checks = independent_check(op, xml, safe, rng)
    data, mask = summarize(real, op.geometry, centers)
    samples = {"measured": data}
    for tag, image in (("paired", normalized), ("random_phase", scramble)):
        synthetic = op.adjoint(
            torch.as_tensor(image.astype(np.complex64),
                            device=device)).cpu().numpy()
        frames, idx = analyze(synthetic)
        assert np.array_equal(idx, centers)
        samples[tag], _ = summarize(abs(frames)**2, op.geometry, centers)
    return samples, mask, checks


def normalize(v):
    v = np.maximum(v, np.finfo(float).tiny)
    return v / v.sum(axis=-1, keepdims=True)


def js(pred, truth):
    p = normalize(pred)
    q = normalize(truth)
    mid = (p + q) * .5
    return float(
        np.mean(.5 * ((p * np.log2(p / mid)).sum(-1) +
                      (q * np.log2(q / mid)).sum(-1))))


def correlation(a, b):

    def logw(z):
        z = z / np.median(z[z > 0])
        return np.log(np.maximum(z, 1e-6)).ravel()

    x, y = logw(a), logw(b)
    if min(np.std(x), np.std(y)) <= 1e-8: return None
    return float(
        np.mean((x - x.mean()) * (y - y.mean())) / (x.std() * y.std()))


def comparisons(selected, other, mask):
    gt = selected["measured"][mask]
    template = normalize(other["measured"][mask]).mean(axis=0)
    result = {}
    for name, pred in (("paired", selected["paired"][mask]),
                       ("swapped", other["paired"][mask]),
                       ("random_phase", selected["random_phase"][mask])):
        result[name] = dict(js_bits=js(pred, gt),
                            log_power_correlation=correlation(pred, gt),
                            envelope_correlation=correlation(
                                pred.mean(-1), gt.mean(-1)))
    result["uniform_spectrum"] = {"js_bits": js(np.full_like(gt, .125), gt)}
    result["other_measured_mean_spectrum"] = {
        "js_bits": js(np.broadcast_to(template, gt.shape), gt)
    }
    return result


def average(results):
    return {
        mode: {
            key: float(np.mean([r[mode][key] for r in results]))
            for key in results[0][mode]
        }
        for mode in results[0]
    }


def main(check_repeat=False):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    chosen = json.loads(
        (OUT / "selection.json").read_text(encoding="utf8"))["products"]
    audit = {}
    summary = {}
    for product, cohort in chosen.items():
        bundles = [
            chart(k, product, n)
            for k, n in zip(cohort["ids"], cohort["heights"])
        ]
        mask = bundles[0][1] & bundles[1][1]
        for arr, _, _ in bundles:
            for tab in arr.values():
                mask &= tab.sum(axis=-1) > 0
        assert mask.any()
        res = [
            comparisons(bundles[i][0], bundles[1 - i][0], mask) for i in (0, 1)
        ]
        summary[product] = average(res)
        audit[product] = dict(swath=cohort["swath"],
                              valid_cells_per_chip=int(mask.sum()),
                              source_ids=cohort["ids"],
                              checks={
                                  k: v[2]
                                  for k, v in zip(cohort["ids"], bundles)
                              },
                              by_chip=dict(zip(cohort["ids"], res)))
    preds = list(summary.values())
    wins = dict(js_true_better_swap=sum(
        v["paired"]["js_bits"] < v["swapped"]["js_bits"] for v in preds),
                js_true_better_random_phase=sum(
                    v["paired"]["js_bits"] < v["random_phase"]["js_bits"]
                    for v in preds),
                js_true_better_both=sum(v["paired"]["js_bits"] < min(
                    v["swapped"]["js_bits"], v["random_phase"]["js_bits"])
                                        for v in preds),
                js_true_better_uniform=sum(
                    v["paired"]["js_bits"] < v["uniform_spectrum"]["js_bits"]
                    for v in preds),
                js_true_better_other_measured_mean=sum(
                    v["paired"]["js_bits"] < v["other_measured_mean_spectrum"]
                    ["js_bits"] for v in preds),
                power_correlation_true_better_swap=sum(
                    v["paired"]["log_power_correlation"] > v["swapped"]
                    ["log_power_correlation"] for v in preds))
    out = dict(event_selection=False,
               charts=10,
               acquisitions=5,
               means_equal_acquisition_weight=average(preds),
               by_product=summary,
               wins_by_acquisition=wins,
               predeclared_proxy_gate_pass=wins["js_true_better_both"] >= 4
               and wins["power_correlation_true_better_swap"] >= 4,
               geometry_and_numeric_checks=audit)
    destination = OUT / "measurements.json"
    if check_repeat:
        first = json.loads(destination.read_text(encoding="utf8"))

        def differences(a, b):
            if isinstance(a, dict):
                assert a.keys() == b.keys()
                for key in a:
                    yield from differences(a[key], b[key])
            elif isinstance(a, float):
                yield abs(a - b)
            else:
                assert a == b

        discrepancy = max(differences(first, out))
        assert discrepancy < 1e-5, discrepancy
        replay = dict(
            repeated_charts=out['charts'],
            acquisitions=out['acquisitions'],
            metrics_and_operator_checks_maximum_absolute_difference=discrepancy,
            identical_counts_selections_and_gate=True)
        (OUT / 'repeatability.json').write_text(json.dumps(replay, indent=2) +
                                                '\n',
                                                encoding='utf8')
    else:
        destination.write_text(json.dumps(out, indent=2) + "\n",
                               encoding="utf8")
    print(out["means_equal_acquisition_weight"], wins,
          out["predeclared_proxy_gate_pass"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--check-repeat',
        action='store_true',
        help='Repeat all measurements and compare with the first run.')
    main(parser.parse_args().check_repeat)
