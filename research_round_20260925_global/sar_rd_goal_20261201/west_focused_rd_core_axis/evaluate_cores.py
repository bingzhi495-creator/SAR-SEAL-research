"""Evaluate joint RD–focused bright-core shape on ordinary July known objects."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

from core_axes import OUTER, orientation, readout

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path[:0] = [str(PUBLIC / "west_july_lag_phase_transfer"),
                str(PUBLIC / "west_crosspol_first_mode_july")]
from evaluate import certified_swath, frequencies
from run_july import DAY, known_admitted, source
from analysis_july import cv_report, pair_up

NAMES = {"actual": "true_axis_agreement", "shift_vh": "focus_east_west_reflected",
         "scramble_vh": "focus_axis_rotated_45deg", "score_and_powers": "two_marginal_shapes"}
CALIPERS = ((.25, 1.), (.15, .7), (.35, 1.3))


def measurements(data, coords):
    raw = data / "ossdd_dense_detector" / DAY
    dual = data / "dense_polar_channels" / DAY
    filenames = set(json.loads(source.ordinary(raw / "grid.json").read_bytes())["files"])
    batches = defaultdict(list)
    for i, (row, col) in enumerate(coords[:, 1:].astype(int)):
        path = f"{row // 512 * 512}_{col // 512 * 512}.npz"
        if path not in filenames:
            raise ValueError("Candidate has no registered common RD–focused file")
        batches[path].append((i, row, col))
    records = {}
    receipt = Counter()
    offset = np.arange(-4, 5)
    for key, sites in batches.items():
        receipt["tiles"] += 1
        receipt["ordinary_input_tile_file_bytes_upper_bound"] += sum(
            source.ordinary(folder / key).stat().st_size for folder in (raw, dual))
        with source.load(raw / key) as a, source.load(dual / key) as b:
            rd, focus, support, (r0, c0) = (a[k] for k in ("rd", "focused", "domain", "offset"))
            for field in ("domain", "offset", "core"):
                np.testing.assert_array_equal(a[field], b[field])
            np.testing.assert_array_equal(rd, b["vh"])
            assert rd.shape == focus.shape == support.shape
        for i, row, col in sites:
            yy, xx = row - r0 + offset[:, None], col - c0 + offset[None, :]
            if yy.min() < 0 or xx.min() < 0 or yy.max() >= rd.shape[0] or xx.max() >= rd.shape[1]:
                raise ValueError("Missing expected stored tile halo")
            mask = support[yy, xx]
            assert bool(mask[4, 4])
            good_mask = mask[2:7, 2:7].all() and (OUTER & mask).sum() >= 30
            if not good_mask:
                receipt["incomplete_common_windows"] += 1
                continue
            r, f = (readout(image[yy, xx], mask) for image in (rd, focus))
            receipt["rd_defined"] += r is not None
            receipt["focus_defined"] += f is not None
            if r is not None and f is not None:
                records[i] = (r, f, int((OUTER & mask).sum()))
    return records, dict(receipt)


def signed(values):
    return dict(median=float(np.median(values)) if len(values) else None,
                positive=int((values > 1.e-10).sum()), negative=int((values < -1.e-10).sum()),
                tie=int((abs(values) <= 1.e-10).sum()))


def matched_stats(role, beam, x, scores, rd_axes, focus_axes, center_gap):
    out = {}
    for tag, (score_limit, contrast_limit) in zip(("primary", "tighter", "wider"), CALIPERS, strict=True):
        a, b = pair_up(role, beam, x, np.array([score_limit, contrast_limit, contrast_limit])).T
        ua = (rd_axes[a] * focus_axes[b].conj()).real
        ub = (rd_axes[b] * focus_axes[a].conj()).real
        paired = scores[a] - scores[b]
        out[tag] = dict(
            pairs=len(a), by_swath=dict(Counter(beam[a])),
            median_abs_covariate_difference=np.median(abs(x[a] - x[b]), axis=0).tolist() if len(a) else None,
            ship_minus_nonship={NAMES[key]: signed(paired[:, k])
                                for k, key in enumerate(("actual", "shift_vh", "scramble_vh"))},
            donor_swapped_axis_ship_minus_nonship=signed(ua - ub),
            actual_minus_donor_ship_minus_nonship=signed(paired[:, 0] - (ua - ub)),
            center_gap_ship_minus_nonship_m=signed(center_gap[a] - center_gap[b]),
        )
    return out


def evaluate(data, project):
    with source.load(data / "west_disjoint_consensus_rank" / f"{DAY}_features.npz") as old:
        calls = old["train_calls"]
    rows, role = known_admitted(data, project, calls)
    observed, receipt = measurements(data, calls[rows])
    if not observed:
        raise ValueError("No common axes on July known objects")
    ready = np.array(list(observed))
    positions = calls[rows[ready]]
    role_ready = role[ready]
    common, beam, overlap = certified_swath(data, project, positions)
    group = np.unique(positions[common, 1:].astype(int) // 512, return_inverse=True, axis=0)[1]
    scores = np.array([orientation(r, f) for r, f, _ in observed.values()])
    ra = np.array([r.axis for r, _, _ in observed.values()])
    fa = np.array([f.axis for _, f, _ in observed.values()])
    center_gap = np.array([np.linalg.norm(r.center - f.center) for r, f, _ in observed.values()])
    contrast = np.asarray([[r.contrast, f.contrast] for r, f, _ in observed.values()])
    x = np.column_stack((positions[:, 0], contrast))
    morphology = np.asarray([[r.anisotropy, r.scale_m, r.effective_cells,
                              f.anisotropy, f.scale_m, f.effective_cells, n]
                             for r, f, n in observed.values()])
    paired = matched_stats(role_ready[common], beam[common], x[common], scores[common],
                           ra[common], fa[common], center_gap[common])
    cv = cv_report(role_ready[common], beam[common], np.column_stack((x, morphology))[common],
                   scores[common], group)
    if cv is not None:
        cv["pooled_out_of_fold"] = {NAMES[k]: v for k, v in cv["pooled_out_of_fold"].items()}
    label = ("explicit_nonship", "ship")
    phys = {}
    for i, name in enumerate(label, 1):
        take = role_ready == i
        phys[name] = dict(
            median_actual_reflection_rot45=(np.median(scores[take], axis=0).tolist()
                                            if take.any() else None),
            median_center_gap_m=float(np.median(center_gap[take])) if take.any() else None,
            median_rd_and_focus_anisotropy=(np.median(morphology[take][:, (0, 3)], axis=0).tolist()
                                            if take.any() else None),
        )
    return dict(day=DAY, receipt=receipt, known=frequencies(role), joint_axes_defined=frequencies(role_ready),
                unique_swath=frequencies(role_ready[common]), covering_swath_counts=overlap.tolist(),
                physical=phys, matched=paired, cross_validation=cv,
                raw_waveform_bytes_opened=0, late_and_formal_identities_scored=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "results.json")
    args = parser.parse_args()
    args.output.write_text(json.dumps(evaluate(args.data, args.project), indent=2, allow_nan=False)
                           + "\n", encoding="utf-8")
