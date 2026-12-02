"""Model ambiguity and direction-specific half-aperture transfer using actual radar geometry."""

import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DAYS = ("20200824", "20200910")
SEARCH = np.array([(e, n) for n in range(-40, 41, 20) for e in range(-40, 41, 20)])
FULL = np.array([(e, n) for n in range(-80, 81, 20) for e in range(-80, 81, 20)])
NEAR = np.flatnonzero(np.max(np.abs(FULL), axis=1) <= 40)
TRUTH = np.array([(0, 0), (10, 10), (10, -10), (-10, 10), (-10, -10),
                  (5, 5), (5, -5), (-5, 5), (-5, -5)])
TAPER = np.hanning(128)
TAPER /= TAPER.sum()
BETA = (.5, 1.)
TINY = 1e-14
CARDINAL = np.array([[-20, 0], [20, 0], [0, -20], [0, 20]])
CARDINAL_NEIGHBORS = {
    i: [(k, j) for k in range(4) for j, other in enumerate(SEARCH)
        if (position + CARDINAL[k] == other).all()]
    for i, position in enumerate(SEARCH)
}


def power_terms(demod_bins, samples_ranges, mismatch, beta):
    low = np.floor(demod_bins)
    fraction = demod_bins - low
    offset = low - samples_ranges
    sample = (1 - fraction) * np.sinc(beta * offset) + fraction * np.sinc(beta * (offset + 1))
    return sample * np.exp(2j * np.pi * mismatch)


def half_powers(demod_bins, samples_ranges, mismatch, beta):
    terms = power_terms(demod_bins, samples_ranges, mismatch, beta)
    return np.abs((terms.reshape(*terms.shape[:-1], 2, 128) * TAPER).sum(axis=-1)) ** 2


def position_metrics(powers, truth):
    i, j = powers.argmax(axis=0)
    first, second = SEARCH[[i, j]]
    q = np.maximum(powers, TINY)
    losses = 10 * np.log10([q[j, 1] / q[i, 1], q[i, 0] / q[j, 0]])
    return (
        np.linalg.norm(first - second), np.linalg.norm(first - truth),
        np.linalg.norm(second - truth), np.mean(losses),
        np.max(np.abs([first, second])) == 40,
    )


def cardinal_losses(powers, axes):
    # The closer cardinal axis is chosen by normalized inner products.
    identity = np.argmax(np.abs(CARDINAL @ axes / 20), axis=1)
    q = np.maximum(powers, TINY)
    accum = [[], []]
    for k, best in enumerate(powers.argmax(axis=0)):
        for direction, j in CARDINAL_NEIGHBORS[int(best)]:
            accum[identity[direction]].append(10 * np.log10(q[best, k] / q[j, k]))
    return accum


def q(v):
    return np.round(np.quantile(v, (.1, .5, .9, .99)), 4).tolist() if len(v) else None


def get_positions(day, anchors, offsets, physical):
    en_as_rc = np.column_stack((-offsets[:, 1], offsets[:, 0])) / 20
    cells = (anchors[:, None, :] + en_as_rc[None, :, :]).reshape(-1, 2)
    _, lon, lat, forward = physical(day, cells)
    return (lon.reshape(len(anchors), -1), lat.reshape(len(anchors), -1), forward)


def simulate(day, data, choose_native, physical, radar, real_phi, ground_jacobian):
    bpath = data / "west_echo_only_route" / f"{day}_echo.npz"
    threshold = json.loads((PUBLIC / "west_echo_only_route" / "results.json").read_bytes())["center_route_cut"]
    with np.load(bpath, allow_pickle=False) as z:
        raw = z["full"]
        anchors = raw[raw[:, 0] >= threshold, 1:].astype(int)
    inventory, _ = radar.raw_paths(day)
    selected, geometry = choose_native(day, anchors, inventory)
    lon, lat, forward = get_positions(day, anchors, FULL, physical)
    tlon, tlat, _ = get_positions(day, anchors, TRUTH, physical)
    shape = {str(b): [] for b in BETA}
    centered = {str(b): [] for b in BETA}
    power_directions = {str(b): [[], []] for b in BETA}
    num = Counter()
    max_scalar_gap = 0.
    native_azimuth_range = []
    for i, (name, anchor, width, _, _) in sorted(selected.items()):
        if width != 256:
            continue
        num["center_support"] += 1
        prm = geometry[name][1]
        geo = prm[0]
        full_r, full_c = radar.inverse_bilinear(geo, lat[i], lon[i])
        if np.any(np.minimum.reduce((full_r, full_c, 511-full_r, 511-full_c)) < 0):
            continue
        pulse = np.rint(geo.pulse(full_r)+.5).astype(int)
        both, in_nominal = radar.window_support(geometry[name], pulse, full_r, full_c, inventory[name][1])
        if not both[:, -1].all():
            continue
        num["common_full_grid_support"] += 1
        num["nominal_full_grid_support"] += int(in_nominal[:, -1].all())
        truth_r, truth_c = radar.inverse_bilinear(geo, tlat[i], tlon[i])
        rr, cc = full_r[NEAR], full_c[NEAR]
        t = pulse[NEAR, None] + np.arange(-128, 128)
        row, col = anchor[1:]
        pos = ground_jacobian(geo, forward, row, col)
        axes = pos / np.linalg.norm(pos, axis=0)
        native_azimuth_range.append(abs(axes[:, 0] @ axes[:, 1]))
        demod, _, _ = radar.phase_coordinates(prm, t, rr[:, None], cc[:, None])
        hyp_phase = real_phi(prm, t, rr[:, None], cc[:, None])
        offsets, _, _ = radar.phase_coordinates(prm, t[None, :, :], truth_r[:, None, None], truth_c[:, None, None])
        point_phase = real_phi(prm, t[None, :, :], truth_r[:, None, None], truth_c[:, None, None])
        mismatch = point_phase-hyp_phase[None, :, :]
        assert np.all(np.isfinite(demod)) and 0 <= demod.min() and demod.max() < 511
        # On-grid truth uses the exact same hypothesized trajectory, including true rounding.
        np.testing.assert_allclose(offsets[0, 12], demod[12], atol=1e-10, rtol=0)
        np.testing.assert_allclose(mismatch[0, 12], 0., atol=1e-10, rtol=0)
        for b in BETA:
            name_b = str(b)
            powers = half_powers(demod[None, :, :], offsets, mismatch, b)
            assert powers.shape == (len(TRUTH), len(SEARCH), 2)
            assert np.min(powers) >= 0 and np.max(powers) <= 1+1e-10
            if i % 23 == 0:
                j = int(powers[4, :, 0].argmax())
                m = power_terms(demod[j], offsets[4, j], mismatch[4, j], b)
                scalar = abs(sum(complex(z)*float(w) for z,w in zip(m[:128], TAPER, strict=True)))**2
                gap = abs(scalar-powers[4,j,0])
                assert gap<1e-12
                max_scalar_gap = max(max_scalar_gap, float(gap))
                num["direct_complex_checks"] += 1
            for k,p in enumerate(powers):
                stats = position_metrics(p, TRUTH[k])
                shape[name_b].append(stats)
                if k == 0:
                    centered[name_b].append(stats)
                losses = cardinal_losses(p, axes)
                for bank, ls in zip(power_directions[name_b], losses):
                    bank.extend(ls)

    def summarize(rows):
        rows = np.asarray(rows).reshape(-1, 5)
        return dict(models=len(rows), exact_same_peak=int(np.sum(rows[:,0]==0)),
                    shift_more_than_20m=int(np.sum(rows[:,0]>20.00001)),
                    half_peak_displacement_counts={str(round(dist,6)):int(np.sum(rows[:,0]==dist))
                                                   for dist in np.unique(rows[:,0])},
                    first_error_m=q(rows[:,1]), second_error_m=q(rows[:,2]),
                    transfer_loss_db=q(rows[:,3]),
                    transfer_loss_db_far_peak_cases=q(rows[rows[:,0]>20.00001,3]),
                    touches_search_edge=int(rows[:,4].sum()))

    report={}
    for b in BETA:
        k=str(b)
        directional=power_directions[k]
        report[k]=dict(
            all_subgrid_positions=summarize(shape[k]), exact_center=summarize(centered[k]),
            shifted_20m_by_geometry=dict(
                closer_to_azimuth=dict(samples=len(directional[0]),loss_db=q(directional[0])),
                closer_to_range=dict(samples=len(directional[1]),loss_db=q(directional[1])),
            ),
        )
    return dict(anchors=len(anchors),checked=num,results=report,
                native_axes_absolute_cosine=q(native_azimuth_range), max_scalar_gap=max_scalar_gap)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("project", type=Path)
    args = cli.parse_args()
    spec = importlib.util.spec_from_file_location("psf_reference", PUBLIC / "native_psf_shape" / "measure.py")
    psf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(psf)

    methods = (*psf.setup(args.project), psf.phi, psf.ground_jacobian)
    tables = {}
    for name in DAYS:
        tables[name] = simulate(name, args.data, *methods)
        print(name, tables[name], flush=True)
    assert sum(row["anchors"] for row in tables.values()) == 624
    (HERE / "results.json").write_text(json.dumps(tables, indent=2, allow_nan=False)+"\n", encoding="utf8")
