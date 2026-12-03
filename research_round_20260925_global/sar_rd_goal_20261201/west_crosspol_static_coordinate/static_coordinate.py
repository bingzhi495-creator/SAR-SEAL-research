"""Reciprocal static-coordinate prediction with held-out ordinary VV and VH pulses."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DAYS = ("20200724", "20200824", "20200910")
OFFSETS = np.array([(r, c) for r in (-1, 0, 1) for c in (-1, 0, 1)])
REFLECT = np.arange(8, -1, -1)
NOMINAL = 4
PULSES = np.arange(256)
FOLDS = (np.r_[0:64, 128:192], np.r_[64:128, 192:256])
SHIFT_NAMES = ("minus_half", "registered", "plus_half")
ARMS = ("transfer", "own", "reflected", "nominal", "wrong_phase")


def unit(x):
    return np.divide(x, np.abs(x), out=np.zeros_like(x), where=np.abs(x) > 0)


def mechanism(z):
    """Compare both transfer directions. The same clock is used at every point."""
    z = np.asarray(z).reshape(2, 9, 4, 64)
    cap = np.quantile(abs(z), .90, axis=-1, keepdims=True)
    clipped = np.minimum(abs(z), cap) * unit(z)
    clipped = clipped.reshape(2, 9, 256)
    scores = defaultdict(list)
    for train, hold in (FOLDS, FOLDS[::-1]):
        a, b = clipped[..., train], clipped[..., hold]
        average_a, average_b = a.mean(axis=-1), b.mean(axis=-1)
        rms_a, rms_b = np.sqrt(np.mean(abs(a)**2, axis=-1)), np.sqrt(np.mean(abs(b)**2, axis=-1))
        locations = np.argmax(abs(average_a) / rms_a, axis=1)
        corrupted = (a * (1j ** (train % 4))).mean(axis=-1)
        sham = np.argmax(abs(corrupted) / rms_a, axis=1)
        prediction = (average_b * unit(average_a).conj()).real / rms_b
        for source, target in ((0, 1), (1, 0)):
            source_track = locations[source]
            tracks = (source_track, locations[target], REFLECT[source_track], NOMINAL, sham[source])
            for key, index in zip(ARMS, tracks, strict=True):
                scores[key].append(float(prediction[target, index]))
            scores[f"{('vv', 'vh')[target]}_transfer_minus_reflected"].append(
                float(prediction[target, source_track] - prediction[target, REFLECT[source_track]]))
            scores["source_own_agrees"].append(float(source_track == locations[target]))
            scores["off_center_fold"].append(float(source_track != NOMINAL))
    return {key: float(np.mean(values)) for key, values in scores.items()}


def coordinates(native, prm, longitude, latitude, center, pulse_count):
    geo = prm[0]
    rr, cc = native.radar.inverse_bilinear(geo, latitude, longitude)
    if not ((rr >= 0).all() and (rr <= 511).all() and (cc >= 0).all() and (cc <= 511).all()):
        return None
    _, nominal = native.radar.window_support((prm,), np.repeat(center, 9), rr, cc, pulse_count)
    if not nominal[:, -1].all():
        return None
    time = center + PULSES - 128
    bins, _, _ = native.radar.phase_coordinates(prm, time[None, :], rr[:, None], cc[:, None])
    if not ((bins >= .5).all() and (bins < 510.5).all()):
        return None
    _, fd, rate = native.radar.phase_coordinates(prm, center - .5, rr, cc)
    t = time - (center - .5)
    phase = fd[:, None] * t + .5 * rate[:, None] * t**2
    return time[None, :], bins, phase


def read_supported(native, data, day, high):
    files, inventory = native.radar.raw_paths(day)
    choices, geometry = native.choose_native_crops(day, high, files)
    surface = (high[:, None, :] + OFFSETS).reshape(-1, 2)
    _, lon, lat, _ = native.physical_locations(day, surface)
    lon, lat = lon.reshape(-1, 9), lat.reshape(-1, 9)
    by_chip = defaultdict(list)
    count = Counter(high=len(high), central_nominal_256=int(sum(
        width == 256 and nominal for _, _, width, _, nominal in choices.values())))
    observations = {}
    for idx, (chip, (center, _, _), width, _, nominal) in choices.items():
        if width == 256 and nominal:
            by_chip[chip].append((idx, int(center)))
    for chip, candidates in by_chip.items():
        beam, n, vv, vh, _ = files[chip]
        prms = geometry[chip]
        if not all(np.allclose(a, b, atol=1e-9, rtol=0.) for a, b in zip(prms[0][1:], prms[1][1:], strict=True)):
            count["source_parameter_reject"] += len(candidates)
            continue
        raw = [np.load(p, allow_pickle=False, mmap_mode="r") for p in (vv, vh)]
        for row, center in candidates:
            paths = [coordinates(native, prm, lon[row], lat[row], center, n) for prm in prms]
            if any(path is None for path in paths):
                count["joint_track_reject"] += 1
                continue
            if not all(np.allclose(a, b, atol=1e-9, rtol=0.) for a, b in zip(*paths, strict=True)):
                count["track_agreement_reject"] += 1
                continue
            diagnostics = {}
            for name, displacement in zip(SHIFT_NAMES, (-.5, 0., .5), strict=True):
                traces = []
                for rec, (times, bins, phase) in zip(raw, paths, strict=True):
                    cells = bins + displacement
                    lo = np.floor(cells).astype(int)
                    w = cells - lo
                    c = ((1 - w) * rec[times, lo] + w * rec[times, lo + 1]) * np.exp(-2j * np.pi * phase)
                    traces.append(c)
                both = np.asarray(traces)
                if not (np.isfinite(both).all() and np.all(abs(both) > 0)):
                    break
                if name == "registered":
                    brightness = 10 * np.log10(np.median(abs(both)**2, axis=(1, 2)))
                diagnostics[name] = mechanism(both)
            if len(diagnostics) != len(SHIFT_NAMES):
                count["complex_samples_reject"] += 1
                continue
            observations[row] = beam, brightness, diagnostics
    count["common_all_offset_and_shifts"] = len(observations)
    return observations, dict(count), inventory["chips"]


def differences(item):
    return dict(against_reflected=item["transfer"] - item["reflected"],
                against_own=item["transfer"] - item["own"], against_nominal=item["transfer"] - item["nominal"],
                against_wrong_phase=item["transfer"] - item["wrong_phase"])


def summarize_cases(rows):
    result = {}
    for shift in SHIFT_NAMES:
        available = [d[shift] for d in rows]
        result[shift] = None if not available else {
            "count": len(available),
            "median_score": {n: float(np.median([item[n] for item in available])) for n in available[0]},
            "median_transfer_minus_control": {n: float(np.median([differences(item)[n] for item in available]))
                                               for n in differences(available[0])},
            "wins_against_reflected": sum(bool(item["transfer"] - item["reflected"] > 1e-12) for item in available),
            "losses_against_reflected": sum(bool(item["reflected"] - item["transfer"] > 1e-12) for item in available),
            "off_center_folds": int(round(4 * sum(item["off_center_fold"] for item in available))),
        }
    return result


def match_known(ship, nonship, observed, raw_score):
    if len(ship) == 0 or len(nonship) == 0:
        return []
    n = len(ship) + len(nonship)
    scores = abs(raw_score[ship, None] - raw_score[None, nonship])
    s_beam, t_beam = ([observed[i][0] for i in group] for group in (ship, nonship))
    s_power, t_power = (np.stack([observed[i][1] for i in group]) for group in (ship, nonship))
    power_gap = abs(s_power[:, None, :] - t_power[None, :, :])
    ok = (np.equal.outer(s_beam, t_beam) & (scores <= .25) & (power_gap <= 3).all(axis=2))
    cost = np.where(ok, scores / .25 + power_gap.sum(axis=2) / 3, 10 * n)
    ii, jj = linear_sum_assignment(cost)
    return [(ship[i], nonship[j]) for i, j in zip(ii, jj, strict=True) if ok[i, j]]


def compare_pairs(pairs, measured):
    report = {}
    for shift in SHIFT_NAMES:
        gaps = []
        for s, n in pairs:
            ship, nonship = (differences(measured[i][2][shift])["against_reflected"] for i in (s, n))
            gaps.append(nonship - ship)
        report[shift] = {"pairs": len(gaps), "nonship_larger": sum(bool(g > 1e-12) for g in gaps),
                         "ship_larger": sum(bool(g < -1e-12) for g in gaps),
                         "median_nonship_minus_ship": float(np.median(gaps)) if gaps else None}
    return report


def run(project, data):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / name) for name in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    initial_modules = set(sys.modules)
    path = sys.path[:]
    native = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_complete_rd_fallback/extract_native.py")))
    sys.path[:] = path
    for name in set(sys.modules) - initial_modules:
        location = getattr(sys.modules[name], "__file__", None)
        if location and any(Path(location).is_relative_to(root) for root in (PUBLIC, project)):
            del sys.modules[name]

    engine = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter/rd_filter.py")))
    cfar = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_joshi_rd_cfar_baseline/cfar.py")))

    history = runpy.run_path(str(PUBLIC / "west_facility_conditional/history.py"))["two_dates"]
    report = {}
    for day in DAYS:
        original = engine.engine.original(data, day, "full")
        high = original[original[:, 0] >= engine.CUT]
        positions = high[:, 1:].astype(int)
        measured, count, chips = read_supported(native, data, day, positions)
        graph, _, _ = cfar.attach(engine, data, project, day, "full", (original, high, None), day == DAYS[0])
        repeats = history(project, graph.positions)
        roles = {tuple(original[i, 1:]): ("repeated_nonship" if role == "explicit_nonship" and repeats[i] else role)
                 for _, role, _, i in graph.mark(high)}
        role_names = [roles[tuple(p)] for p in positions]
        groups = {name: [i for i, role in enumerate(role_names) if role == name and i in measured]
                  for name in ("tp", "explicit_nonship", "repeated_nonship")}
        ship = groups["tp"]
        repeat = groups["repeated_nonship"]
        all_nonship = sorted(groups["explicit_nonship"] + repeat)
        matched = match_known(ship, repeat, measured, high[:, 0])
        matched_all = match_known(ship, all_nonship, measured, high[:, 0])
        counts = Counter(role_names)
        report[day] = {
            "window_support": count, "paired_source_chips": chips,
            "high_role_counts": dict(sorted(counts.items())),
            "ready_roles": {
                **{name: len(ids) for name, ids in groups.items()},
                "all_explicit_nonships": len(all_nonship),
            },
            "mechanism": {
                name: summarize_cases([measured[i][2] for i in ids])
                for name, ids in {**groups, "all_explicit_nonships": all_nonship, "all_supported": list(measured)}.items()
            },
            "matched_repeat_vs_ship": compare_pairs(matched, measured),
            "matched_all_nonships_vs_ship": compare_pairs(matched_all, measured),
        }
        print(day, count, report[day]["ready_roles"], "matched repeat/all", len(matched), len(matched_all), flush=True)
    return {"protocol_sha256": sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(),
            "per_date": report, "formal_confirmation_scored": False, "per_candidate_data_saved": False}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", type=Path)
    cli.add_argument("data", type=Path)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    payload = json.dumps(run(args.project, args.data), indent=2, allow_nan=False) + "\n"
    output = HERE / "results.json"
    if args.verify:
        assert output.read_text(encoding="utf-8") == payload
        (HERE / "verification.json").write_text(json.dumps({
            "byte_exact_results_sha256": sha256(output.read_bytes()).hexdigest(),
        }, indent=2) + "\n", encoding="utf-8")
    else:
        assert not output.exists()
        output.write_text(payload, encoding="utf-8")
