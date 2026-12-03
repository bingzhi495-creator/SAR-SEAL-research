"""Test measured TOPS window selection on fixed Norway search grids."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
from scipy import ndimage
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
GROUPS = (30, 33)
KEEP = 16
METHODS = ("all", "center", "center_minus_prf", "center_plus_prf")


def read(path):
    return json.loads(path.read_bytes())


def write(path, record):
    path.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf8", newline="\n")


def guide(source, times, prf):
    _, bins, width = source.shape
    phase = np.exp(2j * np.pi * (np.arange(bins) - bins // 2) / bins)
    supports = np.array_split(np.arange(300, width - 300, 11), 4)
    x = times - times.mean()
    stats, matrices = [], []
    for columns in supports:
        row = np.empty((len(x), len(columns)), dtype="complex128")
        for i in range(len(x)):
            p = source[i][:, columns].astype(float)
            row[i] = (phase @ p) / np.maximum(p.sum(axis=0), 1.e-20)
        matrices.append(row)
    fitted = []
    for rows in (*matrices, np.column_stack(matrices[:2]), np.column_stack(matrices[2:])):
        moment = rows.mean(axis=1)
        raw = np.unwrap(np.angle(moment)) * prf / (2 * np.pi)
        slope, center = np.polyfit(x, raw, 1)
        residual = abs(raw - (slope * x + center))
        center = (center + prf / 2) % prf - prf / 2
        stats.append(dict(slope_hz_s=float(slope), midpoint_alias_hz=float(center),
                          residual_abs_p50_p90_hz=np.quantile(residual, [.5, .9]).tolist(),
                          circular_moment_p50=float(np.median(abs(moment)))))
        fitted.append(slope * x + center)
    if not all(6000 < v["slope_hz_s"] < 9000 for v in stats):
        raise ValueError("Measured spectral-center trend does not support a physical gate")
    return np.array(fitted[-2:]), stats


def lookup(power, frequency, ranges, pri):
    nframe, nfreq, nrange = power.shape
    if np.min(ranges) < 0 or np.max(ranges) >= nrange - 1:
        raise ValueError("Existing all-window support changed")
    w = np.arange(nframe)
    lower = np.floor(ranges).astype(int)
    r = ranges - lower
    bins = frequency * pri * nfreq + nfreq / 2
    left = np.floor(bins).astype(int)
    f = bins - left
    a, b = left % nfreq, (left + 1) % nfreq
    low = (1-f) * power[w, a, lower] + f * power[w, b, lower]
    high = (1-f) * power[w, a, lower+1] + f * power[w, b, lower+1]
    return (1-r) * low + r * high


def project(xyz, power, t, clock, params, orbit, centers, geometry):
    coords = xyz.reshape(-1, 3)
    out = np.empty((len(METHODS), len(coords)))
    delta = np.empty((3, len(coords)))
    pri = clock["pri_s"]
    for start in range(0, len(coords), 384):
        part = slice(start, min(start + 384, len(coords)))
        delay, frequency = geometry(coords[part], t, clock["rank_swst_s"], orbit, params["carrier_hz"])
        range_col = (delay - params["physical_range_origin_s"]) * params["fs"]
        values = lookup(power, frequency, range_col, pri)
        out[0, part] = values.mean(axis=1)
        guide_half = (range_col.mean(axis=1) < power.shape[2]/2).astype(int)
        for i, shift in enumerate((0., -1/pri, +1/pri)):
            distance = abs(frequency - centers[guide_half] - shift)
            order = np.argsort(distance, axis=1, kind="stable")[:, :KEEP]
            out[i+1, part] = np.take_along_axis(values, order, axis=1).mean(axis=1)
            delta[i, part] = np.take_along_axis(distance, order[:, :1], axis=1)[:, 0]
    fields = out.reshape(len(METHODS), *xyz.shape[:2]).mean(axis=1)
    gaps = np.quantile(delta, [.5, .95], axis=1).T.tolist()
    return fields, gaps


def map_fields(project_root, data, work):
    sys.path.insert(0, str(PUBLIC / "norway_doppler_drift"))
    from drift import config, old, original
    from projector import geometry, C
    sys.path.insert(0, str(PUBLIC / "finnish_independent_sea"))
    from blind import apply_rules, frozen_models, neural_peaks
    from search import ring_sum, score_grid
    from shapely import from_wkb
    from shapely.ops import unary_union

    anns, orbit = config()
    prior, nets, thresholds = frozen_models(project_root, data)
    nets = {"sea_background": nets["sea_background"]}
    cache = old.CACHE
    archive = data / "norway_aperture_compare"
    peaks, cuts, pieces = defaultdict(list), {}, []
    rates, details = {}, {}
    for group in GROUPS:
        power = np.load(archive / f"p128_{group}.npy", mmap_mode="r", allow_pickle=False)
        short = np.load(cache / str(group) / "power.npy", mmap_mode="r", allow_pickle=False)
        clock = read(archive / f"clock_{group}.json")
        old_clock = read(cache / str(group) / "clock.json")
        times = np.asarray(clock["centres_s"])
        assert power.shape[:2] == (81,128) and np.array_equal(times, old_clock["centres_s"][2:-2])
        centers, stats = guide(short[2:-2], times, 1/clock["pri_s"])
        packet = read(cache / str(group) / "headers.json")["attributes"]["metadata"]
        _, water, _ = original.geometry(group)
        pieces.append(from_wkb((cache / f"domain_{group}.wkb").read_bytes()))
        details[group] = {}
        specs = read(PUBLIC / "norway_rd_search" / f"grid_{group}.json")["parts"]
        suffixes = sorted(p["suffix"] for p in specs)
        for part, suffix in enumerate(suffixes):
            xml, = (x for x in anns if x.parent.name[-4:] == suffix)
            params = original.prescription(packet, xml)
            if group not in rates:
                ins = old.CACHE / (params["instrument_model"] + "_instrument.xml")
                swath, = (n for n in ET.parse(ins).iter("swathParams") if n.findtext("swath") == "IW1")
                angular = float(swath.findtext("radarParams/azimuthSteeringRate"))
                expected = 2 * params["carrier_hz"] / C * np.median(np.linalg.norm(orbit(times, 1), axis=1)) * np.deg2rad(angular)
                rates[group] = dict(aux_model=params["instrument_model"], auxiliary_steering_deg_s=angular,
                                    nominal_absolute_slope_hz_s=float(expected), empirical=stats)
            with np.load(cache / str(group) / f"sea_{suffix}.npz", allow_pickle=False) as stored:
                mask, core, focused = stored["mask"], stored["core"], stored["reference"]
                xy = np.full(mask.shape + (2,), np.nan)
                xy[mask] = stored["xy"]
            if not core.any():
                continue
            gmask, coords, _, _, _ = original.subsample(xml, water, lambda y, x: np.ones((len(y), len(x))))
            assert gmask.shape == mask.shape and np.all(gmask[mask])
            fields, gaps = project(coords[:, mask[gmask]], power, times, clock, params, orbit, centers, geometry)
            expected = np.load(archive / f"water_{group}_{suffix}.npz", allow_pickle=False)["common128"][mask]
            np.testing.assert_allclose(fields[0], expected, rtol=2e-12, atol=0)
            count = ring_sum(mask.astype("i4"))
            focused_score = score_grid(focused, mask, core, count)[core]
            details[group][suffix] = dict(core_cells=int(core.sum()), valid_cells=int(mask.sum()),
                                          nearest_frequency_gap_p50_p95_hz=dict(zip(METHODS[1:], gaps)),
                                          correlation={})
            for channel, v in zip(METHODS, fields):
                image = np.full(mask.shape, np.nan)
                image[mask] = v
                score = score_grid(image, mask, core, count)
                details[group][suffix]["correlation"][channel] = float(spearmanr(score[core], focused_score).statistic)
                f = core & (score>0) & (score==ndimage.maximum_filter(score,size=3,mode="constant",cval=-np.inf))
                key = "classical_"+channel
                peaks[key].extend((key,float(score[r,c]),group,part,int(r),int(c),*xy[r,c]) for r,c in zip(*np.nonzero(f)))
                cuts[key] = {"z4":4.}
                for key, rows in neural_peaks(image, core, xy, nets, prior, part, group, channel):
                    peaks[key].extend(rows)
                    cuts[key] = thresholds["sea_background_rd"]
            print(group, suffix, details[group][suffix]["core_cells"], flush=True)
    area = unary_union(pieces).area / 1.e6
    assert abs(area-641.604291096447)<1.e-7
    statistics, rows = apply_rules(area, peaks, cuts)
    old_lock = read(PUBLIC / "norway_doppler_drift" / "blind.json")["counts"]
    for method in ("classical", "sea_background"):
        assert statistics[f"{method}_all"] == old_lock[f"{method}_unmodified"]
    write(work / "lock.json", dict(area_km2=area, source_groups=GROUPS, windows_kept=KEEP, date="2024-03-11",
                                  protocol_sha256=sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
                                  receipt_uses_tracks=False, rates=rates, parts=details, scores=statistics,
                                  formal_confirmation_scored=False))
    return rows


def assess(project, data, work, predictions):
    sys.path[:0] = [str(PUBLIC / name) for name in ("norway_focused_cnn","north_atlantic_source_check")]
    from extended_reference import fetch
    from associate import associate

    lock = (work/"lock.json").read_bytes()
    assert not json.loads(lock)["receipt_uses_tracks"]
    ref, _, query = fetch(project, data)
    assert len(ref) == 4
    report = {}
    for name, rows in predictions.items():
        report[name] = dict(alarms=len(rows), matched={
            str(radius):len(associate(rows[:,[0,2,3]], ref, radius)[0])
            for radius in (120,200,240)
        })
    write(work / "results.json", dict(whole_sea_reference_complete=False, reference_keys=len(ref),
         reference_query=query, results=report, whole_sea_precision=None,
         whole_sea_false_alarm_rate=None, formal_confirmation_scored=False,
         lock_sha256=sha256(lock).hexdigest()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("data",type=Path)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    from tempfile import TemporaryDirectory
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(args.project)
    os.environ["SAR_RD_DATA_ROOT"] = str(args.data)
    sys.path.insert(0,str(args.project/"denmark_rd_blind_search"))
    names = ("lock.json","results.json")
    if not args.verify and any((HERE/name).exists() for name in names):
        raise FileExistsError("Preserve the existing window-gate experiment")
    with TemporaryDirectory(prefix="norway_beam_gate_",dir=args.data) as temp:
        work=Path(temp)
        predictions=map_fields(args.project,args.data,work)
        print("Regional window-gate scores locked.",flush=True)
        assess(args.project,args.data,work,predictions)
        if args.verify:
            digests = {}
            for name in names:
                payload = (work/name).read_bytes()
                if payload != (HERE/name).read_bytes():
                    raise ValueError(f"Independent execution differs in {name}")
                digests[name] = sha256(payload).hexdigest()
            write(HERE/"verification.json",dict(byte_exact=digests,formal_confirmation_scored=False))
        else:
            for name in names:
                (work/name).replace(HERE/name)


if __name__ == "__main__":
    main()
