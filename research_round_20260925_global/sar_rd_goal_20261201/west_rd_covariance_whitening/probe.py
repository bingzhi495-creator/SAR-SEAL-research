"""Pilot ACE readout on a fixed July RD candidate prefix in ordinary complex archives."""
import argparse
from collections import Counter, defaultdict
from io import BytesIO
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from whitening import SHRINK, ace

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC))
from west_native_window_transfer import extract as source

DAY = "20200724"
PULSES = 64
BLOCK = 8
OFFSETS = np.r_[0, np.arange(-36, -7, 2), np.arange(8, 37, 2)]
METHODS = ("actual", "rotated", "iid")
SCOPE = "full"


def readouts(raw, prm, coordinate, phase_coordinates):
    window = coordinate[0].astype(int) + np.arange(-PULSES // 2, PULSES // 2)
    row, col = coordinate[1:]
    slant, _, _ = phase_coordinates(prm, window, row, col)
    bins = slant[:, None] + OFFSETS[None, :]
    lc = np.floor(bins).astype(int)
    if (window[0] < 0 or window[-1] >= len(raw) or not np.all((lc >= 0) & (lc < 511))):
        return None
    fraction = bins - lc
    signal = (1 - fraction) * raw[window[:, None], lc] + fraction * raw[window[:, None], lc + 1]
    offset = window - window.mean()
    _, frequency, slope = phase_coordinates(prm, window.mean(), row, col)
    demod = signal * np.exp(-2j * np.pi * (frequency * offset + .5 * slope * offset ** 2))[:, None]
    vectors = demod.T.reshape(len(OFFSETS), PULSES // BLOCK, BLOCK).sum(axis=2) / np.sqrt(BLOCK)
    if not np.all(np.linalg.norm(vectors, axis=1) > 0):
        return None
    return ace(vectors[0], vectors[1:])


def verify_offsets():
    assert OFFSETS[0] == 0 and len(OFFSETS) == 31 and np.min(abs(OFFSETS[1:])) == 8
    assert len(np.unique(OFFSETS)) == len(OFFSETS) and PULSES == 8 * BLOCK


def extraction(data, project, limit, pause_mib):
    api = source.bind(project)
    view, tree = source.prepare(data, project, DAY, api)
    start = len(view.calls["train"])
    calls = view.calls[SCOPE][:limit]
    subset = view.inverse[start:start + len(calls)]
    chosen = set(subset)
    with source.load(data / "native_rd_chart_rerank/derived" / f"{DAY}_chart.npz") as roster:
        charts = set(roster["ids"].astype(int))
    chunk, snapshot, zstandard = api[-3:]
    archive_dir = source.ordinary(project / "intake_local/range_cache/train/range_compressed_rescaled")
    total = int(source.ordinary(archive_dir / "length.txt").read_text())
    for i in range((total + chunk - 1) // chunk):
        source.ordinary(archive_dir / f"{i:05d}.bin")
    public = snapshot(archive_dir)
    assert public.total == public.limit
    cap = min(public.limit, pause_mib << 20)
    geometries, processed, records = {}, set(), defaultdict(dict)
    sizes = Counter()
    with zstandard.ZstdDecompressor().stream_reader(public, closefd=False) as unpacked, \
            tarfile.open(fileobj=unpacked, mode="r|", bufsize=2**20) as members:
        for part in members:
            if public.offset > cap:
                break
            match = source.MEMBER.fullmatch(Path(part.name).name)
            if match is None or match[3] != DAY or int(match[5]) not in charts:
                continue
            polarization, swath, chart = match[2], match[4], int(match[5])
            key = chart, polarization
            if key in processed or not part.isfile() or not 0 < part.size < 16_000_000:
                raise ValueError("Unexpected chart archive member")
            processed.add(key)
            if chart in geometries and not geometries[chart][2]:
                continue
            raw = np.load(BytesIO(members.extractfile(part).read()), allow_pickle=False)
            assert raw.dtype == np.complex64 and raw.ndim == 2 and raw.shape[1] == 512 and np.isfinite(raw).all()
            if chart not in geometries:
                n, _, radars, ids, coords, margins, measured, nominal, _ = source.crop_geometry(
                    project, view, tree, chart, swath, len(raw), api)
                candidates = {site: (coord, float(margin))
                              for i, (site, coord, margin) in enumerate(zip(ids, coords, margins, strict=True))
                              if site in chosen and measured[i, 0] and nominal[i, 0]}
                geometries[chart] = (n, radars, candidates)
                sizes["charts_checked"] += 1
                sizes["charts_with_nominal_support"] += bool(candidates)
            n, radars, candidates = geometries[chart]
            assert len(raw) == n
            radar = radars[source.POLARIZATIONS.index(polarization)]
            for site, (coordinate, margin) in candidates.items():
                scores = readouts(raw, radar, coordinate, api[7])
                if scores is not None:
                    records[site, chart][polarization] = (margin, scores)
            sizes[f"{polarization}_members_decoded"] += 1
            if len(processed) % 100 == 0:
                print(f"Compared ordinary archive members: {len(processed)}", flush=True)

            if len(processed) == 2 * len(charts):
                break
    shared = {}
    for (site, chart), pair in records.items():
        if set(pair) != set(source.POLARIZATIONS):
            continue
        margin = min(item[0] for item in pair.values())
        current = (margin, -chart, pair)
        if site not in shared or current[:2] > shared[site][:2]:
            shared[site] = current
    summary = dict(original_prefix=len(calls), common_dual_polarized=len(shared), chart_members_seen=len(processed),
                   archived_bytes_scanned=public.offset, archive_bytes_available=public.limit,
                   processed_all_registered_members=len(processed) == 2 * len(charts), chart_support=dict(sizes))
    return calls, subset, {i: shared[int(site)][2] for i, site in enumerate(subset) if site in shared}, summary


def pair_statistics(pairs, scores):
    result = {}
    for name in METHODS:
        margin = np.array([scores[p][name] - scores[n][name] for p, n in pairs], dtype=float)
        result[name] = dict(pairs=len(margin), wins=int((margin > 1e-9).sum()),
                            losses=int((margin < -1e-9).sum()), ties=int((abs(margin) <= 1e-9).sum()),
                            median_ship_minus_nonship=float(np.median(margin)) if len(margin) else None)
    return result


def audit_role_alignment(data, project, calls, observed):
    from early_reference import references

    truth, grid = references(project, data, DAY)
    xyz = grid(calls[:, 1], calls[:, 2])
    nearest = cKDTree(np.array([s[1] for s in truth])).query_ball_point(xyz, 200.)
    eligible = {}
    roles = Counter()
    for row, choices in enumerate(nearest):
        if row not in observed:
            continue
        if len(choices) != 1:
            roles["none_or_conflicted"] += 1
            continue
        ship = truth[choices[0]][0]
        roles[ship] += 1
        if ship in ("ship", "nonship"):
            eligible.setdefault(choices[0], row)
    pos, neg = ([row for event, row in eligible.items() if truth[event][0] == category]
                for category in ("ship", "nonship"))
    delta = abs(calls[pos, None, 0] - calls[None, neg, 0])
    selected = delta <= .15
    p, q = linear_sum_assignment(np.where(selected, delta, 1000.))
    pairs = [(pos[i], neg[j]) for i, j in zip(p, q, strict=True) if selected[i, j]]
    measured = {}
    for polarization in source.POLARIZATIONS:
        measured[polarization] = {i: per_pol[polarization][1] for i, per_pol in observed.items()}
    measured["mean_two_channels"] = {i: {method: float(np.mean([per_pol[k][1][method]
                                                                for k in source.POLARIZATIONS]))
                                         for method in METHODS} for i, per_pol in observed.items()}
    return dict(roles_all_common_support=dict(roles), unique_known_ship=len(pos), unique_known_nonship=len(neg),
                pairs=len(pairs), modal_original_score_gap=float(np.median([abs(calls[p, 0] - calls[n, 0])
                                                       for p, n in pairs])) if pairs else None,
                paired={name: pair_statistics(pairs, values) for name, values in measured.items()})


def run(data, project, rank, max_mib, output):
    verify_offsets()
    calls, _, observed, receipt = extraction(data, project, rank, max_mib)
    comparisons = audit_role_alignment(data, project, calls, observed)
    record = dict(day=DAY, scope=SCOPE, shrink=SHRINK, true_window_pulses=PULSES,
                  pulse_group=BLOCK, native_range_offsets=OFFSETS.tolist(), unchanged_original_candidates=True,
                  raw_extraction_before_reference_roles=True, formal_confirmation_scored=False,
                  receipt=receipt, comparison=comparisons)
    output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(receipt, comparisons, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("--rank-prefix", type=int, default=96)
    parser.add_argument("--max-mib", type=int, default=10000)
    parser.add_argument("--output", type=Path, default=HERE / "results.json")
    args = parser.parse_args()
    if min(args.rank_prefix, args.max_mib) <= 0:
        parser.error("Positive bounds are required")
    run(args.data, args.project, args.rank_prefix, args.max_mib, args.output)
