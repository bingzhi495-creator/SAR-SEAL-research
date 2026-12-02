"""Measure second-mode transfer from a bounded ordinary public archive prefix."""

import argparse
from collections import Counter, defaultdict
from io import BytesIO
import json
from pathlib import Path
import sys
import tarfile

import numpy as np

from ranks import arms

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from west_native_window_transfer import extract as source

DATES = ("20200824", "20200910")
RANK_LIMIT = 24
PAIR_LIMIT = 8
BYTE_LIMIT = 8 << 30
PULSES = 128
OFFSETS = np.arange(-4, 5)
SEED = 20261203


class ReadBound:
    def __init__(self, archive, cap):
        self.archive = archive
        self.limit = min(cap, archive.limit)

    def read(self, n):
        remaining = self.limit - self.archive.offset
        return self.archive.read(min(n, remaining)) if remaining > 0 else b""


def interpolation(radars, coordinate, pulse_count, trace):
    center, row, col = coordinate
    t = int(center) + np.arange(-PULSES // 2, PULSES // 2)
    if t[0] < 0 or t[-1] >= pulse_count:
        return None
    tracks = []
    for prm in radars:
        geo = prm[0]
        pulse = geo.pulse(row)
        if not np.all(geo.valid(pulse, col + OFFSETS)):
            return None
        if max(abs(t[0] - pulse), abs(t[-1] - pulse)) > geo.aperture / 2:
            return None
        slant, _, _ = trace(prm, t, row, col)
        bins = slant[:, None] + OFFSETS
        if not np.all((bins >= 0) & (bins < 511)):
            return None
        tracks.append(bins)
    delta = float(np.max(np.abs(tracks[0] - tracks[1])))
    if delta > 1.e-7:
        raise ValueError("Unmatched VV and VH distance sample coordinates")
    left = np.floor(tracks[0]).astype(int)
    return t[:, None], left, tracks[0] - left, delta


def summarise(pairs):
    if not pairs:
        return {}
    arms_by_candidate = list(pairs.values())
    summaries = {}
    for arm, first in arms_by_candidate[0].items():
        summaries[arm] = {}
        for key in first[0]:
            per_pair = [tuple(halves[key] for halves in pair[arm]) for pair in arms_by_candidate]
            per_pair = np.asarray(per_pair)
            per_site = per_pair.mean(axis=1)
            actual = np.asarray([tuple(halves[key] for halves in pair["actual"])
                                 for pair in arms_by_candidate]).mean(axis=1)
            summaries[arm][key] = dict(
                median=float(np.median(per_site)), positive_candidates=int((per_site > 0).sum()),
                both_directions_positive=int((per_pair > 0).all(axis=1).sum()),
                actual_minus_arm_median=float(np.median(actual - per_site)),
                actual_higher=int((actual > per_site).sum()),
            )
    return summaries


def run(data, project):
    api = source.bind(project)
    views, indexes, chart_day, chosen = {}, {}, {}, {}
    for day in DATES:
        views[day], indexes[day] = source.prepare(data, project, day, api)
        assert next(iter(views[day].calls)) == "full"
        chosen[day] = set(views[day].inverse[:RANK_LIMIT])
        with source.load(data / "native_rd_chart_rerank/derived" / f"{day}_chart.npz") as roster:
            for chart in roster["ids"].astype(int):
                if chart in chart_day:
                    raise ValueError("Chart must belong to exactly one development day")
                chart_day[chart] = day
    chunk, snapshot, zstandard = api[-3:]
    intake = source.ordinary(project / "intake_local/range_cache/train/range_compressed_rescaled")
    asset_bytes = int(source.ordinary(intake / "length.txt").read_text())
    for i in range((asset_bytes + chunk - 1) // chunk):
        source.ordinary(intake / f"{i:05d}.bin")
    archive = snapshot(intake)
    if archive.limit != archive.total:
        raise ValueError("Local publisher archive did not pass ordinary-copy size verification")
    capped = ReadBound(archive, BYTE_LIMIT)
    chart_positions, partial, seen = {}, defaultdict(dict), set()
    count = {day: Counter() for day in DATES}
    paired = {day: {} for day in DATES}
    max_diff = 0.
    try:
        with zstandard.ZstdDecompressor().stream_reader(capped, closefd=False) as unpacked, \
                tarfile.open(fileobj=unpacked, mode="r|", bufsize=2**20) as tar:
            for member in tar:
                match = source.MEMBER.fullmatch(Path(member.name).name)
                if match is None:
                    continue
                polar, day, swath, chart = match[2], match[3], match[4], int(match[5])
                if chart_day.get(chart) != day or len(paired[day]) >= PAIR_LIMIT:
                    continue
                key = (chart, polar)
                if key in seen or not member.isfile() or not 0 < member.size < 16_000_000:
                    raise ValueError("Unexpected source member")
                seen.add(key)
                count[day]["members"] += 1
                payload = tar.extractfile(member)
                with payload:
                    raw = np.load(BytesIO(payload.read()), allow_pickle=False)
                assert raw.dtype == np.complex64 and raw.ndim == 2 and raw.shape[1] == 512
                if chart not in chart_positions:
                    geo = source.crop_geometry(project, views[day], indexes[day],
                                               chart, swath, len(raw), api)
                    n, _, radars, ids, coordinates, _, measured, nominal, _ = geo
                    positions = {}
                    for i, idx in enumerate(ids):
                        if idx in chosen[day] and measured[i, 1] and nominal[i, 1]:
                            sample = interpolation(radars, coordinates[i], n, api[7])
                            if sample is not None:
                                positions[idx] = sample
                    chart_positions[chart] = n, positions
                    count[day]["charts_checked"] += 1
                    count[day]["charts_with_an_admitted_site"] += bool(positions)
                n, positions = chart_positions[chart]
                assert len(raw) == n
                for idx, (times, left, weight, delta) in positions.items():
                    if idx in paired[day]:
                        continue
                    samples = (1. - weight) * raw[times, left] + weight * raw[times, left + 1]
                    if not np.all(np.isfinite(samples)) or np.linalg.norm(samples) <= 0:
                        count[day]["invalid_complex_input"] += 1
                        continue
                    max_diff = max(max_diff, delta)
                    half_pair = partial[chart, idx]
                    half_pair[polar] = samples
                    if len(half_pair) == 2:
                        metrics = arms(half_pair["vv"], half_pair["vh"], SEED + chart)
                        paired[day][idx] = metrics
                        del partial[chart, idx]
                        if len(paired[day]) >= PAIR_LIMIT:
                            break
                if all(len(paired[date]) >= PAIR_LIMIT for date in DATES):
                    break
    except (EOFError, tarfile.ReadError, zstandard.ZstdError):
        if archive.offset != capped.limit or capped.limit == asset_bytes:
            raise
    assert archive.offset <= capped.limit
    return dict(
        shortlist_each_day=RANK_LIMIT, pair_limit_each_day=PAIR_LIMIT, pulse_count=PULSES,
        relative_native_range_offsets=OFFSETS.tolist(), archive_byte_limit=BYTE_LIMIT,
        archive_bytes_visited=archive.offset, archive_bytes_available=asset_bytes,
        maximum_paired_slant_disagreement_bins=max_diff,
        external_data_transferred_bytes=0, reference_identity_read=False,
        formal_confirmation_scored=False,
        by_day={day: dict(pairs=len(rows), selection=dict(count[day]),
                         measures=summarise(rows)) for day, rows in paired.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "measurement.json")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.data, args.project), indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
