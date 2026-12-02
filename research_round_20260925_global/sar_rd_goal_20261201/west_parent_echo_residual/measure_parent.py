"""Bounded label-free physical replay from ordinary published range-compressed chips."""
import argparse
from collections import Counter, defaultdict
from io import BytesIO
import json
from pathlib import Path
import sys
import tarfile

import numpy as np

from parent_model import METRICS, point_atom, validate_hypotheses

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from west_native_window_transfer import extract as source

PULSES = 128
COL_RADIUS = 12
PARENTS = tuple((r, c) for r in (-6, -3, 3, 6) for c in (-8, -4, 4, 8))


def build_atom(columns, times, radar, row, col, trace):
    slant, _, _ = trace(radar, times, row, col)
    offset = times - times.mean()
    _, frequency, rate = trace(radar, times.mean(), row, col)
    cycles = offset * frequency + .5 * rate * offset ** 2
    return point_atom(columns, slant, cycles), slant


def qualifies(site, radars, n):
    center, row, col = site
    t = int(center) + np.arange(-PULSES // 2, PULSES // 2)
    cols = int(np.rint(col)) + np.arange(-COL_RADIUS, COL_RADIUS + 1)
    if t[0] < 0 or t[-1] >= n or cols[0] < 0 or cols[-1] >= 512:
        return False
    for radar in radars:
        geo = radar[0]
        for dr, dc in ((0, 0), *PARENTS):
            r, c = row + dr, col + dc
            if not (0 <= r <= 511 and 0 <= c <= 511):
                return False
            mid = geo.pulse(r)
            if not geo.valid(mid, c) or max(abs(t[0] - mid), abs(t[-1] - mid)) > geo.aperture / 2:
                return False
    return True


def observe(raw, radar, site, trace):
    center, row, col = site
    t = int(center) + np.arange(-PULSES // 2, PULSES // 2)
    columns = int(np.rint(col)) + np.arange(-COL_RADIUS, COL_RADIUS + 1)
    y = raw[t[:, None], columns[None, :]]
    center_atom, slant = build_atom(columns, t, radar, row, col, trace)
    distance = np.abs(columns[None, :] - slant[:, None])
    if not np.all((distance <= 1.5).any(axis=1) & (distance >= 2.5).any(axis=1)):
        return None
    parents = np.asarray([build_atom(columns, t, radar, row + dr, col + dc, trace)[0] for dr, dc in PARENTS])
    reflection = [PARENTS.index((-dr, dc)) for dr, dc in PARENTS]
    return validate_hypotheses(y, center_atom, parents, parents[reflection], distance >= 2.5, distance <= 1.5)


def report(pairs):
    ready = [values for polar in pairs.values() if set(polar) == set(source.POLARIZATIONS)
             for values in (polar,)]
    summaries = {}
    for pol in source.POLARIZATIONS:
        reports = [x[pol] for x in ready]
        fields = {}
        for metric in METRICS:
            real = np.asarray([r[f"real_{metric}"] for r in reports]).reshape((-1, 2))
            mirror = np.asarray([r[f"mirror_{metric}"] for r in reports]).reshape((-1, 2))
            finite = np.isfinite(real) & np.isfinite(mirror)
            diff = real - mirror
            fields[metric] = dict(pairs=int(finite.sum()), median_real=float(np.median(real[finite])) if finite.any() else None,
                                  median_mirror=float(np.median(mirror[finite])) if finite.any() else None,
                                  median_real_minus_mirror=float(np.median(diff[finite])) if finite.any() else None,
                                  real_lower=int(np.count_nonzero(finite & (diff < 0))))
        summaries[pol] = fields
    return len(ready), summaries


def run(data, project, day, shortlist, stop_after, cap_mib, output):
    api = source.bind(project)
    view, tree = source.prepare(data, project, day, api)
    train_rows = len(view.calls["train"]) if day == source.DAYS[0] else 0
    full = view.calls["full"]
    sample = min(len(full), shortlist)
    chosen = set(view.inverse[train_rows:train_rows + sample])
    with source.load(data / "native_rd_chart_rerank/derived" / f"{day}_chart.npz") as roster:
        charts = set(roster["ids"].astype(int))
    chunk, snapshot, zstandard = api[-3:]
    root = source.ordinary(project / "intake_local/range_cache/train/range_compressed_rescaled")
    expected_size = int(source.ordinary(root / "length.txt").read_text())
    for i in range((expected_size + chunk - 1) // chunk):
        source.ordinary(root / f"{i:05d}.bin")
    published = snapshot(root)
    assert published.total == published.limit
    counts = Counter()
    geometries, seen, predictions = {}, set(), defaultdict(dict)
    cap = min(published.limit, cap_mib << 20)
    with zstandard.ZstdDecompressor().stream_reader(published, closefd=False) as unpacked, \
            tarfile.open(fileobj=unpacked, mode="r|", bufsize=2**20) as archive:
        for member in archive:
            if published.offset > cap:
                break
            match = source.MEMBER.fullmatch(Path(member.name).name)
            if match is None or match[3] != day or int(match[5]) not in charts:
                continue
            pol, swath, chart = match[2], match[4], int(match[5])
            if (chart, pol) in seen or not member.isfile() or not 0 < member.size < 16_000_000:
                raise ValueError("Unexpected ordinary archive member")
            seen.add((chart, pol))
            raw = np.load(BytesIO(archive.extractfile(member).read()), allow_pickle=False)
            assert raw.dtype == np.complex64 and raw.ndim == 2 and raw.shape[1] == 512 and np.isfinite(raw).all()
            if chart not in geometries:
                n, _, radars, ids, coords, _, measured, nominal, _ = source.crop_geometry(
                    project, view, tree, chart, swath, len(raw), api)
                candidates = {}
                for i, (site, coordinate) in enumerate(zip(ids, coords, strict=True)):
                    if site in chosen and measured[i, 1] and nominal[i, 1]:
                        if qualifies(coordinate, radars, n):
                            candidates[site] = coordinate
                counts["charts_checked"] += 1
                counts["charts_with_an_admitted_site"] += bool(candidates)
                geometries[chart] = (n, radars, candidates)
            n, radars, candidates = geometries[chart]
            assert len(raw) == n
            radar = radars[source.POLARIZATIONS.index(pol)]
            for site, coordinate in candidates.items():
                result = observe(raw, radar, coordinate, api[7])
                if result is not None:
                    predictions[site, chart][pol] = result
            paired = {site for (site, chart), v in predictions.items() if len(v) == 2}
            if len(paired) >= min(sample, stop_after):
                break
    # Retain one paired chart per candidate within the scanned archive prefix.
    by_site = {}
    for (site, chart), result in sorted(predictions.items()):
        if len(result) == 2:
            by_site.setdefault(site, result)
    count, measures = report(by_site)
    output.write_text(json.dumps(dict(day=day, rank_prefix=sample, pair_stop=stop_after,
                                      partial_archive_prefix=True, compressed_bytes_scanned=published.offset,
                                      archive_bytes_available=published.limit, archive_members=len(seen),
                                      selection=dict(counts), paired_candidates=count, pulse_count=PULSES,
                                      parent_offsets_native=PARENTS, label_read=False,
                                      formal_confirmation_scored=False, measures=measures),
                                 indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(day, "paired", count, "of", sample, "archive bytes visited", published.offset, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("day", choices=source.DAYS)
    parser.add_argument("--shortlist", type=int, default=24)
    parser.add_argument("--stop-after", type=int, default=10)
    parser.add_argument("--max-mib", type=int, default=3072)
    parser.add_argument("--output", type=Path, default=HERE / "measurement.json")
    args = parser.parse_args()
    if min(args.shortlist, args.stop_after, args.max_mib) <= 0:
        parser.error("Positive shortlist, paired count and archive cap are required")
    run(args.data, args.project, args.day, args.shortlist, args.stop_after, args.max_mib, args.output)
