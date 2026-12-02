"""Read bounded ordinary July samples and export aggregate identity comparisons."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
from scipy.spatial import cKDTree

from analysis_july import ARMS, cv_report, matched_report

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_crosspol_second_mode"))
from read_and_test import ReadBound, interpolation, source
from ranks import arms
from west_object_identity_factorization.inputs import product_truth, sphere

DAY = "20200724"
BYTE_LIMIT = 7 << 30
SEED = 20261203


def features(vv, vh, seed):
    power = np.asarray([np.vdot(x, x).real for x in (vv, vh)])
    if not np.isfinite(power).all() or np.any(power <= 0):
        raise ValueError("Both channels must provide finite positive powers")
    stats = arms(vv, vh, seed)
    value = [np.mean([half["tested_first_real"] for half in stats[arm]]) for arm in ARMS]
    return 10 * np.log10(power), value


def samples(raw, interpolation_map):
    times, left, weight, _ = interpolation_map
    return (1. - weight) * raw[times, left] + weight * raw[times, left + 1]


def known_admitted(data, project, calls):
    # Existing student.labelled rule for known objects, without building weak backgrounds.
    grid, truth, roles, admitted = product_truth(data, project, DAY)
    distance, nearby = cKDTree(truth).query(sphere(calls, grid), k=2)
    unique = (distance[:, 0] <= 200) & (distance[:, 1] > 200)
    by_reference = {}
    for row in np.flatnonzero(unique):
        ref = nearby[row, 0]
        if admitted[ref] and roles[ref] > 0:
            by_reference.setdefault(ref, row)
    return (np.asarray(list(by_reference.values()), dtype=int),
            roles[np.asarray(list(by_reference), dtype=int)])


def header(stream):
    revision = np.lib.format.read_magic(stream)
    if revision == (1, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
    elif revision == (2, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
    else:
        raise ValueError("Unsupported source NPY header")
    if fortran or dtype != np.complex64 or len(shape) != 2 or shape[1] != 512 or shape[0] <= 0:
        raise ValueError("Unexpected ordinary native source array")
    return shape


def read(data, project, view, tree, api, needed):
    with source.load(data / "native_rd_chart_rerank/derived" / f"{DAY}_chart.npz") as roster:
        charts = set(roster["ids"].astype(int))
    chunk, snapshot, zstandard = api[-3:]
    intake = source.ordinary(project / "intake_local/range_cache/train/range_compressed_rescaled")
    size = int(source.ordinary(intake / "length.txt").read_text())
    for i in range((size + chunk - 1) // chunk):
        source.ordinary(intake / f"{i:05d}.bin")
    archive = snapshot(intake)
    if archive.limit != archive.total:
        raise ValueError("Missing part of ordinary publisher archive")
    bounded = ReadBound(archive, BYTE_LIMIT)
    cache = source.ordinary(project / "intake_local/full_training/train")
    selected = {}
    pending = defaultdict(dict)
    receipt = Counter()
    cached_geometry = {}
    seen = set()
    maximum_slant_delta = 0.
    try:
        with zstandard.ZstdDecompressor().stream_reader(bounded, closefd=False) as unpacked, \
                tarfile.open(fileobj=unpacked, mode="r|", bufsize=2**20) as tar:
            for member in tar:
                name = Path(member.name).name
                match = source.MEMBER.fullmatch(name)
                if match is None or match[3] != DAY or int(match[5]) not in charts:
                    continue
                chart, swath, polarization = int(match[5]), match[4], match[2]
                key = (chart, polarization)
                if key in seen or not member.isfile() or not 0 < member.size < 16_000_000:
                    raise ValueError("Unexpected archive member")
                seen.add(key)
                vh_file = cache / name.replace("-vv-", "-vh-", 1)
                has_local_vh = vh_file.is_file()
                if polarization == "vh" and has_local_vh:
                    continue
                stream = tar.extractfile(member)
                with stream:
                    try:
                        shape = header(stream)
                    except ValueError as error:
                        if archive.offset == bounded.limit and bounded.limit < size:
                            raise EOFError("Byte limit reached while reading an NPY header") from error
                        raise
                    if chart not in cached_geometry:
                        geometry = source.crop_geometry(project, view, tree, chart, swath, shape[0], api)
                        n, _, radars, indexes, coordinate, _, measured, nominal, _ = geometry
                        receipt["charts_checked"] += 1
                        admit = {}
                        for i, idx in enumerate(indexes):
                            if idx in needed and idx not in selected and measured[i, 1] and nominal[i, 1]:
                                weights = interpolation(radars, coordinate[i], n, api[7])
                                if weights is not None:
                                    admit[idx] = weights
                        cached_geometry[chart] = shape, admit
                        receipt["charts_with_candidate"] += bool(admit)
                    prior_shape, admit = cached_geometry[chart]
                    assert prior_shape == shape
                    if not (set(admit) - set(selected)):
                        continue
                    raw_bytes = stream.read()
                    if len(raw_bytes) != np.prod(shape) * np.dtype(np.complex64).itemsize:
                        raise EOFError("Incomplete public NPY payload")
                    raw = np.frombuffer(raw_bytes, dtype=np.complex64).reshape(shape)
                    receipt["native_members_read"] += 1
                local = np.load(source.ordinary(vh_file), mmap_mode="r", allow_pickle=False) if has_local_vh else None
                if local is not None:
                    assert local.shape == raw.shape and local.dtype == np.complex64
                    receipt["ordinary_vh_copies_read"] += 1
                for idx, weights in admit.items():
                    if idx in selected:
                        continue
                    pair = pending[chart, idx]
                    pair[polarization] = samples(raw, weights)
                    if local is not None:
                        pair["vh"] = samples(local, weights)
                    if len(pair) < 2:
                        continue
                    a, b = pair["vv"], pair["vh"]
                    del pending[chart, idx]
                    if not all(np.isfinite(z).all() and np.linalg.norm(z) > 0 for z in (a, b)):
                        receipt["insufficient_native_samples"] += 1
                        continue
                    maximum_slant_delta = max(maximum_slant_delta, weights[-1])
                    power, value = features(a, b, SEED + chart + int(idx))
                    selected[idx] = (swath, power, value)
                if set(selected) == needed:
                    break
    except (EOFError, tarfile.ReadError, zstandard.ZstdError):
        if archive.offset != bounded.limit or bounded.limit == size:
            raise
    return selected, dict(receipt, archive_byte_limit=BYTE_LIMIT,
                          archive_bytes_consumed=archive.offset, archive_bytes_available=size,
                          maximum_paired_slant_disagreement_bins=maximum_slant_delta,
                          external_data_transferred_bytes=0)


def evaluate(data, project):
    api = source.bind(project)
    view, tree = source.prepare(data, project, DAY, api)
    calls = view.calls["train"]
    rows, role = known_admitted(data, project, calls)
    indices = view.inverse[rows]
    assert len(np.unique(indices)) == len(rows)
    results, receipt = read(data, project, view, tree, api, set(indices))
    keep = np.array([idx in results for idx in indices])
    names = ("explicit_nonship", "ship")
    count = lambda cs: {name: int((cs == i).sum()) for i, name in enumerate(names, start=1)}
    details = {**receipt, "known_roles": count(role), "measured_roles": count(role[keep])}
    if not keep.any():
        return dict(day=DAY, evidence=details, matched=None, cross_validation=None,
                    late_and_formal_identity_scored=False)
    part = calls[rows[keep]]
    swath, power, value = zip(*(results[idx] for idx in indices[keep]), strict=True)
    swath, power, value = np.asarray(swath), np.asarray(power), np.asarray(value)
    block = np.unique(part[:, 1:].astype(int) // 512, axis=0, return_inverse=True)[1]
    covariates = np.column_stack((part[:, 0], power))
    return dict(
        day=DAY, evidence=details, measured_role_by_swath={
            iw: count(role[keep][swath == iw]) for iw in np.unique(swath)},
        matched=matched_report(role[keep], swath, covariates, value),
        cross_validation=cv_report(role[keep], swath, covariates, value, block),
        late_and_formal_identity_scored=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "results.json")
    args = parser.parse_args()
    result = evaluate(args.data, args.project)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
