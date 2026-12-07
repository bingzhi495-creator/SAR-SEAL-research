"""Score predeclared beam-supported 311802 raw radar windows in memory."""

from argparse import ArgumentParser
from bisect import bisect_left
from datetime import datetime, timedelta
from hashlib import sha256
from itertools import accumulate
import json
from pathlib import Path
import runpy
from zipfile import ZipFile

import numpy as np
from scipy.signal import fftconvolve

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE_PATH = ROOT / "horten_moss_311802_native_reference_contrast"
BEAM_PATH = ROOT / "horten_311802_beam_support_audit"
BASE = runpy.run_path(str(BASE_PATH / "study.py"))
NATIVE_ACCESS = runpy.run_path(str(ROOT / "horten_moss_exact_native_focus_access" / "native.py"))
P = BASE["P"]
TRANSFORM = P["NATIVE"]
C = P["C"]
FIXED_N = 32
CLOCK_LIMIT = 2**-16 + 1e-6
RANGE_MAX_BYTES = 2_500_000


def verified_receipts():
    beam = json.loads((BEAM_PATH / "results.json").read_bytes())
    raw = json.loads((ROOT / "horten_moss_exact_native_focus_access" / "matched_native_receipt.json").read_bytes())
    product, = [row for row in raw["records"] if row["product"].endswith("_0C85")]
    old = json.loads((BASE_PATH / "results.json").read_bytes())
    if product["science_sha256"] != old["raw_native"]["science_sha256"]:
        raise ValueError("Previous controlled-window public receipts disagree")
    return beam, product, old


def annotations_and_offsets(archive, product, echo, pri):
    span = NATIVE_ACCESS["SPAN"]
    member_name = product["native_member"]
    annotation_name = member_name.removesuffix(".dat") + "-annot.dat"
    with ZipFile(archive) as package:
        member = package.getinfo(member_name)
        payload_start = NATIVE_ACCESS["member_start"](archive, member)
        times, sizes, missing = span["read_annotations"](package.read(annotation_name))
    if payload_start != product["native_member_archive_offset"] or member.file_size != product["native_member_size"]:
        raise ValueError("The opened native member differs from the public reference")
    offsets = list(accumulate(sizes, initial=0))
    if offsets[-1] != member.file_size:
        raise ValueError("Annotation does not span the exact native member")
    epoch = span["EPOCH_ANNOTATION"]
    echo_first = datetime.fromisoformat(echo["first"])
    first_utc = span["microseconds"](echo_first - epoch)
    start = bisect_left(times, first_utc)
    echo_stop = datetime.fromisoformat(echo["last"])
    stop = bisect_left(times, span["microseconds"](echo_stop - epoch))
    if stop - start + 1 != 1409:
        raise ValueError("The checked echo boundaries do not contain 1,409 PRI")
    echo_clocks = [epoch + timedelta(microseconds=times[i]) for i in range(start, stop + 1)]
    if echo_clocks[0] != echo_first or echo_clocks[-1] != echo_stop:
        raise ValueError("Archive annotation does not agree with the checked echo bounds")
    if max(abs((actual - echo_first).total_seconds() - index * pri)
           for index, actual in enumerate(echo_clocks)) > CLOCK_LIMIT:
        raise ValueError("Echo index fails the documented PRI tolerance")
    return payload_start, offsets, sizes, missing, echo_clocks, start


def union_windows(start_indices):
    sections = []
    for start in sorted(set(start_indices)):
        stop = start + FIXED_N
        if sections and start <= sections[-1][1]:
            sections[-1] = (sections[-1][0], max(sections[-1][1], stop))
        else:
            sections.append((start, stop))
    return sections


def read_union(archive, lookup, start_indices):
    base, offsets, sizes, missing, _, first_echo = lookup
    sections = union_windows(start_indices)
    budget = sum(offsets[first_echo + stop] - offsets[first_echo + start] for start, stop in sections)
    if budget > RANGE_MAX_BYTES:
        raise ValueError("Planned science ranges exceed the predeclared execution cap")
    raw_by_window = {}
    digest = sha256()
    for start, stop in sections:
        left = first_echo + start
        right = first_echo + stop
        if any(missing[left:right]) or min(sizes[left:right]) <= 68:
            raise ValueError("One or more selected packets are marked missing or invalid")
        block = archive.get(base + offsets[left], offsets[right] - offsets[left])
        digest.update(block)
        for index in start_indices:
            if start <= index < stop:
                first = offsets[first_echo + index] - offsets[left]
                last = offsets[first_echo + index + FIXED_N] - offsets[left]
                raw_by_window[index] = block[first:last]
    if set(raw_by_window) != set(start_indices):
        raise ValueError("Missing one or more geometry-selected raw windows")
    scan = {"unique_range_sections": len(sections), "deduplicated_packet_count":
            sum(stop - start for start, stop in sections), "science_bytes": budget,
            "combined_ordered_public_range_sha256": digest.hexdigest()}
    return raw_by_window, scan


def decode_window(raw, annotation):
    rows, payload = TRANSFORM["envelopes"](raw)
    invariant = lambda key: TRANSFORM["invariant"](rows, key)
    if (invariant(C.SWATH_NUM_FIELD_NAME), invariant(C.SIGNAL_TYPE_FIELD_NAME),
        invariant(C.DATA_TAKE_ID_FIELD_NAME)) != (10, 0, 23356000):
        raise ValueError("A selected range is not the original datatake IW1 echo")
    if any(row[C.ERROR_FLAG_FIELD_NAME] or row[C.BAQ_MODE_FIELD_NAME] not in (12, 13, 14) for row in rows):
        raise ValueError("The selected raw window contains a corrupt or unsupported packet")
    pri_counters = [row[C.PRI_COUNT_FIELD_NAME] for row in rows]
    if not all(b - a == 1 for a, b in zip(pri_counters, pri_counters[1:])):
        raise ValueError("The derived window is not contiguous in actual packet headers")
    epoch = TRANSFORM["GPS_EPOCH"]
    tags = [epoch + timedelta(seconds=row[C.COARSE_TIME_FIELD_NAME] - 18 + row[C.FINE_TIME_FIELD_NAME])
            for row in rows]
    if max(abs((actual - annotated).total_seconds()) for actual, annotated in zip(tags, annotation, strict=True)) > 20e-6:
        raise ValueError("Actual packet time differs from the public annotation")
    pri, rank, swst = map(invariant, [C.PRI_FIELD_NAME, C.RANK_FIELD_NAME, C.SWST_FIELD_NAME])
    fs = TRANSFORM["range_dec_to_sample_rate"](invariant(C.RANGE_DEC_FIELD_NAME))
    n = round(invariant(C.TX_PULSE_LEN_FIELD_NAME) * fs)
    t = np.arange(n) / fs
    rate, tx_hz = map(invariant, [C.TX_RAMP_RATE_FIELD_NAME, C.TX_PULSE_START_FREQ_FIELD_NAME])
    chirp = np.exp(2j * np.pi * (tx_hz * t + .5 * rate * t**2)) / np.sqrt(n)
    q = invariant(C.NUM_QUADS_FIELD_NAME)
    decoder = TRANSFORM["decoder"]
    iq = np.asarray(decoder.decode_batched_fdbaq_packets(payload, q), dtype=np.complex128)
    singles = np.asarray([decoder.decode_single_fdbaq_packet(packet, q) for packet in payload])
    if iq.shape != (FIXED_N, 2*q) or not np.array_equal(iq, singles) or not np.isfinite(iq).all():
        raise ValueError("Independent numerical decoding did not confirm the measured pulses")
    compressed = fftconvolve(iq, chirp[None, ::-1].conj(), mode="valid", axes=1)
    deltas = (np.arange(FIXED_N) - FIXED_N // 2) * pri
    center = tags[FIXED_N // 2]
    dates = [center + timedelta(seconds=float(item)) for item in deltas]
    if max(abs((predicted - actual).total_seconds()) for predicted, actual in zip(dates, tags)) > CLOCK_LIMIT:
        raise ValueError("Actual packet UTC deviates from exact PRI reconstruction")
    if not np.isfinite(compressed).all():
        raise ValueError("Range compression produced nonfinite output")
    transmit_delay = rank * pri + swst
    transmit_time = P["tsec"](center) + deltas - transmit_delay
    receive_time = np.array([P["tsec"](value) for value in dates])
    pdu = transmit_delay + P["SUPPRESSION_S"]
    ipf = pdu - P["REFERENCE_REPLICA_DELAY_S"] - P["SWST_BIAS_S"]
    origins = {name: delay * C.SPEED_OF_LIGHT_MPS / 2 for name, delay in (("pdu", pdu), ("ipf_equivalent", ipf))}
    return compressed, transmit_time, receive_time, origins, C.SPEED_OF_LIGHT_MPS/(2 * fs)


def only_geometry(geometry, clocks, orbit, delay):
    starts, range_tracks = [], []
    seconds = np.array([P["tsec"](timestamp) for timestamp in clocks])

    def capture(window, resolve):
        if window.stop_pri - window.start_pri + 1 != FIXED_N:
            raise ValueError("The predeclared comparison requires the same 32 PRI budget")
        if window.support_first_pri > window.start_pri or window.stop_pri > window.support_last_pri:
            raise ValueError("Selected pulses leave the precomputed robust main lobe")
        # Use public annotation times before opening any measurement samples.
        points = np.asarray([resolve(t) for t in clocks])
        world = np.asarray(P["ECEF"].transform(points[:, 0], points[:, 1], np.zeros(len(points)))).T
        starts.append(window.start_pri)
        range_tracks.append(P["two_way"](world, seconds - delay, orbit))

    receipt = geometry["apply_to_main_beam"](capture)
    return starts, range_tracks, receipt


def measure(window, range_tracks, clocks, delay, target):
    compressed, transmit_time, receive_time, origins, spacing = window
    if receive_time[0] < clocks[0] or receive_time[-1] > clocks[-1]:
        raise ValueError("An actual window falls outside reference interpolation support")
    # Interpolate geometric slant range only. No position leaves the approved callback.
    refined_receive = transmit_time + delay
    if np.max(abs(refined_receive - receive_time)) > 1e-6:
        raise ValueError("Actual receiver and transmit clocks do not share the pinned instrument delay")
    paths = [np.interp(refined_receive, clocks, ranges) for ranges in range_tracks]
    ranges = paths[target]
    for k, other in enumerate(paths):
        if k == target:
            continue
        if any(np.min(abs((other - ranges) / spacing - offset)) <= 17 for offset in BASE["RANGE_CONTROLS"]):
            raise ValueError("Another independent reference overlaps a distance control")
    return {name: BASE["compare"](compressed, (ranges - origin) / spacing, ranges)
            for name, origin in origins.items()}


def aggregate(baseline, supported):
    summary = {}
    for name in ("pdu", "ipf_equivalent"):
        a, b = (np.asarray([window[name] for window in arm]) for arm in (baseline, supported))
        outcome = {}
        for key, col in (("same_frequency", 0), ("same_range", 1)):
            outcome[key + "_supported_min_median_max_db"] = P["describe"](b[:, col])
            outcome[key + "_matched_change_min_median_max_db"] = P["describe"](b[:, col] - a[:, col])
        got = a[:, 2].astype(bool)
        now = b[:, 2].astype(bool)
        outcome.update(tail_all_six_count=int(got.sum()), main_lobe_all_six_count=int(now.sum()),
                       newly_exceed_all_six=int(np.sum(now & ~got)), no_longer_exceed_all_six=int(np.sum(got & ~now)))
        summary[name] = outcome
    return summary


def main(output):
    BASE["verify_sign_and_periodicity"]()
    geometry = runpy.run_path(str(HERE / "geometry.py"))
    beam, product, previous = verified_receipts()
    echo = beam["packet_clock"]
    old_start = echo["checked_offsets_from_echo_start"][2]
    pri = previous["raw_native"]["pri_s"]
    archive = NATIVE_ACCESS["Archive"](product["url"], cap=5_000_000)
    lookup = annotations_and_offsets(archive, product, echo, pri)
    clock_tags = lookup[-2]
    interpolation_clocks = np.array([P["tsec"](timestamp) for timestamp in clock_tags])
    instrument = previous["raw_native"]
    delay = instrument["rank"] * pri + instrument["swst_s"]
    orbit, orbit_receipt = P["orbit"](P["ORBIT_NAMES"][0])
    starts, ranges, receipt = only_geometry(geometry, clock_tags, orbit, delay)
    if len(starts) != 3:
        raise ValueError("The supported paired cohort does not contain all three existing references")
    metadata_bytes = archive.transferred
    waves, sample_audit = read_union(archive, lookup, [*starts, old_start])
    if sha256(waves[old_start]).hexdigest() != product["science_sha256"]:
        raise ValueError("Tail window is not byte-identical to the pinned historical window")
    supported_bytes = sum(len(waves[i]) for i in set(starts))
    decoded = {i: decode_window(body, clock_tags[i:i + FIXED_N]) for i, body in waves.items()}
    tail = [measure(decoded[old_start], ranges, interpolation_clocks, delay, k) for k in range(len(starts))]
    supported = [measure(decoded[i], ranges, interpolation_clocks, delay, k) for k, i in enumerate(starts)]
    outcomes = aggregate(tail, supported)
    for name, row in outcomes.items():
        old = previous["outcomes"][name]["all_six_controls_exceeded"]
        if row["tail_all_six_count"] != old:
            raise ValueError("Prior 32-pulse tail outcome changed under annotation interpolation")
    summary = {"reference_count": len(starts), "matched_equal_pulses": FIXED_N,
               "parent_public_range_source": product["url"], "main_lobe_distinct_windows": len(set(starts)),
               "new_science_bytes_deduplicated": sample_audit["science_bytes"] - len(waves[old_start]),
               "nominal_sum_read_bytes_without_partial_overlap_dedup": supported_bytes,
               "prior_tail_waveform_byte_identity_verified": True, "all_packet_annotations_checked": True,
               "metadata_bytes_for_selected_archive": metadata_bytes, "science_reads": sample_audit,
               "paired_outcomes": outcomes, "geometry_receipt": receipt, "orbit_receipt": orbit_receipt,
               "native_projection_protocol_sha256": sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
               "individual_positions_or_apertures_written": 0, "independent_scored_maritime_area_km2": 0}
    body = (json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    output.write_bytes(body)
    print(json.dumps({"sha256": sha256(body).hexdigest(), "summary": summary["paired_outcomes"],
                      "new_bytes": summary["new_science_bytes_deduplicated"], "read_plan": sample_audit}))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results.json")
    args = parser.parse_args()
    main(args.output)
