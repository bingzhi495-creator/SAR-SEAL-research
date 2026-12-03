"""Run five fixed, disjoint measured 64-pulse windows on one public group."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from read_central64 import ASSETS, BASE, DATE, GEOMETRY, GROUP, HERE, START, central_headers
from read_central64 import chunk_indices, get, listing_sizes, utc, waveform
from signal_math import chirp, doppler, matched, verify

STARTS = (160, 416, START, 930, 1186)
CAP = 36 << 20


def run(central_file, scratch, central_receipt, previous_retry_bytes):
    metadata = json.loads((GEOMETRY / "timing_20241026_public_crosscheck.json").read_bytes())
    inventory = json.loads((GEOMETRY / "echo_inventory.json").read_bytes())["days"][DATE]
    item = next(x for x in inventory["groups"] if x["index"] == GROUP)
    first_pri = metadata["groups"][0]["first_last_pri_count"][0]
    path = ASSETS[DATE] + f"/burst_{GROUP}"
    echo_path = path + "/echo"
    header, _ = get(BASE + echo_path + "/zarr.json")
    echo = json.loads(header)
    listed, listing_bytes = listing_sizes(echo_path)
    needed = {n: chunk_indices(echo, n, n + 64) for n in STARTS}
    all_keys = sum(needed.values(), ())
    assert len(set(all_keys)) == len(all_keys) == 80
    waveform_budget = sum(listed[key] for key in all_keys)
    cumulative = waveform_budget + previous_retry_bytes
    if cumulative > CAP:
        raise ValueError("Public waveforms would exceed the cumulative 36 MiB ceiling")
    original = json.loads(central_receipt.read_bytes())
    original_bytes = original["received_bytes"]["clean_echo"]
    assert original_bytes == sum(listed[key] for key in needed[START])
    with np.load(central_file, allow_pickle=False) as z:
        base = {k: z[k] for k in z.files}
    assert base["raw_group"] == GROUP and base["pulse_rows"].tolist() == list(range(START, START + 64))
    assert base["rc"].shape == tuple(original["observation"]["rc_shape"])
    report, rc, unix, offsets, epochs = [], [], [], [], []
    for start in STARTS:
        if start == START:
            rc.append(base["rc"])
            unix.append(base["pulse_utc_s"])
            offsets.append(base["pulse_utc_offset_s"])
            epochs.append(base["pulse_utc_origin_s"])
            report.append(dict(start=START, first_utc=original["first_utc"], last_utc=original["last_utc"],
                               clean_echo_bytes=original_bytes, metadata_packet_bytes=0,
                               reused_central_rc=True, direct_validation=original["direct_validation"]))
            continue
        packets, epoch, offset, read_bytes, _ = central_headers(BASE + path + "/zarr.json",
                                                                first_pri, start, start + 64)
        p = packets[0]
        fs_hz, ref = chirp(p)
        for key, got in (("fs_hz", fs_hz), ("rank", p["rank"]), ("pri", p["pri"]), ("swst", p["swst"]),
                         ("chirp_length_samples", len(ref))):
            if base[key] != got:
                raise ValueError(f"Fixed across-window parameter {key} does not match")
        raw, transferred, _, _ = waveform(echo_path, echo, item, start, start + 64, listed=listed)
        compressed = matched(raw, ref)
        taper = base["hann_unit_norm"]
        validated = verify(raw, ref, compressed, taper, doppler(compressed, taper))
        rc.append(compressed.astype("<c8"))
        unix.append(epoch + offset)
        offsets.append(offset)
        epochs.append(epoch)
        report.append(dict(start=start, first_utc=utc(packets[0]).isoformat(),
                           last_utc=utc(packets[-1]).isoformat(), clean_echo_bytes=transferred,
                           metadata_packet_bytes=read_bytes, reused_central_rc=False,
                           clean_echo_sha256=sha256(raw.tobytes()).hexdigest(),
                           direct_validation=validated))
    assert sum(w["clean_echo_bytes"] for w in report) == waveform_budget
    pending = scratch.with_suffix(".part")
    with pending.open("xb") as writer:
        shared = {k: base[k] for k in ("fs_hz", "rank", "pri", "swst", "tau_origin_s", "slant_range_m",
                                       "delay_s", "doppler_hz", "raw_group", "chirp_length_samples",
                                       "hann_unit_norm")}
        np.savez(writer, rc=np.stack(rc), pulse_utc_s=np.stack(unix),
                 pulse_utc_offset_s=np.stack(offsets), pulse_utc_origin_s=np.asarray(epochs, dtype="<i8"),
                 pulse_rows=np.asarray([np.arange(n, n + 64) for n in STARTS]),
                 window_start_rows=np.asarray(STARTS), **shared)
    pending.replace(scratch)
    return dict(
        date=DATE, group=GROUP, polarization="VV", swath="IW3", windows=report,
        rc_shape=[len(STARTS), *base["rc"].shape], new_waveform_bytes=waveform_budget - original_bytes,
        unique_compressed_waveform_bytes=waveform_budget, previous_retry_waveform_bytes=previous_retry_bytes,
        cumulative_waveform_bytes=cumulative, cumulative_waveform_byte_limit=CAP,
        metadata_listing_and_schema_bytes=len(header) + listing_bytes,
        rfi_signal_read=False, reference_read=False, formal_confirmation_scored=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--central", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--central-receipt", type=Path, default=HERE / "measurement.json")
    parser.add_argument("--previous-retry-bytes", type=int, default=0)
    parser.add_argument("--output", type=Path, default=HERE / "five_windows.json")
    args = parser.parse_args()
    if args.previous_retry_bytes < 0:
        parser.error("Prior retry bytes must be nonnegative")
    args.output.write_text(json.dumps(run(args.central, args.scratch, args.central_receipt,
                                          args.previous_retry_bytes), indent=2, allow_nan=False)
                           + "\n", encoding="utf-8")
