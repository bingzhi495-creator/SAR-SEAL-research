"""Read fixed ordinary public group-25 complex windows, with preflight byte cap."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import sys
from threading import Lock

import numpy as np
import zstandard
import requests
from urllib3.exceptions import ReadTimeoutError

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "denmark_october_public_signal"),
                str(HERE.parent / "denmark_public_burst_geometry")]
from rfinject_timing import ASSETS, BASE, burst, get, utc
from read_central64 import FIXED_KEYS, central_headers, chunk_indices, listing_sizes
from signal_math import C_M_S, chirp, doppler, matched, verify

DAY = "20241026"
GROUP = 25
STARTS = (160, 416, 673, 930, 1186)
WIDTH = 64
CAP = 64 << 20
EARLIER_FAILED_CHUNK = (4, 6)
RETRYABLE = (requests.exceptions.ConnectionError, requests.exceptions.Timeout, ReadTimeoutError)


class Unavailable(RuntimeError):
    pass


class Transfers:
    def __init__(self, prior_upper):
        self.prior_upper = prior_upper
        self.request_upper = 0
        self.success_bytes = 0
        self.failures = []
        self.lock = Lock()

    def fetch(self, url, index, size):
        for attempt in (1, 2):
            with self.lock:
                if self.prior_upper + self.request_upper + size > CAP:
                    raise Unavailable("The next clean object would exceed the cumulative byte cap")
                self.request_upper += size
            try:
                body, _ = get(url, max_full_bytes=size)
            except RETRYABLE as error:
                with self.lock:
                    self.failures.append(dict(chunk=list(index), attempt=attempt,
                                              reason=type(error).__name__, body_bytes_upper=size))
                continue
            if len(body) != size:
                raise ValueError("Public object length does not match the ordinary listing")
            with self.lock:
                self.success_bytes += len(body)
            return body
        raise Unavailable(f"Public clean chunk {index} did not respond after one retry") from None


def assemble(base, names, needed, shape, block, start, transfers):
    cy, cx = block
    out = np.empty((WIDTH, shape[1]), dtype="<c8")
    coverage = np.zeros(out.shape, dtype=bool)

    def decode(index):
        i, j = index
        payload = transfers.fetch(base + f"/c/{i}/{j}", index, names[index])
        body = zstandard.ZstdDecompressor().decompress(payload, max_output_size=cy*cx*8)
        if len(body) != cy*cx*8:
            raise ValueError("Decoded chunk length differs from its ordinary schema")
        return index, np.frombuffer(body, dtype="<c8").reshape(cy, cx)

    with ThreadPoolExecutor(max_workers=3) as pool:
        for (i, j), a in pool.map(decode, needed):
            y0, y1 = max(start, i*cy), min(start + WIDTH, (i+1)*cy)
            x0, x1 = j*cx, min((j+1)*cx, shape[1])
            slot = slice(y0 - start, y1 - start), slice(x0, x1)
            assert not coverage[slot].any()
            out[slot] = a[y0-i*cy:y1-i*cy, :x1-x0]
            coverage[slot] = True
    assert coverage.all() and np.isfinite(out).all() and out.real.any() and out.imag.any()
    return out


def store(scratch, starts, matrices, posix_offset, posix_epoch, fs_hz, rank, pri, swst, tau0, taper, ref):
    matrix = np.stack(matrices)
    offsets, epochs = np.stack(posix_offset), np.array(posix_epoch, dtype="<i8")
    delay = tau0 + np.arange(matrix.shape[-1])/fs_hz
    scratch.parent.mkdir(parents=True, exist_ok=True)
    temporary = scratch.with_suffix(".part")
    with temporary.open("xb") as writer:
        np.savez(writer, rc=matrix, pulse_utc_s=epochs[:, None] + offsets,
                 pulse_utc_offset_s=offsets, pulse_utc_origin_s=epochs,
                 pulse_rows=np.asarray([np.arange(s, s + WIDTH) for s in starts]),
                 window_start_rows=np.array(starts), fs_hz=fs_hz, rank=rank, pri=pri, swst=swst,
                 tau_origin_s=tau0, delay_s=delay, slant_range_m=delay * C_M_S/2,
                 doppler_hz=np.fft.fftshift(np.fft.fftfreq(WIDTH, pri)), hann_unit_norm=taper,
                 raw_group=np.int64(GROUP), chirp_length_samples=np.int64(len(ref)))
    temporary.replace(scratch)
    return matrix.shape


def run(scratch):
    group = burst(DAY, GROUP)
    path = ASSETS[DAY] + f"/burst_{GROUP}"
    echo_path = path + "/echo"
    header, _ = get(BASE + echo_path + "/zarr.json")
    schema = json.loads(header)
    shape = tuple(schema["shape"])
    block = tuple(schema["chunk_grid"]["configuration"]["chunk_shape"])
    if schema["data_type"] != "complex64" or schema["codecs"] != [
        {"name": "bytes", "configuration": {"endian": "little"}},
        {"name": "zstd", "configuration": {"level": 0, "checksum": False}},
    ]:
        raise ValueError("The fixed record no longer exposes the expected clean echo codec")
    assert shape == tuple(group["echo_shape"]) and block == tuple(group["echo_chunks"])
    names, listing_bytes = listing_sizes(echo_path)
    assert len(names) == ceil(shape[0]/block[0]) * ceil(shape[1]/block[1])
    slots = {start: chunk_indices(schema, start, start + WIDTH) for start in STARTS}
    all_indices = sum(slots.values(), ())
    assert len(set(all_indices)) == len(all_indices) and max(STARTS) + WIDTH <= shape[0]
    planned = sum(names[k] for k in all_indices)
    earlier_target = slots[416]
    assert EARLIER_FAILED_CHUNK in earlier_target
    earlier_whole = sum(names[k] for k in slots[160])
    prior_low = earlier_whole + sum(names[k] for k in earlier_target[:earlier_target.index(EARLIER_FAILED_CHUNK)])
    prior_upper = earlier_whole + sum(names[k] for k in earlier_target)
    if prior_upper + planned > CAP:
        raise ValueError("Public clean echo preflight exceeds the cumulative 64 MiB limit")
    transfers = Transfers(prior_upper)
    first_pri = group["first_last_pri_count"][0]
    with ThreadPoolExecutor(max_workers=5) as pool:
        headers = list(pool.map(lambda start: central_headers(BASE + path + "/zarr.json",
                                                               first_pri, start, start + WIDTH), STARTS))
    first = headers[0][0][0]
    assert all(all(h[0][0][k] == first[k] for k in FIXED_KEYS) for h in headers)
    fs_hz, ref = chirp(first)
    pri, rank, swst = (first[k] for k in ("pri", "rank", "swst"))
    tau0 = rank * pri + swst
    taper = np.hanning(WIDTH)
    taper /= np.linalg.norm(taper)
    matrices, entries, posix_offset, posix_epoch = [], [], [], []
    error = None
    for start, (packets, epoch, offset, nmeta, _) in zip(STARTS, headers, strict=True):
        try:
            raw = assemble(BASE + echo_path, names, slots[start], shape, block, start, transfers)
        except Unavailable as exception:
            error = str(exception)
            break
        rc = matched(raw, ref)
        check = verify(raw, ref, rc, taper, doppler(rc, taper))
        matrices.append(rc.astype("<c8"))
        posix_offset.append(offset)
        posix_epoch.append(epoch)
        entries.append(dict(start=start, first_utc=utc(packets[0]).isoformat(),
                            last_utc=utc(packets[-1]).isoformat(),
                            first_last_pri_count=[packets[0]["pri_count"], packets[-1]["pri_count"]],
                            clean_echo_bytes=sum(names[k] for k in slots[start]),
                            clean_echo_input_sha256=sha256(raw.tobytes()).hexdigest(),
                            metadata_packet_bytes=nmeta, direct_validation=check))
    path_out = scratch if error is None else scratch.with_stem(scratch.stem + "_partial")
    saved_shape = (store(path_out, [row["start"] for row in entries], matrices, posix_offset,
                         posix_epoch, fs_hz, rank, pri, swst, tau0, taper, ref) if matrices else None)
    return dict(day=DAY, group=GROUP, swath="IW3", polarization="VV", group_timing=group,
                status="complete" if error is None else "partial", stopping_reason=error,
                window_start_rows=STARTS, windows=entries, rc_shape=saved_shape,
                clean_echo_unique_chunks_planned=len(all_indices), compressed_waveform_bytes=transfers.success_bytes,
                earlier_public_cdn_failed_chunk=EARLIER_FAILED_CHUNK, earlier_waveform_bytes_lower_bound=prior_low,
                earlier_waveform_bytes_upper_bound=prior_upper,
                new_public_cdn_failures=transfers.failures,
                cumulative_waveform_bytes_lower_bound=prior_low + transfers.success_bytes,
                cumulative_waveform_bytes_upper_bound=prior_upper + transfers.request_upper,
                cumulative_waveform_byte_limit=CAP,
                metadata_listing_and_schema_bytes=len(header) + listing_bytes,
                observation=dict(fs_hz=fs_hz, pri_s=pri, rank=rank, swst_s=swst,
                                 nominal_first_delay_s=tau0, chirp_length_samples=len(ref)),
                rfi_signal_read=False, reference_read=False, formal_confirmation_scored=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=HERE/"measurement.json")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.scratch), indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
