"""Reproduce the public SF two-scene FX probe that produced sf_fx64_probe.json."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
import json
from pathlib import Path
import sys
from threading import local

import numpy as np
import requests

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "phase_history_rd"))
from sample import PublicFile, calculate, metadata, pvp_array

SCENES = ("sf_dec05", "sf_dec06")
PULSES = 64
FX_BINS = 2048
BYTES_PER_RANGE = 8 * FX_BINS
ANCILLARY_CAP_PER_SCENE = 160_000


class BoundedMetadata(PublicFile):
    def part(self, start, amount):
        if amount + self.total_read > ANCILLARY_CAP_PER_SCENE:
            raise ValueError("Ancillary byte limit")
        return super().part(start, amount)


def admissible_window(pvp, first_vector, width, signal_base, signal_size, channel_offset):
    mid = (len(pvp["TxTime"]) - PULSES) // 2
    for row in sorted(range(len(pvp["TxTime"]) - PULSES + 1), key=lambda j: (abs(mid - j), j)):
        q = {key: value[row:row + PULSES].copy() for key, value in pvp.items()}
        first, spacing = q["SC0"], q["SCSS"]
        df = np.median(spacing)
        low = max(np.maximum(first, q["FX1"]))
        high = min(np.minimum(first + (width - 1) * spacing, q["FX2"]))
        left = np.maximum(0, np.ceil((low - first) / spacing - 1e-10).astype(int))
        right = np.minimum(width - 1, np.floor((high - first) / spacing + 1e-10).astype(int))
        common = int(min(right - left + 1))
        starts = left + (common - FX_BINS) // 2
        shifted = first + starts * spacing
        mini = max(np.maximum(shifted, q["FX1"]))
        maxi = min(np.minimum(shifted + (FX_BINS - 1) * spacing, q["FX2"]))
        j0 = np.maximum(0, np.ceil((mini - shifted) / spacing - 1e-10).astype(int))
        j1 = np.minimum(FX_BINS - 1, np.floor((maxi - shifted) / spacing + 1e-10).astype(int))
        n = int(min(j1 - j0 + 1))
        delays = np.fft.fftshift(np.fft.fftfreq(n, df)) if n > 0 else np.array([])
        keep = delays[(delays >= max(q["TOA1"])) & (delays <= min(q["TOA2"]))]
        support = dict(valid_flags=int(np.sum(q["SIGNAL"] == 1)), tx_strict=bool(np.all(np.diff(q["TxTime"]) > 0)),
                       n0=common, n=n, delay_bins=len(keep), spacing_spread=float(max(abs(spacing - df)) / df),
                       samples_range=[int(min(starts)), int(max(starts))])
        if (support["valid_flags"] != PULSES or not support["tx_strict"] or common < FX_BINS or n < 64
                or len(keep) < 64 or support["spacing_spread"] > 2e-5):
            continue
        q["SC0"] = shifted
        index = first_vector + row
        # The byte offsets exceed the Windows default NumPy integer width in NumPy 1.x.
        offsets = signal_base + channel_offset + ((index + np.arange(PULSES, dtype=np.int64)) * width + starts) * 8
        if ((offsets >= signal_base) & (offsets + BYTES_PER_RANGE <= signal_base + signal_size)).all():
            return index, q, offsets, support
    return None


def read_signal(url, etag, total, offsets):
    clients = local()

    def get(start):
        if not hasattr(clients, "session"):
            clients.session = requests.Session()
            clients.session.trust_env = False
        end = start + BYTES_PER_RANGE - 1
        headers = {"Range": f"bytes={start}-{end}", "If-Match": etag, "Accept-Encoding": "identity"}
        with clients.session.get(url, headers=headers, stream=True, allow_redirects=False, timeout=(5, 8)) as response:
            if (response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{total}"
                    or response.headers.get("ETag") != etag or response.headers.get("Content-Length") != str(BYTES_PER_RANGE)):
                raise ValueError("CPHD object did not return the exact requested interval")
            body = response.raw.read(BYTES_PER_RANGE)
        if len(body) != BYTES_PER_RANGE:
            raise ValueError("Truncated FX interval")
        return np.frombuffer(body, dtype=">c8").astype(np.complex128)

    with ThreadPoolExecutor(8) as workers:
        return np.stack(list(workers.map(get, offsets)))


def process(scene, source):
    url = source["cphd"]
    reader = BoundedMetadata(url)
    reader.session.trust_env = False
    try:
        meta = metadata(reader)
        _, xml, blocks, sign, fmt = meta
        first = source["vectors"] // 2 - 128
        channel, params = pvp_array(reader, meta, first, 256)
        width = int(channel.findtext("NumSamples"))
        if fmt != "CF8" or width != source["samples_per_pulse"] or reader.size != source["cphd_total_bytes"]:
            raise ValueError("CPHD dimensions or encoding disagree with the established public acquisition")
        selection = admissible_window(params, first, width, *blocks["SIGNAL"], int(channel.findtext("SignalArrayByteOffset")))
        if selection is None:
            return dict(scene=scene, status="no_admissible_window_in_256_pvp_vectors", metadata_bytes=reader.total_read)
        index, q, offsets, diagnostics = selection
        t0 = datetime.fromisoformat(xml.findtext("Global/Timeline/CollectionStart").replace("Z", "+00:00"))
        clocks = [(t0 + timedelta(seconds=float(t))).isoformat() for t in (q["TxTime"][0], q["TxTime"].mean(), q["TxTime"][-1])]
        summary = dict(scene=scene, official_cphd=url, metadata_bytes=reader.total_read, first_vector=index,
                       raw_samples_per_pulse=width, first_last_read_bytes=[int(min(offsets)), int(max(offsets)) + BYTES_PER_RANGE - 1],
                       tx_utc=clocks, **diagnostics)
        print(scene, "admitted", summary, flush=True)
        z = read_signal(url, reader.etag, reader.size, offsets)
    finally:
        reader.close()
    if not np.isfinite(z).all() or not z.real.any() or not z.imag.any():
        raise ValueError("No complete finite complex FX signal")
    result = calculate(sign, z * q.get("AmpSF", np.ones(PULSES))[:, None], q)
    return dict(summary, status="verified", waveform_bytes=PULSES * BYTES_PER_RANGE,
                rd_shape=list(result["power"].shape), slant_m=result["relative_range_m"][[0, -1]].tolist(),
                doppler_hz=result["doppler_hz"][[0, -1]].tolist(), qa=result["aq"])


def main():
    path = HERE / "sf_fx64_probe_replay.json"
    if path.exists():
        raise FileExistsError(path)
    sources = json.loads((PUBLIC / "independent_open_pair_novel" / "sf_pair.json").read_bytes())["scenes"]
    results = []
    with ThreadPoolExecutor(2) as workers:
        active = {workers.submit(process, key, sources[key]["radar"]): key for key in SCENES}
        for future in as_completed(active):
            try:
                results.append(future.result())
            except (ValueError, AssertionError, OSError, requests.RequestException) as error:
                print(active[future], type(error).__name__, flush=True)
    if results:
        with path.open("x", encoding="utf8") as output:
            json.dump(dict(outcomes=results, no_ais_read=True, actual_detection_area_km2=None), output, indent=2, allow_nan=False)
            output.write("\n")


if __name__ == "__main__":
    main()
