"""Read exact, resumable byte ranges for the ordinary Long Beach radar comparison."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from time import monotonic, sleep

import numpy as np
import requests

import measure
from measure import DATA, HERE, sample, save

PART_SIZE = 3_622_080
WORKERS = 4
CACHE = DATA / "bounded_cphd"


class BoundedPhaseFile(sample.PublicFile):
    def __init__(self, url):
        super().__init__(url)
        self.session.trust_env = True
        self.downloaded_bytes = 0
        self.cached_bytes = 0

    def piece(self, segment):
        start, stop = segment
        size = stop - start + 1
        base = CACHE / f"{start}_{stop}"
        payload_path, receipt_path = base.with_suffix(".bin"), base.with_suffix(".json")
        expected = dict(start=start, stop=stop, source=self.url, etag=self.etag, object_bytes=self.size)
        if payload_path.is_file() and receipt_path.is_file():
            recorded = json.loads(receipt_path.read_bytes())
            payload = payload_path.read_bytes()
            if len(payload) == size and recorded == {**expected, "sha256": sha256(payload).hexdigest()}:
                return payload, False
        headers = {"Range": f"bytes={start}-{stop}", "Accept-Encoding": "identity", "If-Match": self.etag}
        with requests.Session() as session:
            session.auth = lambda request: request
            for attempt in range(3):
                try:
                    with session.get(self.url, params={"verify_bytes": f"{start}-{stop}"}, headers=headers,
                                     stream=True, timeout=(12, 30), allow_redirects=False) as response:
                        response.raise_for_status()
                        if (response.status_code != 206 or response.headers.get("Content-Range") !=
                                f"bytes {start}-{stop}/{self.size}" or response.headers.get("ETag") != self.etag):
                            raise ValueError("CPHD response does not match the requested object and range")
                        payload = response.raw.read(size + 1)
                        if len(payload) != size:
                            raise ValueError("CPHD range response byte count differs")
                    break
                except requests.RequestException:
                    if attempt == 2:
                        raise
                    sleep(attempt + 1)
        partial = payload_path.with_suffix(".partial")
        partial.write_bytes(payload)
        partial.replace(payload_path)
        partial = receipt_path.with_suffix(".receipt_partial")
        partial.write_text(json.dumps({**expected, "sha256": sha256(payload).hexdigest()}), encoding="utf-8")
        partial.replace(receipt_path)
        return payload, True

    def part(self, start, amount):
        if not self.etag or amount < 1_000_000:
            return super().part(start, amount)
        assert self.size and 0 <= start < start + amount <= self.size and amount <= 38_635_520
        CACHE.mkdir(parents=True, exist_ok=True)
        layout = [(p, min(start + amount, p + PART_SIZE) - 1) for p in range(start, start + amount, PART_SIZE)]
        result = []
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            for payload, downloaded in pool.map(self.piece, layout):
                result.append(payload)
                if downloaded:
                    self.downloaded_bytes += len(payload)
                else:
                    self.cached_bytes += len(payload)
                print(f"CPHD range verified, new bytes {self.downloaded_bytes}, reused {self.cached_bytes}", flush=True)
        data = b"".join(result)
        assert len(data) == amount
        self.total_read += amount
        return data


def probe():
    radar = json.loads((HERE / "source.json").read_bytes())
    clocks = json.loads((HERE / "clock_preflight.json").read_bytes())["windows"]
    source = BoundedPhaseFile(radar["CPHD"])
    try:
        _, xml, blocks, _, fmt = sample.metadata(source)
        assert fmt == "CF8"
        channel, = xml.findall("Data/Channel")
        row_bytes = int(channel.findtext("NumSamples")) * 8
        origin = blocks["SIGNAL"][0] + int(channel.findtext("SignalArrayByteOffset"))
        first = clocks["first_report"]["first_vector"]
        start = origin + first * row_bytes
        assert PART_SIZE == 6 * row_bytes
        begin = monotonic()
        piece = source.part(start, PART_SIZE * 2)
        elapsed = monotonic() - begin
        check_offsets = (0, PART_SIZE - 512, PART_SIZE, len(piece) - 512)
        for offset in check_offsets:
            independent = sample.PublicFile.part(source, start + offset, 512)
            assert independent == piece[offset:offset + 512]
            values = np.frombuffer(independent, dtype=">f4")
            assert bool(np.isfinite(values).all()) and bool(np.any(values != 0))
        save("transport_probe.json", dict(verified_assembled_bytes=len(piece), raw_vectors=len(piece) // row_bytes,
                                         independent_spot_reads=len(check_offsets), engine_checks_input_only=True,
                                         exact_object_size=source.size, object_etag=source.etag,
                                         elapsed_seconds=elapsed, resumed_from_existing_bytes=source.cached_bytes,
                                         checked_piece_counts=2, formal_confirmation_scored=False))
    finally:
        source.close()


def lock():
    # Swap only the byte transport. Preserve the previously registered signal and water operations.
    original = sample.PublicFile
    sample.PublicFile = BoundedPhaseFile
    try:
        measure.lock()
    finally:
        sample.PublicFile = original


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("probe", "measure"))
    opt = parser.parse_args()
    if opt.stage == "probe":
        probe()
    else:
        lock()
