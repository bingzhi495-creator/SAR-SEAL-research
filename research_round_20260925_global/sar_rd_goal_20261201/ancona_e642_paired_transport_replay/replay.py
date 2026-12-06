"""Revalidate the original Ancona paired look via its publisher-pinned AIS member."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory
import time

import requests

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / "ancona_e642_native_tight_window"
sys.path.insert(0, str(ORIGINAL))
import paired
import study

ARCHIVE = study.archive
PUBLIC_INDEX = ARCHIVE.INDEX
EXPECTED_ARCHIVE = ARCHIVE.ARCHIVE
TAR_HEADER = 512
FALLBACK_CAP = 1_000_000


class TransportError(RuntimeError):
    pass


def read_range(low, high):
    requested = f"bytes {low}-{high}/{ARCHIVE.TAR_LEN}"
    cap = high - low + 1
    headers = {"Range": f"bytes={low}-{high}", "Accept-Encoding": "identity"}
    try:
        with requests.get(EXPECTED_ARCHIVE, headers=headers, timeout=(8, 22), stream=True,
                          auth=lambda request: request) as response:
            if response.status_code != 206 or response.headers.get("Content-Range") != requested:
                raise TransportError(f"Incorrect exact HTTP status or range ({response.status_code})")
            content_length = response.headers.get("Content-Length")
            if content_length is not None and int(content_length) != cap:
                raise TransportError("Content-Length conflicts with exact range")
            payload = response.raw.read(cap + 1, decode_content=False)
    except (OSError, requests.RequestException) as error:
        errno = getattr(error, "errno", None)
        raise TransportError(f"{type(error).__name__}, error code {errno}") from None
    if len(payload) != cap:
        raise TransportError("Incomplete response at fixed HTTP range")
    return payload


def read_subrange(low, high):
    for attempt in range(2):
        try:
            return read_range(low, high)
        except TransportError:
            if attempt:
                raise
    raise AssertionError("Retry traversal exhausted")


def retrieve(expected):
    byte_range = expected["range"]
    low, high = map(int, byte_range.split()[1].split("/")[0].split("-"))
    try:
        payload = read_range(low, high)
        transport = "original range"
    except TransportError as failed:
        print(f"Range {low}-{high} direct read: {failed}, subdividing", flush=True)
        slices = range(low, high + 1, FALLBACK_CAP)
        payload = b"".join(read_subrange(substart, min(high, substart + FALLBACK_CAP - 1))
                           for substart in slices)
        transport = "pinned subdivisions"
    if len(payload) != expected["bytes"] or sha256(payload).hexdigest() != expected["sha256"]:
        raise ValueError("Published archive range SHA-256 differs")
    print(f"Validated archive range {low}-{high}", flush=True)
    return payload, dict(range=byte_range, bytes=len(payload), transport=transport,
                         sha256=expected["sha256"])


def make_fetch(ledger, proof):
    def fetch():
        with ThreadPoolExecutor(max_workers=4) as pool:
            slices = list(pool.map(retrieve, ledger["archive_ranges"]))
        with BytesIO() as buffer:
            for payload, record in slices:
                buffer.write(payload)
                proof.append(record)
            if buffer.tell() != ARCHIVE.MEMBER_LEN + TAR_HEADER:
                raise ValueError("Published member-length cap differs")
            buffer.seek(0)
            header = tarfile.TarInfo.frombuf(buffer.read(TAR_HEADER), "ascii", "strict")
            if (header.name, header.size) != ("ais_stat_data_2022.sql.7z", ARCHIVE.MEMBER_LEN):
                raise ValueError("Unexpected original TAR member")
            member = buffer.read(ARCHIVE.MEMBER_LEN)
        if sha256(member).hexdigest() != ledger["archive_7z_sha256"]:
            raise ValueError("Original TAR member SHA-256 differs")
        return member, proof
    return fetch


def run(data):
    started = time.monotonic()
    proof = []
    ledger = json.loads((ARCHIVE.HERE / "result.json").read_bytes())
    if ledger["archive"] != EXPECTED_ARCHIVE:
        raise ValueError("Previous official archive binding differs")
    archive_fetch = ARCHIVE.fetch_member
    ARCHIVE.fetch_member = make_fetch(ledger, proof)
    try:
        with TemporaryDirectory(prefix="e642_paired_transport_", dir=data) as folder:
            output = Path(folder)
            try:
                paired.run(data, output, verify=True)
                for filename in paired.FILES:
                    if (output / filename).read_bytes() != (ORIGINAL / filename).read_bytes():
                        raise ValueError(f"Original and replay differ for {filename}")
            except (TransportError, ValueError, RuntimeError) as error:
                status = ("range transport stopped" if isinstance(error, TransportError)
                          else "validation stopped")
                study.write(HERE / "verification.json", dict(
                    status=status, error_class=type(error).__name__,
                    error_detail=str(error) if isinstance(error, TransportError) else status,
                    original_archive_ranges_verified=len(proof),
                    geography_lock_written=(output / paired.FILES[0]).exists(),
                    old_pair_independently_verified=False, formal_confirmation_scored=False))
                raise
            verified = {filename: study.receipt(output / filename) for filename in paired.FILES}
    finally:
        ARCHIVE.fetch_member = archive_fetch

    study.write(HERE / "verification.json", dict(
        status="complete", source=EXPECTED_ARCHIVE, publisher=PUBLIC_INDEX,
        archive_member_bytes=ARCHIVE.MEMBER_LEN, archive_member_sha256=ledger["archive_7z_sha256"],
        original_archive_ranges_verified=len(proof), original_range_receipts=proof,
        same_geometry_lock=True, original_pair_results_byte_identical=True,
        previous_receipts=verified, old_pair_independently_verified=True,
        formal_confirmation_scored=False, independently_scored_ship_count=0,
        independently_verified_water_area_km2=0, elapsed_s=round(time.monotonic() - started, 3)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    run(parser.parse_args().data)
