"""Acquire selected public TRAIN395 members in bounded archive streams."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import re
import tarfile
import time

import requests
from urllib3.exceptions import HTTPError as StreamError
import zstandard


RELEASE = "e90a0c0465cfb8484b4f356ef968d976054f453a"
SOURCES = {
    "rc": ("train_range_compressed_rescaled.tar.zst", 512 * 2**20,
           "s1a-iw-raw-s-vh-20200407t052956-20200407t053029-032017-03b2e2-IW2-VD_395_rescaled.npy",
           "0f7c79f3c800b44d2fdebf84be6e7a6f032274c28c36bb46884858defe7a1b2a"),
    "slc": ("train_patches.tar.zst", 2_460_000_000, "DB_OPENSAR_VD_395_SLC_VH.tiff",
            "cec09dce323a64d97e70ce647d0abed65e77bbccc1f6f7bea113feed7078f072"),
    "xml": ("train_labels.tar.zst", 4 * 2**20, "DB_OPENSAR_VD_395.xml",
            "9457786b4d7a15aa40807453d3d802b641c6dc16d5e6334175185f9faedc06ce"),
}


class BoundedStream:
    def __init__(self, upstream, byte_cap, time_cap):
        self.upstream = upstream
        self.byte_cap = byte_cap
        self.deadline = time.monotonic() + time_cap
        self.bytes_read = 0

    def read(self, length):
        if time.monotonic() > self.deadline:
            raise TimeoutError("stream time cap")
        length = min(length, self.byte_cap - self.bytes_read)
        if length <= 0:
            return b""
        data = self.upstream.read(length)
        self.bytes_read += len(data)
        return data


def retrieve(kind, args):
    archive, cap, filename, expected_hash = SOURCES[kind]
    dest = args.output / filename
    if dest.exists():
        if sha256(dest.read_bytes()).hexdigest() != expected_hash:
            raise ValueError("existing public member hash mismatch")
        print(f"{kind}: verified existing public member", flush=True)
        return True
    base = f"{args.endpoint}/datasets/opensar-insight/vessel-detection-dataset/resolve/{RELEASE}/train/"
    range_header = {"Range": f"bytes=0-{cap - 1}"}
    with requests.Session() as session:
        session.trust_env = not args.direct
        try:
            with session.get(base + archive + "?download=true", headers=range_header,
                             timeout=(10, 15), stream=True) as response:
                if response.status_code not in (200, 206):
                    print(f"{kind}: HTTP {response.status_code}", flush=True)
                    return False
                if response.status_code == 206 and not re.match(r"bytes 0-\d+/\d+", response.headers.get("Content-Range", "")):
                    print(f"{kind}: missing required zero-start content range", flush=True)
                    return False
                bounded = BoundedStream(response.raw, cap, args.seconds)
                with zstandard.ZstdDecompressor().stream_reader(bounded, closefd=False) as decoded:
                    with tarfile.open(fileobj=decoded, mode="r|") as tar:
                        for member in tar:
                            if not member.isfile() or Path(member.name).name != filename:
                                continue
                            if not 0 < member.size <= 4_000_000:
                                raise ValueError("archive member size not expected")
                            data = tar.extractfile(member).read()
                            if sha256(data).hexdigest() != expected_hash:
                                raise ValueError("public member hash differs from the published readback")
                            with dest.open("xb") as stream:
                                stream.write(data)
                            print(f"{kind}: {len(data)} selected bytes; {bounded.bytes_read} streamed", flush=True)
                            return True
                print(f"{kind}: member absent within {bounded.bytes_read} streamed bytes", flush=True)
        except (requests.RequestException, StreamError, OSError, tarfile.TarError, zstandard.ZstdError, ValueError) as exc:
            print(f"{kind}: {type(exc).__name__}", flush=True)
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", default="https://huggingface.co")
    parser.add_argument("--direct", action="store_true")
    parser.add_argument("--seconds", type=int, default=210)
    parser.add_argument("--kinds", nargs="+", choices=SOURCES, default=list(SOURCES))
    args = parser.parse_args()
    if args.endpoint not in ("https://huggingface.co", "https://hf-mirror.com"):
        parser.error("use the official public endpoint or the documented public mirror")
    args.output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=len(args.kinds)) as pool:
        passed = list(pool.map(lambda kind: retrieve(kind, args), args.kinds))
    raise SystemExit(0 if all(passed) else 1)


if __name__ == "__main__":
    main()
