"""Integrity-checked range reads from the research authors' versioned public ZIP."""
from io import BytesIO
import json
from pathlib import Path
import struct
import sys
import time
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "external_sar_development"))
from acquire_positive import PublicSession, write_atomic
from sample_ls_ssdd import from_blob

REVISION = "46cee3d9e4ff8b4716e2ea5bbe2934e13cb36460"
REPO = "sylviaHoch/OpenSARShip-Ship-Detection-Dataset"
LENGTH = 14407760414
URL = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/ossdd.zip"


def read_range(first, last):
    for attempt in range(4):
        try:
            with PublicSession() as session:
                session.trust_env = attempt % 2 == 0
                headers = {"Range": f"bytes={first}-{last}", "Accept-Encoding": "identity"}
                with session.get(URL, params={"bytes": f"{first}-{last}"}, headers=headers,
                                 timeout=(10, 50), stream=True) as response:
                    response.raise_for_status()
                    if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {first}-{last}/{LENGTH}":
                        raise ValueError("Partial response does not match original file")
                    data = response.content
            if len(data) != last - first + 1:
                raise ValueError("Incomplete original range")
            return data
        except (OSError, ValueError) as error:
            if attempt == 3:
                raise RuntimeError(f"Author archive range could not be verified ({type(error).__name__})") from None
            time.sleep(attempt + 1)


def index(cache):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / "central.bin"
    if not path.is_file():
        tail = read_range(LENGTH - 65536, LENGTH - 1)
        pos = tail.rfind(b"PK\x05\x06")
        if pos < 0:
            raise ValueError("Missing ZIP end record")
        ordinary = struct.unpack_from("<4s4H2LH", tail, pos)
        if ordinary[6] == 0xffffffff or ordinary[4] == 0xffff:
            zpos = tail.rfind(b"PK\x06\x06", 0, pos)
            if zpos < 0:
                raise ValueError("Missing ZIP64 end record")
            start = struct.unpack_from("<Q", tail, zpos + 48)[0]
        else:
            start = ordinary[6]
        if not 0 < LENGTH - start < 80 * 1024**2:
            raise ValueError("Unexpected central directory size")
        step = 2 * 1024**2
        data = b"".join(read_range(s, min(s + step - 1, LENGTH - 1)) for s in range(start, LENGTH, step))
        write_atomic(path, data)
    data = path.read_bytes()
    with ZipFile(BytesIO(data)) as z:
        rows = z.infolist()
    offset = LENGTH - len(data)
    for row in rows:
        row.header_offset += offset
        if not 0 <= row.header_offset < offset:
            raise ValueError("Invalid member address")
    result = {r.filename: r for r in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate member name")
    return result


def extract(row):
    at = row.header_offset
    last = min(at + row.compress_size + 2048, LENGTH - 1)
    return from_blob(row, read_range(at, last), at)


if __name__ == "__main__":
    import argparse
    from collections import Counter
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    files = index(args.cache)
    meta, = [row for name, row in files.items() if name.rsplit("/", 1)[-1].lower() == "metadata.csv"]
    write_atomic(args.cache / "metadata.csv", extract(meta))
    kinds = Counter(name.rsplit("/", 2)[-2] if "/" in name else "." for name in files if not name.endswith("/"))
    print(json.dumps({"member_count": len(files), "kinds": kinds, "csv_bytes": meta.file_size}))
