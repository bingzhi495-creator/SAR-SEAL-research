"""Retrieve the exact openly released GFW detection tile archive for local use."""
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import time

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from acquire_positive import PublicSession

SOURCE = "https://api.figshare.com/v2/articles/24309469/versions/3"
LOCAL = OUT / "private"
ARCHIVE = LOCAL / "detection_tiles.zip"


def download_ranges(item):
    total = item["size"]
    cache = LOCAL / "ranges"
    cache.mkdir(exist_ok=True)
    previous = ARCHIVE.with_suffix(".part")
    step = 2 * 1024 * 1024

    def one(start):
        stop = min(start + step, total) - 1
        piece = cache / f"{start}.bin"
        if piece.is_file() and piece.stat().st_size == stop - start + 1:
            return piece
        if previous.is_file() and previous.stat().st_size > stop:
            with previous.open("rb") as f:
                f.seek(start)
                blob = f.read(stop - start + 1)
            if len(blob) == stop - start + 1:
                piece.write_bytes(blob)
                return piece
        for attempt in range(6):
            try:
                with PublicSession() as session:
                    args = {"Range": f"bytes={start}-{stop}", "Accept-Encoding": "identity"}
                    with session.get(item["download_url"], headers=args, stream=True,
                                     timeout=(9, 30)) as r:
                        assert r.status_code == 206 and r.headers[
                            "Content-Range"] == f"bytes {start}-{stop}/{total}"
                        blob = r.raw.read(stop - start + 1)
                assert len(blob) == stop - start + 1
                piece.write_bytes(blob)
                return piece
            except Exception as error:
                if attempt == 5:
                    raise IOError(
                        f"Anonymous Figshare range failed at {start}; {type(error).__name__}") from None
                time.sleep(attempt + 1)

    with ThreadPoolExecutor(max_workers=6) as pool:
        parts = list(pool.map(one, range(0, total, step)))
    output = LOCAL / "detection.range-complete"
    with output.open("wb") as final:
        for piece in parts:
            final.write(piece.read_bytes())
    assert output.stat().st_size == total and hashlib.md5(
        output.read_bytes()).hexdigest() == item["computed_md5"]
    output.replace(ARCHIVE)


def main():
    LOCAL.mkdir(exist_ok=True)
    with PublicSession() as session:
        r = session.get(SOURCE, timeout=30)
        r.raise_for_status()
        record = r.json()
        assert record["license"]["name"] == "CC BY 4.0"
        item, = [f for f in record["files"] if f["name"] == ARCHIVE.name]
        assert item["size"] == 142908413 and item["computed_md5"] == "b3bcd32490a3e0d66b7ee56d2e3ade17"
        if not ARCHIVE.exists():
            if "--ranges" in sys.argv:
                download_ranges(item)
                return
            temp = ARCHIVE.with_suffix(".part")
            with session.get(item["download_url"], stream=True, timeout=(20, 120)) as response:
                response.raise_for_status()
                with temp.open("wb") as dest:
                    for chunk in response.iter_content(1 << 20):
                        dest.write(chunk)
            assert temp.stat().st_size == item["size"]
            assert hashlib.md5(temp.read_bytes()).hexdigest() == item["computed_md5"]
            temp.replace(ARCHIVE)
        assert hashlib.md5(ARCHIVE.read_bytes()).hexdigest() == item["computed_md5"]


if __name__ == "__main__":
    main()
