"""Retrieve authenticated-by-hash files from the official anonymous DINOv2 release."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import time

import requests

MODEL = "https://huggingface.co/facebook/dinov2-small"
REVISION = "150c8e7"
EXPECTED = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
WEIGHT_BYTES = 88_249_960
CHUNK = 2**22


def digest(path):
    check = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(2**20), b""):
            check.update(part)
    return check.hexdigest()


def anonymous_get(url, **kwargs):
    return requests.get(url, auth=lambda request: request, **kwargs)


def weight_part(folder, url, start):
    stop = min(start + CHUNK, WEIGHT_BYTES)
    path = folder / f"download-{start:09}.part"
    if path.exists() and path.stat().st_size == stop - start:
        return path
    extent = f"bytes={start}-{stop-1}"
    for attempt in range(4):
        try:
            with anonymous_get(url, headers={"Range": extent}, stream=True, timeout=(15, 55)) as response:
                response.raise_for_status()
                if (response.status_code != 206 or
                        response.headers.get("Content-Range") != f"bytes {start}-{stop-1}/{WEIGHT_BYTES}"):
                    raise ValueError(f"Official server returned an unexpected extent for {extent}")
                with path.open("wb") as out:
                    for chunk in response.iter_content(2**18):
                        out.write(chunk)
            if path.stat().st_size == stop - start:
                return path
            raise ValueError(f"Truncated extent {extent}")
        except (requests.RequestException, ValueError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def run(folder):
    folder.mkdir(parents=True, exist_ok=True)
    config = folder / "config.json"
    weight = folder / "model.safetensors"
    url = f"{MODEL}/resolve/{REVISION}"
    if not config.exists():
        with anonymous_get(f"{url}/config.json", timeout=(15, 30)) as response:
            response.raise_for_status()
            content = response.content
        assert len(content) < 10**6 and json.loads(content)["model_type"] == "dinov2"
        config.write_bytes(content)
    assert json.loads(config.read_bytes())["model_type"] == "dinov2"
    if not weight.exists():
        with ThreadPoolExecutor(max_workers=6) as pool:
            parts = list(pool.map(lambda start: weight_part(folder, f"{url}/{weight.name}", start),
                                  range(0, WEIGHT_BYTES, CHUNK)))
        assembled = folder / "assembled.part"
        with assembled.open("wb") as full:
            for path in parts:
                with path.open("rb") as part:
                    shutil.copyfileobj(part, full, length=2**20)
        assert assembled.stat().st_size == WEIGHT_BYTES and digest(assembled) == EXPECTED
        assembled.replace(weight)
    assert weight.stat().st_size == WEIGHT_BYTES
    checksum = digest(weight)
    assert checksum == EXPECTED
    values = {config.name: dict(bytes=config.stat().st_size, sha256=digest(config)),
              weight.name: dict(bytes=weight.stat().st_size, sha256=checksum)}
    return dict(model=MODEL, revision=REVISION, files=values, license="Apache-2.0")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    opts = cli.parse_args()
    report = run(opts.folder)
    (Path(__file__).resolve().parent / "dinov2_source.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")

