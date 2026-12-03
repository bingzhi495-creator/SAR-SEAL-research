"""Retest only the transport span that ended the first bounded Danish AIS read."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import requests

HERE = Path(__file__).resolve().parent
START = 22_544_384
SPAN = 524_288
PART = 65_536


def fetch(item):
    first, url, etag, size = item
    last = first + PART - 1
    expected_range = f"bytes {first}-{last}/{size}"
    begin = perf_counter()
    with requests.Session() as session:
        session.trust_env = False
        try:
            with session.get(url, headers={"Range": f"bytes={first}-{last}", "If-Match": etag,
                                           "Accept-Encoding": "identity"}, timeout=(5, 7),
                             allow_redirects=False, stream=True) as response:
                correct = (response.status_code == 206 and response.headers.get("Content-Range") == expected_range
                           and response.headers.get("ETag") == etag
                           and int(response.headers.get("Content-Length", 0)) == PART)
                if not correct:
                    return first, None, dict(code=response.status_code, exact=False)
                body = bytearray()
                for block in response.iter_content(8_192):
                    body.extend(block)
                    if len(body) > PART or perf_counter() - begin > 19:
                        return first, None, dict(code=206, exact=False, observed_bytes=len(body))
                info = dict(code=206, exact=len(body) == PART, observed_bytes=len(body),
                            seconds=round(perf_counter() - begin, 3))
                return first, bytes(body) if len(body) == PART else None, info
        except requests.RequestException as exc:
            return first, None, dict(error=type(exc).__name__, exact=False)


def main():
    prior = json.loads((HERE / "result.json").read_bytes())
    if f"span at {START}" not in prior["status"] or prior["transfer"]["range_bytes"] != SPAN:
        raise ValueError("This probe no longer matches the terminal span")
    resource = prior["url"], prior["etag"], prior["object_bytes"]
    requests_to_make = [(first, *resource) for first in range(START, START + SPAN, PART)]
    started = perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        responses = list(pool.map(fetch, requests_to_make))
    complete = all(body is not None for _, body, _ in responses)
    payload = dict(
        etag=prior["etag"], span=[START, START + SPAN - 1], complete=complete,
        verified_bytes=sum(len(body) for _, body, _ in responses if body is not None),
        part_results={str(first): info for first, _, info in responses},
        span_sha256=sha256(b"".join(body for _, body, _ in responses)).hexdigest() if complete else None,
        duration_seconds=round(perf_counter() - started, 3), appended_to_original_inflater=False,
        timing_coverage_changed=False, saved_raw_bytes=0, formal_confirmation_scored=False,
    )
    with (HERE / "span_recovery.json").open("x", encoding="utf8", newline="\n") as output:
        output.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: payload[k] for k in ("complete", "verified_bytes", "duration_seconds")}), flush=True)


if __name__ == "__main__":
    main()
