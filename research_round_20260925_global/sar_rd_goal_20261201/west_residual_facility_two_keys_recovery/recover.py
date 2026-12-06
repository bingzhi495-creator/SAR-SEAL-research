"""Recover only missing registered GRD blocks via bounded official S3 routes."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
import sys
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import numpy as np
import requests

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
PREVIOUS = PUBLIC / "west_residual_facility_two_keys"
REGION = "sentinel-s1-l1c.s3.eu-central-1.amazonaws.com"
PATH_REGION = "s3.eu-central-1.amazonaws.com"
BUCKET = "sentinel-s1-l1c"
CAP = 16 << 20


def read(path):
    return json.loads(path.read_bytes())


def route_options(url):
    key = urlsplit(url)
    if key.scheme != "https" or key.netloc != REGION or key.query:
        raise ValueError("Only original government archive asset routes are admitted")
    aliased = f"https://{PATH_REGION}/{BUCKET}{key.path}"
    return (("vhost_range_query", url, True), ("vhost_direct", url, False),
            ("region_path_direct", aliased, False), ("region_path_range_query", aliased, True))


def open_reader():
    sys.path.insert(0, str(PUBLIC / "west_grd_novelty"))
    from raster import GRD

    class RecoverGRD(GRD):
        """Original decoder, alternative transport only, bounded by actual payload bytes."""

        def __init__(self, asset, zone, empty):
            self.routes = Counter()
            self.failures = Counter()
            self.requests = requests.Session()
            self.requests.headers["Accept-Encoding"] = "identity"
            try:
                super().__init__(asset["product"], asset["measurement"], asset["annotation"], zone,
                                 empty, fetch=True, max_network_bytes=CAP)
            except (FileNotFoundError, OSError, ValueError):
                self.requests.close()
                raise

        def _request(self, url, limit, start=None):
            if not self.fetch:
                return None
            end = None if start is None else start + limit - 1
            ranges = {} if start is None else {"Range": f"bytes={start}-{end}"}
            for name, address, variant in route_options(url):
                if variant and start is None:
                    continue
                remaining = self.max_network_bytes - self.network_bytes
                if remaining <= 0 or (start is not None and remaining < limit):
                    self.failures["budget"] += 1
                    return None
                params = {"range_block": f"{start}-{end}"} if variant else {}
                try:
                    with self.requests.get(address, params=params, headers=ranges, stream=True,
                                           timeout=(4, 7), allow_redirects=False) as response:
                        length = int(response.headers.get("Content-Length", "-1"))
                        valid_range = (start is None or
                                       re.fullmatch(fr"bytes {start}-{end}/\d+", response.headers.get("Content-Range", "")))
                        expected_status = 200 if start is None else 206
                        self.routes[f"{name}:{response.status_code}"] += 1
                        if not (response.status_code == expected_status and valid_range
                                and 0 < length <= min(limit, remaining)
                                and (start is None or length == limit)):
                            self.failures[f"{name}:headers"] += 1
                            continue
                        body = bytearray()
                        for chunk in response.iter_content(65536):
                            self.network_bytes += len(chunk)
                            body.extend(chunk)
                            if len(body) > length:
                                raise ValueError("Received body exceeds exact declared original range")
                        if len(body) != length:
                            raise ValueError("Truncated original range")
                        return bytes(body)
                except (requests.RequestException, ValueError) as exc:
                    self.failures[f"{name}:{type(exc).__name__}"] += 1
            self.network_failures += 1
            return None

    return RecoverGRD


def reader_function(routes):
    cls = open_reader()

    def reader(asset, zone, coordinates, scratch):
        instance = cls.__new__(cls)
        try:
            instance.__init__(asset, zone, scratch)
            sample = instance.points(coordinates)
            failed = False
        except (FileNotFoundError, OSError, ValueError):
            sample, failed = np.full(coordinates.shape[:-1], np.nan), True
        finally:
            if hasattr(instance, "requests"):
                instance.requests.close()
        details = dict(product=asset["product"], network_bytes=instance.network_bytes,
                       network_tiles=instance.network_tiles, network_failures=instance.network_failures,
                       transport_status=dict(instance.routes), transport_failures=dict(instance.failures),
                       finite_points=int(np.isfinite(sample).sum()))
        if failed:
            details["error"] = "one or more original assets unavailable"
        routes.append(details)
        assert instance.local_tiles == 0 and instance.network_bytes <= CAP
        return sample, details

    return reader


def combine_august(new, original, area=3207.8956, n=165):
    """At a fixed score, dated counts combine without changing matching or ranking."""
    phase = "20200824"
    new["by_day"][phase] = original["by_day"][phase]
    for rule, point in new["points"].items():
        if point["days"][phase] != original["points"]["history"]["days"][phase]:
            raise ValueError("unexpected change in the inherited August baseline")
        point["days"][phase] = original["points"][rule]["days"][phase]
        tally = Counter()
        for observation in point["days"].values():
            tally.update(observation)
        tp = tally["tp"]
        fp = sum(tally[x] for x in ("explicit_nonship", "unmatched", "duplicate"))
        precision, recall = tp / (tp + fp), tp / n
        point.update(tp=tp, fp=fp, precision=precision, recall=recall,
                     accepted=bool(5 * tp >= 4 * n and tp >= 9 * fp and 1000 * fp <= area),
                     extra_per_1000_km2=1000 * fp / area, breakdown=dict(tally))
    return new


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    original = read(PREVIOUS / "results.json")
    protocol = sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest()
    prior = runpy.run_path(str(PREVIOUS / "study.py"))
    routes = []
    recovery_reader = reader_function(routes)

    def partial(day, zone, coords, inner, asset_api, scratch):
        if day == "20200824":
            return np.zeros((len(coords), 3), dtype=bool), dict(inherited_aggregate=True, finite=0)
        return prior["measure"](day, zone, coords, inner, {**asset_api, "read_asset": recovery_reader}, scratch)

    prior["run"].__globals__["measure"] = partial
    with TemporaryDirectory(prefix="west_two_key_recovery_", dir=args.data) as temp:
        folder = Path(temp)
        prior["run"](args.project, args.data, folder)
        lock = read(folder / "lock.json")
        result = combine_august(read(folder / "results.json"), original)
        lock.update(recovery_protocol=protocol)
        target = HERE / "lock.json"
        target.write_text(json.dumps(lock, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        result.update(recovery_protocol=protocol, lock_sha256=sha256(target.read_bytes()).hexdigest(),
                      original_august_aggregate_inherited=True, routes=routes)
        (HERE / "results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
