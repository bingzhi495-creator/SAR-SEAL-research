"""One-shot, in-memory parallel sampling of public Sentinel-1 GRD blocks."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.client import HTTPException, IncompleteRead
from pathlib import Path
import re
import sys
from urllib.error import URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "west_grd_novelty"))
from raster import BYTE_LIMIT, GRD, HOST, inverse_utm, ordinary_file

WORKERS = 6
GEOMETRY_BATCH = 65536


@dataclass(frozen=True)
class Interval:
    tile: int
    start: int
    size: int


def planned_prefix(intervals, remaining):
    """Select whole tile requests deterministically in tile-index order."""
    selected = []
    for interval in intervals:
        if interval.size > remaining:
            break
        selected.append(interval)
        remaining -= interval.size
    return selected


def fetch_range(url, interval):
    """Read at most the declared tile's bytes, returning actual bytes on a short read."""
    low = interval.start
    high = low + interval.size - 1
    query = urlencode({"range_block": f"{low}-{high}"})
    request = Request(f"{url}?{query}", headers={"Range": f"bytes={low}-{high}",
                                               "Accept-Encoding": "identity"})
    count = 0
    try:
        with urlopen(request, timeout=25) as reply:
            target = urlsplit(reply.geturl())
            content_range = reply.headers.get("Content-Range", "")
            match = re.fullmatch(fr"bytes {low}-{high}/(\d+)", content_range)
            if (target.scheme != "https" or target.netloc != HOST or reply.status != 206
                    or not match or high >= int(match[1])
                    or int(reply.headers.get("Content-Length", interval.size)) != interval.size):
                return None, count
            try:
                body = reply.read(interval.size)
            except IncompleteRead as error:
                return None, len(error.partial)
            count = len(body)
            return (body if count == interval.size else None), count
    except (URLError, TimeoutError, ValueError, OSError, HTTPException):
        return None, count


class FastGRD(GRD):
    """Use the original GRD power decoder with a per-image parallel read manifest.

    Instantiate once for each measurement and pass its whole query array to points.
    Ordinary archive files are read in place. Network bodies are held one batch at
    a time and returned as sampled values only.
    """

    def __init__(self, product, measurement_url, annotation_url, zone, local_root, fetch=False,
                 max_network_bytes=BYTE_LIMIT):
        self._packet = None
        self._used = False
        super().__init__(product, measurement_url, annotation_url, zone, local_root, fetch=fetch,
                         max_network_bytes=max_network_bytes)
        self.receipt = {}

    def _request(self, url, limit, start=None):
        if self._packet is None:
            return super()._request(url, limit, start)
        start_read, size, body = self._packet
        if (start_read, size) != (start, limit):
            raise ValueError("Decoder requested a range outside the one-shot manifest")
        return body

    def _sample_indices(self, points):
        xy = points.reshape(-1, 2)
        groups = []
        for start in range(0, len(xy), GEOMETRY_BATCH):
            batch = xy[start:start + GEOMETRY_BATCH]
            real = np.flatnonzero(np.isfinite(batch).all(axis=1))
            rr = self.geometry.pixel(inverse_utm(batch[real], self.zone))
            good = np.isfinite(rr).all(axis=1)
            y, x = np.rint(rr[good]).astype(int).T
            yy, xx = y % self.tile_height, x % self.tile_width
            supported = ((y >= 3) & (y < self.height - 3) & (x >= 3) & (x < self.width - 3)
                         & (yy >= 3) & (yy < self.tile_height - 3)
                         & (xx >= 3) & (xx < self.tile_width - 3))
            tile = (y[supported] // self.tile_height) * self.tile_cols + x[supported] // self.tile_width
            ids = start + real[good][supported]
            groups.append(np.column_stack((tile, ids, yy[supported], xx[supported])))
        return np.concatenate(groups) if groups else np.empty((0, 4), dtype=int)

    def points(self, east_north):
        points = np.asarray(east_north, dtype=float)
        if points.ndim == 0 or points.shape[-1] != 2:
            raise ValueError("Pass a last dimension of [easting, northing]")
        if self._used:
            raise RuntimeError("Use a fresh GRD instance for a separate measurement")
        self._used = True
        result = np.full(points.size // 2, np.nan, dtype=np.float32)
        plan = self._sample_indices(points)
        plan = plan[np.argsort(plan[:, 0], kind="stable")]
        starts = np.r_[0, np.flatnonzero(np.diff(plan[:, 0])) + 1, len(plan)]
        required = {}
        for a, b in zip(starts[:-1], starts[1:], strict=True):
            if a != b:
                required[int(plan[a, 0])] = plan[a:b, 1:]
        local, missing, empty = [], [], 0
        for index in required:
            size = self.page.databytecounts[index]
            if size <= 0:
                empty += 1
                continue
            if ordinary_file(self.folder / f"{index}.deflate") is not None:
                local.append(index)
                continue
            missing.append(Interval(index, self.page.dataoffsets[index], size))
        initial_bytes = self.network_bytes
        network = planned_prefix(missing, self.max_network_bytes - initial_bytes) if self.fetch else []
        declared = sum(r.size for r in network)
        assert initial_bytes + declared <= self.max_network_bytes
        # Scope of this temporary stub is the one-shot decoder. It prevents any
        # fallback network call if an ordinary file disappeared after preflight.
        self._packet = (None, None, None)
        try:
            for index in local:
                self._store(result, required[index], self.tile(index))
            if network:
                with ThreadPoolExecutor(max_workers=WORKERS) as pool:
                    for i in range(0, len(network), WORKERS):
                        batch = network[i:i + WORKERS]
                        jobs = [pool.submit(fetch_range, self.measurement, span) for span in batch]
                        for span, job in zip(batch, jobs, strict=True):
                            body, count = job.result()
                            self.network_bytes += count
                            if body is None:
                                self.network_failures += 1
                                continue
                            self._packet = (span.start, span.size, body)
                            self._store(result, required[span.tile], self.tile(span.tile))
        finally:
            self._packet = None
            self._tiles.clear()
        assert self.network_bytes <= initial_bytes + declared
        self.receipt = dict(required_tiles=len(required), empty_declared_tiles=empty,
                            local_tiles=self.local_tiles, missing_tiles=len(missing),
                            network_requested_tiles=len(network), network_tiles=self.network_tiles,
                            network_failures=self.network_failures, network_bytes=self.network_bytes,
                            metadata_network_bytes=initial_bytes, requested_tile_bytes=declared,
                            missing_declared_bytes=sum(r.size for r in missing),
                            unrequested_missing_tiles=len(missing) - len(network),
                            finite_points=int(np.isfinite(result).sum()))
        return result.reshape(points.shape[:-1])

    @staticmethod
    def _store(result, plan, power):
        if power is not None:
            index, y, x = plan.T
            result[index] = power[y, x]
