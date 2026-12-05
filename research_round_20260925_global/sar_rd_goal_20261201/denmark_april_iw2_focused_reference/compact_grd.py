"""Reconstruct the registered GRD geometry from bounded official XML ranges."""

from hashlib import sha256
import re
from xml.etree import ElementTree as ET

import numpy as np
import requests


HEAD = 16 << 10
TAIL = 192 << 10


def byte_span(url, first, last):
    limit = last - first + 1
    headers = {"Range": f"bytes={first}-{last}", "Accept-Encoding": "identity"}
    with requests.Session() as session:
        session.auth = lambda request: request
        with session.get(url, params={"compact_grd_range": f"{first}-{last}"}, headers=headers,
                         timeout=(8, 24), stream=True, allow_redirects=False) as response:
            m = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
            if (response.status_code != 206 or not m or (int(m[1]), int(m[2])) != (first, last)
                    or response.headers.get("Content-Encoding", "identity") != "identity"):
                raise ValueError(f"The public GRD annotation did not return exact bytes {first}–{last}")
            body = response.raw.read(limit + 1)
            if len(body) != limit:
                raise ValueError("Truncated or oversized public annotation response")
            return body, dict(bytes=len(body), total=int(m[3]), etag=response.headers.get("ETag"),
                              sha256=sha256(body).hexdigest())


def compact_xml(url, polarization):
    head, h = byte_span(url, 0, HEAD - 1)
    if h["total"] <= HEAD + TAIL:
        raise ValueError("Unexpected compact annotation overlap")
    tail, t = byte_span(url, h["total"] - TAIL, h["total"] - 1)
    if (h["total"], h["etag"]) != (t["total"], t["etag"]) or not h["etag"]:
        raise ValueError("The annotation changed between its two byte ranges")
    header = re.search(rb"<adsHeader>.*?</adsHeader>", head, re.S)
    grid = re.search(rb'<geolocationGridPointList count="(\d+)">.*?</geolocationGridPointList>', tail, re.S)
    if header is None or grid is None:
        raise ValueError("Public annotation slices omit the packet identity or the complete geolocation grid")
    identity = ET.fromstring(header[0])
    fields = ("missionId", "productType", "mode", "absoluteOrbitNumber", "missionDataTakeId", "polarisation")
    if tuple(identity.findtext(key) for key in fields) != ("S1A", "GRD", "IW", "53265", "423097", polarization):
        raise ValueError("Public GRD annotation identity mismatch")
    points = ET.fromstring(grid[0])
    if len(points) != int(grid[1]):
        raise ValueError("Incomplete public GRD annotation tiepoints")
    shape = [1 + max(int(p.findtext(field)) for p in points) for field in ("line", "pixel")]
    dims = f"<numberOfLines>{shape[0]}</numberOfLines><numberOfSamples>{shape[1]}</numberOfSamples>".encode()
    result = b"<product>" + header[0] + dims + grid[0] + b"</product>"
    return result, {"head": h, "tail": t}


def compact_reader(ordinary_reader):
    class CompactReader(ordinary_reader):
        def _metadata(self, name, url, limit, start=None):
            if name.endswith(".xml"):
                blob, self.annotation_ranges = compact_xml(url, self.polarization)
                self.network_bytes += HEAD + TAIL
                return blob
            return super()._metadata(name, url, limit, start)

        def sample(self, positions):
            tag = self.page.tags.get(33922)
            if tag is None:
                raise ValueError("Missing independent COG geolocation tiepoint tag")
            tiff = np.asarray(tag.value, dtype=float).reshape(-1, 6)[:, [1, 0, 4, 3]]
            tiff = tiff[np.lexsort((tiff[:, 1], tiff[:, 0]))]
            rows, cols = np.meshgrid(self.geometry.rows, self.geometry.cols, indexing="ij")
            official = np.column_stack((rows.ravel(), cols.ravel(), self.geometry.latlon.reshape(-1, 2)))
            if tiff.shape != official.shape or not np.array_equal(tiff[:, :2], official[:, :2]):
                raise ValueError("COG tiepoint rows and columns differ from the official annotation grid")
            gap = float(np.max(np.abs(tiff[:, 2:] - official[:, 2:])))
            if gap > 1e-6:
                raise ValueError(f"COG and official annotation coordinates differ by {gap} degrees")
            values = super().sample(positions)
            self.receipt.update(annotation_ranges=self.annotation_ranges,
                                matched_tiepoints=len(tiff), max_tiepoint_difference_deg=gap)
            return values

    return CompactReader
