"""Bounded public-source availability check without publishing vessel rows."""
import csv
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
from pathlib import Path
from urllib.parse import quote
import zipfile

import pyarrow.parquet as parquet
import requests
from shapely.geometry import box, shape
import zstandard

HERE = Path(__file__).resolve().parent
CLOCK = datetime(2021, 11, 16, 5, 37, 19, 429000, tzinfo=timezone.utc)
BBOX = (-90.35339059, 29.07272636, -90.29231826, 29.12279159)
PORT = (-90.44, 28.95, -89.99, 29.26)
ERDDAP = "https://data.pmel.noaa.gov/pmel/erddap/tabledap/AIS2021_AIS.csvp"
OCM = "https://noaaocm.blob.core.windows.net/ais/csv2/csv2021/ais-2021-11-16.csv.zst"
AUTHOR = "https://zenodo.org/records/21936231/files/"
BUDGET = 7 * 1024 ** 2


class PublicReads:
    def __init__(self):
        self.session = requests.Session()
        self.session.auth = lambda request: request
        self.used = 0

    def head(self, url):
        with self.session.head(url, timeout=15, allow_redirects=False) as h:
            h.raise_for_status()
            return int(h.headers["Content-Length"]), h.headers.get("ETag")

    def get(self, url, cap, *, byte_range=None, size=None, tag=None):
        if cap <= 0 or cap >= BUDGET - self.used:
            raise ValueError("Request exceeds remaining AIS probe budget")
        heads = {"Accept-Encoding": "identity"}
        if byte_range is not None:
            start, end = byte_range
            heads["Range"] = f"bytes={start}-{end}"
            if tag:
                heads["If-Match"] = tag
        with self.session.get(url, headers=heads, stream=True, timeout=(12, 45), allow_redirects=False) as r:
            if byte_range is not None and (r.status_code != 206
               or r.headers.get("Content-Range") != f"bytes {start}-{end}/{size}"
               or (tag and tag != r.headers.get("ETag"))):
                raise ValueError(f"Server did not honor the requested byte range: {r.status_code}")
            body = r.raw.read(cap + 1)
            self.used += len(body)
            if len(body) > cap or (byte_range is not None and len(body) != cap):
                raise ValueError("Unexpected response length")
            return r.status_code, body


class RemoteZip:
    def __init__(self, access, url):
        self.http, self.url = access, url
        self.size, self.tag = access.head(url)
        self.pos = 0

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, pos, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + pos
        if not 0 <= self.pos <= self.size:
            raise OSError("Invalid ZIP seek")
        return self.pos

    def read(self, n=-1):
        length = self.size - self.pos if n < 0 else min(n, self.size - self.pos)
        if not length:
            return b""
        _, bits = self.http.get(self.url, length, byte_range=(self.pos, self.pos + length - 1),
                                 size=self.size, tag=self.tag)
        self.pos += length
        return bits


def spans(vessels):
    return {str(s): dict(any=sum(any(abs(d) <= s for d in v) for v in vessels.values()),
                         bracketed=sum(any(-s <= d <= 0 for d in v) and any(0 <= d <= s for d in v)
                                       for v in vessels.values()))
            for s in (15, 30, 60, 120, 180)}


def authority_probe(http, bounds, start, end):
    w, s, e, n = bounds
    query = (f"MMSI,time,Lat,Lon,SOG,COG,VesselType&time>=2021-11-16T{start}Z&time<=2021-11-16T{end}Z"
             f"&Lat>={s}&Lat<={n}&Lon>={w}&Lon<={e}")
    url = ERDDAP + "?" + quote(query, safe=",&=:-")
    status, body = http.get(url, 256000)
    vessels = {}
    if status == 200:
        rows = list(csv.reader(io.StringIO(body.decode("ISO-8859-1"))))
        assert rows[0][0] == "MMSI"
        for mmsi, stamp, *_ in rows[1:]:
            seconds = (datetime.fromisoformat(stamp.replace("Z", "+00:00")) - CLOCK).total_seconds()
            vessels.setdefault(mmsi, set()).add(seconds)
        nrows = len(rows) - 1
    elif status == 404 and b"nRows = 0" in body:
        nrows = 0
    else:
        raise ValueError(f"Unexpected NOAA PMEL status {status}")
    return dict(url=url, http=status, response_bytes=len(body), body_sha256=sha256(body).hexdigest(),
                reports=nrows, vessel_count=len(vessels), windows=spans(vessels),
                nearest_report_s=min((abs(d) for x in vessels.values() for d in x), default=None))


def official_archive(http):
    size, tag = http.head(OCM)
    prefix_size, tail_size = 262144, 65536
    _, first = http.get(OCM, prefix_size, byte_range=(0, prefix_size - 1), size=size, tag=tag)
    _, tail = http.get(OCM, tail_size, byte_range=(size - tail_size, size - 1), size=size, tag=tag)
    frame = zstandard.get_frame_parameters(first)
    decompressor = zstandard.ZstdDecompressor().decompressobj()
    decoded = decompressor.decompress(first)
    lines = csv.DictReader(io.StringIO(decoded.rsplit(b"\n", 1)[0].decode("utf-8-sig")))
    times = [line["base_date_time"] for line in lines]
    return dict(body_bytes=size, etag=tag, prefix_bytes=prefix_size, tail_bytes=tail_size,
                prefix_rows=len(times), prefix_time_min=min(times), prefix_time_max=max(times),
                first_frame_eof_in_prefix=decompressor.eof, frame_declared_uncompressed_bytes=frame.content_size,
                checksum_present=frame.has_checksum, standard_zstd_seekable_footer=tail[-4:] == bytes.fromhex("b1ea928f"),
                whole_day_downloaded=False)


def author_archive(http):
    asset = RemoteZip(http, AUTHOR + "national_port_ais_2021.zip")
    start = http.used
    with zipfile.ZipFile(asset) as zipped:
        matching = [m for m in zipped.infolist() if m.filename.endswith(".parquet")
                    and ("20211116" in m.filename or "2021-11-16" in m.filename or "2021_11_16" in m.filename)]
        if len(matching) != 1:
            candidates = [x.filename for x in zipped.infolist() if "/11/" in x.filename or "2021-11" in x.filename]
            raise ValueError(f"Unexpected author day member: {len(matching)}; naming examples {candidates[:4]}")
        member = matching[0]
        payload = zipped.read(member)
    transfer = http.used - start
    data = parquet.ParquetFile(io.BytesIO(payload))
    names = {k.casefold(): k for k in data.schema.names}

    def field(wanted):
        return next(names[k] for k in wanted.split() if k in names)

    lat, lon, area = field("latitude lat"), field("longitude lon"), field("port_complex_id port_id port_complex")
    table = data.read(columns=[lon, lat, area]).to_pydict()
    w, s, e, n = BBOX
    filtered = sum(w <= x <= e and s <= y <= n for x, y in zip(table[lon], table[lat], strict=True))
    areas = sorted(set(table[area]) - {None})
    request_url = AUTHOR + "port_areas_usace.geojson"
    status, body = http.get(request_url, 3400000)
    assert status == 200
    geometry = json.loads(body)
    overlap = [f for f in geometry["features"] if shape(f["geometry"]).intersects(box(*BBOX))]
    return dict(whole_zip_bytes=asset.size, member=member.filename, member_zip_bytes=member.compress_size,
                member_unpacked_parquet_bytes=len(payload), zip_total_range_bytes=transfer, member_crc32=f"{member.CRC:08x}",
                member_rows=data.metadata.num_rows, bbox_rows_whole_day=filtered, day_port_complexes=areas,
                boundary_bytes=len(body), boundary_features=len(geometry["features"]), boundary_bbox_intersections=len(overlap))


def run():
    http = PublicReads()
    checks = {}
    for name, bounds, start, end in [
        ("intersection", BBOX, "05:34:19.429", "05:40:19.429"),
        ("wider_port", PORT, "05:34:19.429", "05:40:19.429"),
        ("wider_time_control", PORT, "04:30:00", "06:30:00"),
    ]:
        checks[name] = authority_probe(http, bounds, start, end)
    archive = official_archive(http)
    try:
        author = author_archive(http)
    finally:
        http.session.close()
    report = dict(clock_utc=CLOCK.isoformat(), intersection_bbox=BBOX, broader_test_bbox=PORT,
                  pmel=checks, noaa_archive=archive, author_panel=author,
                  bounded_response_bytes=http.used, vessel_rows_persisted=False, scene_scores_read=False)
    (HERE / "availability.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("bounded AIS responses", http.used, "author rows in box", author["bbox_rows_whole_day"])


if __name__ == "__main__":
    run()
