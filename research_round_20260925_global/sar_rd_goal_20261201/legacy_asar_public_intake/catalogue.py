"""Query official legacy ESA raw metadata and verify bounded access headers."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from zipfile import ZipFile

import requests
from shapely.geometry import Point, Polygon

ESA = "https://esar-ds.eo.esa.int"
PORTS = {
    "san_francisco_bay": ((37.72, -122.46, 37.92, -122.20), (-122.336, 37.810)),
    "long_beach": ((33.68, -118.25, 33.77, -118.10), (-118.186, 33.715)),
    "newark": ((40.62, -74.18, 40.73, -74.05), (-74.130, 40.682)),
}
COLLECTIONS = ("ASA_IM__0P_Scenes", "SAR_IM__0P_Scenes")
START, STOP = "2009-01-01", "2012-04-08"
MAX_META = 512 * 1024
NOAA = "https://coast.noaa.gov/htdata/CMSP/AISDataHandler/2010/index.html"


def limited_body(response):
    data = bytearray()
    for chunk in response.iter_content(chunk_size=8192):
        if len(data) + len(chunk) > MAX_META:
            raise ValueError("metadata response above registered maximum")
        data.extend(chunk)
    return data.decode("utf-8-sig")


def summarize_link(uri):
    parsed = urlsplit(uri)
    return {"host": parsed.hostname, "path": parsed.path}


def catalogue(collection, port):
    bbox, position = PORTS[port]
    uri = f"{ESA}/socat/{collection}/search"
    settings = {"service": "SimpleOnlineCatalogue", "version": "1.2", "request": "search",
                "format": "text/tab-separated-values", "pageCount": "5",
                "query.beginAcquisition.start": START, "query.beginAcquisition.stop": STOP}
    settings.update({"query.footprint." + k: v for k, v in zip(("minlat", "minlon", "maxlat", "maxlon"), bbox)})
    with requests.post(uri, data=settings, stream=True, allow_redirects=False, timeout=(6, 16)) as r:
        r.raise_for_status()
        if not r.headers.get("Content-Type", "").startswith("text/tab-separated-values"):
            raise ValueError("catalogue did not return the requested TSV")
        body = limited_body(r)
    table = list(csv.DictReader(io.StringIO(body), delimiter="\t"))
    records = {}
    for row in table:
        u = urlsplit(row["productURI"])
        if u.scheme != "https" or u.netloc != urlsplit(ESA).netloc or not u.path.startswith(f"/oads/data/{collection}/"):
            raise ValueError("catalogue delivery link outside the declared ESA collection")
        ll = list(map(float, row["footprint"].split()))
        geometry = Polygon(list(zip(ll[1::2], ll[::2])))
        if geometry.is_valid and geometry.covers(Point(*position)):
            fields = ("productId", "productURI", "beginAcquisition", "endAcquisition",
                      "platformShortName", "instrumentShortName", "orbitNumber", "polarisationChannels")
            copy = {k: row[k] for k in fields}
            if records.setdefault(copy["productId"], copy) != copy:
                raise ValueError("immutable product ID has conflicting metadata")
    records = sorted(records.values(), key=lambda row: (row["beginAcquisition"], row["productId"]))
    selected = records if port == "newark" else records[:1]
    return {"state": "catalogue_read", "rows_received": len(table), "covers_port_check_point": len(records),
            "distinct_days_covering_point": len({x["beginAcquisition"][:10] for x in records}), "selected": selected}


def probe(uri):
    # Check only the status and headers. Do not follow an authentication redirect or consume raw body.
    with requests.get(uri, headers={"Range": "bytes=0-0", "Accept-Encoding": "identity"}, stream=True,
                      allow_redirects=False, timeout=(6, 14)) as r:
        return {"http_status": r.status_code, "content_range": r.headers.get("Content-Range"),
                "location": summarize_link(r.headers["Location"]) if r.headers.get("Location") else None,
                "waveform_body_read": False}


def noaa_index():
    from html.parser import HTMLParser

    class Links(HTMLParser):
        def __init__(self):
            super().__init__()
            self.targets = []

        def handle_starttag(self, element, attrs):
            u = dict(attrs).get("href", "")
            if element == "a" and (u.lower().endswith(".zip") or "2010" in u):
                self.targets.append(u)

    with requests.get(NOAA, timeout=(5, 12), stream=True, allow_redirects=False) as r:
        r.raise_for_status()
        data = limited_body(r)
    parser = Links()
    parser.feed(data)
    matches = [urljoin(NOAA, u) for u in parser.targets if u.endswith("/Zone18_2010_07.zip")]
    access = [probe(u) for u in matches]
    metadata = [zip_directory(u, int(entry["content_range"].rsplit("/", 1)[1]))
                for u, entry in zip(matches, access, strict=True) if entry["http_status"] == 206]
    return {"listing_http_status": r.status_code, "candidate_july_zone18_member_links": matches,
            "list_links": len(parser.targets), "member_release": access, "directory": metadata,
            "ais_rows_read": False}


def zip_directory(uri, size):
    count = min(65536, size)
    start = size - count
    expected = f"bytes {start}-{size - 1}/{size}"
    headers = {"Range": f"bytes={start}-{size - 1}", "Accept-Encoding": "identity"}
    with requests.get(uri, headers=headers, stream=True, allow_redirects=False, timeout=(5, 12)) as r:
        if r.status_code != 206 or r.headers.get("Content-Range") != expected or int(r.headers["Content-Length"]) != count:
            raise ValueError("unexpected timestamp archive directory byte range")
        payload = r.raw.read(count)
        if len(payload) != count:
            raise ValueError("incomplete timestamp archive directory response")
        etag = r.headers.get("ETag")
    with ZipFile(io.BytesIO(payload)) as z:
        entries = [entry for entry in z.infolist() if not entry.is_dir()]
        biggest = max(entries, key=lambda v: v.compress_size)
        formats = Counter(Path(v.filename).suffix for v in entries)
        return {"range": expected, "etag": etag, "body_bytes": count, "member_count": len(entries),
                "extensions": dict(sorted(formats.items())), "largest_compressed_member_bytes": biggest.compress_size,
                "largest_member_extension": Path(biggest.filename).suffix,
                "largest_member_compression_type": biggest.compress_type, "opened_zip_members": 0}


def evidence():
    jobs = [(c, port) for c in COLLECTIONS for port in PORTS]

    def lookup(job):
        try:
            return catalogue(*job)
        except (requests.RequestException, ValueError) as e:
            return {"state": "catalogue_incomplete", "error_type": type(e).__name__}

    with ThreadPoolExecutor(max_workers=3) as pool:
        records = dict(zip([f"{c}/{p}" for c, p in jobs], pool.map(lookup, jobs)))
    for key, result in records.items():
        for row in result.get("selected", []):
            try:
                row["anonymous_delivery"] = probe(row["productURI"])
            except requests.RequestException as e:
                row["anonymous_delivery"] = {"error_type": type(e).__name__, "waveform_body_read": False}
    try:
        noaa = noaa_index()
    except (requests.RequestException, ValueError) as e:
        noaa = {"error_type": type(e).__name__, "ais_rows_read": False}
    return {"catalogue_time_filter": [START, STOP], "records": records, "noaa_2010_gdb_index": noaa,
            "native_windows_materialized": 0, "engineering_scoring_performed": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(evidence(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
