#!/usr/bin/env python3
"""Query the public aerial GeoPackage spatial index with authorized HTTP ranges."""
import argparse
from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
import json

from pathlib import Path

import struct
from zoneinfo import ZoneInfo

import apsw
from pyproj import Transformer
import requests
from shapely.geometry import Point, shape
from shapely.ops import transform

CATALOG = "https://basisdata.nl/hwh-stereo/2025/Stereo/2025_beeldmiddenoverzicht.gpkg"
OBJECT_BYTES = 79_286_272
BLOCK = 16_384
CAP_BLOCKS = 100
MARGIN_METERS = 2000


class HttpPageFile:
    def __init__(self):
        self.pages = {}
        self.receipts = []
        self.session = requests.Session()
        self.session.auth = lambda request: request
        self.etag = None

    def xRead(self, amount, offset):
        end = offset + amount
        blobs = []
        for block in range(offset // BLOCK, (end - 1) // BLOCK + 1):
            if block not in self.pages:
                self.load_page(block)
            blobs.append(self.pages[block])
        leading = offset % BLOCK
        return b"".join(blobs)[leading:leading + amount]

    def load_page(self, block):
        if len(self.pages) >= CAP_BLOCKS:
            raise RuntimeError("The predeclared 1.64 MB database-read ceiling was reached")
        lo = block * BLOCK
        hi = min(lo + BLOCK, OBJECT_BYTES) - 1
        headers = {"Range": f"bytes={lo}-{hi}", "Accept-Encoding": "identity"}
        if self.etag:
            headers["If-Match"] = self.etag
        with self.session.get(CATALOG, headers=headers, stream=True, timeout=(10, 12)) as response:
            r = f"bytes {lo}-{hi}/{OBJECT_BYTES}"
            if response.status_code != 206 or response.headers.get("Content-Range") != r:
                raise ValueError("Server declined byte range or the official object version changed")
            this_etag = response.headers.get("ETag")
            if self.etag and this_etag != self.etag:
                raise ValueError("Source changing during the spatial index read")
            if not self.etag:
                self.etag = this_etag
            buf = response.raw.read(hi - lo + 2, decode_content=True)
        if len(buf) != hi - lo + 1:
            raise ValueError("Network reply size differs from the authorized range")
        self.pages[block] = buf
        self.receipts.append({"range": r, "bytes": len(buf), "sha256": sha256(buf).hexdigest()})

    def xClose(self):
        self.session.close()

    def xFileSize(self):
        return OBJECT_BYTES

    def xLock(self, level):
        return None

    def xUnlock(self, level):
        return None

    def xCheckReservedLock(self):
        return False

    def xFileControl(self, operation, pointer):
        return False

    def xSectorSize(self):
        return 4096

    def xDeviceCharacteristics(self):
        return apsw.SQLITE_IOCAP_IMMUTABLE


class PublicReadOnly(apsw.VFS):
    def __init__(self):
        super().__init__("official-geo-ranges", "")
        self.remote = HttpPageFile()

    def xOpen(self, name, flags):
        if not flags[0] & apsw.SQLITE_OPEN_MAIN_DB:
            raise ValueError("Only the readonly published main file is available")
        flags[1] = apsw.SQLITE_OPEN_READONLY | apsw.SQLITE_OPEN_MAIN_DB
        return self.remote


def get_footprints(previous):
    to = Transformer.from_crs(4326, 28992, always_xy=True).transform
    products = []
    for case in previous["rotterdam_native_bytes_control"]:
        with requests.Session() as session:
            session.auth = lambda r: r
            with session.get(case["radar_sidecar"], stream=True, timeout=(10, 12)) as response:
                response.raise_for_status()
                raw = response.raw.read(22001, decode_content=True)
                info = json.loads(raw)
        if len(raw) > 22000:
            raise ValueError("STAC metadata exceeded the declared budget")
        foot = transform(to, shape(info["geometry"]))
        products.append((datetime.fromisoformat(case["radar_center_utc"].replace("Z", "+00:00")),
                         foot, {"source": case["radar_sidecar"], "bytes": len(raw),
                                "sha256": sha256(raw).hexdigest()}))
    return products


def get_exposures(db, table, index, bbox, fields, footprints):
    # Validate all dynamic identifiers against actual fixed GeoPackage metadata.
    cols = ["id", "geom"]
    cols.extend(("opnamedatum", "opnametijdstip") if "opnamedatum" in fields
                else ("opname_datum", "opname_tijdstip"))
    if any(c not in fields for c in cols):
        raise ValueError("The published acquisition columns need explicit interpretation")
    if not all(x.replace("_", "").isalnum() for x in (table, index)):
        raise ValueError("Unexpected GeoPackage table names")
    minx, miny, maxx, maxy = bbox
    spatial = f'SELECT id,minx,maxx,miny,maxy FROM "{index}" WHERE minx <= ? AND maxx >= ? AND miny <= ? AND maxy >= ?'
    ids = [key for key, left, right, bottom, top in db.execute(spatial, (maxx, minx, maxy, miny))
           if any(f.distance(Point((left+right)/2, (bottom+top)/2)) <= MARGIN_METERS + 1
                  for f in footprints)]
    if len(ids) > 5000:
        raise ValueError("Local candidate inventory exceeds the explicit geometry budget")
    result = []
    for chunk in range(0, len(ids), 500):
        block = sorted(ids)[chunk:chunk + 500]
        marks = ", ".join(["?"] * len(block))
        q = f'SELECT {cols[2]},{cols[3]},geom FROM "{table}" WHERE id IN ({marks})'
        for date, time, geom in db.execute(q, block):
            if not (date and time and geom):
                raise ValueError("An in-region exposure has missing date/time or geometry")
            if geom[:4] != b"GP\x00\x01":
                raise ValueError("Unknown GeoPackage endian/envelope layout")
            x, y = struct.unpack_from("<dd", geom, 13)
            stamp = datetime.fromisoformat(str(date)[:10] + "T" + str(time)[:8])
            result.append((stamp, Point(x, y)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior_receipt", type=Path)
    args = parser.parse_args()
    previous = json.loads(args.prior_receipt.read_text(encoding="utf-8"))
    products = get_footprints(previous)
    bbox = (min(f.bounds[0] for _, f, _ in products) - MARGIN_METERS - 1,
            min(f.bounds[1] for _, f, _ in products) - MARGIN_METERS - 1,
            max(f.bounds[2] for _, f, _ in products) + MARGIN_METERS + 1,
            max(f.bounds[3] for _, f, _ in products) + MARGIN_METERS + 1)
    vfs = PublicReadOnly()
    with closing(apsw.Connection("file:published_camera_index.gpkg?immutable=1&mode=ro",
                         flags=apsw.SQLITE_OPEN_URI | apsw.SQLITE_OPEN_READONLY, vfs="official-geo-ranges")) as db:
        db.execute("PRAGMA query_only=ON")
        table, geomfield, geomtype, epsg, _, _ = db.execute("SELECT * FROM gpkg_geometry_columns").fetchone()
        if geomfield != "geom" or geomtype != "POINT" or epsg != 28992:
            raise ValueError("The official geometry is no longer the expected RD New camera point")
        rtree = "rtree_" + table + "_" + geomfield
        fields = {i[1] for i in db.execute(f'PRAGMA table_info("{table}")')}
        positions = get_exposures(db, table, rtree, bbox, fields, [f for _, f, _ in products])

    audits = []
    for utc, footprint, source in products:
        nearby = [(t, footprint.distance(p)) for t, p in positions]
        chosen = [t for t, d in nearby if d <= MARGIN_METERS]
        outcome = {"radar_utc": utc.isoformat(), "source": source, "in_2_km": len(chosen),
                   "in_footprint": sum(d == 0 for _, d in nearby),
                   "earliest_calendar_date_in_2_km": min(chosen).date().isoformat() if chosen else None,
                   "latest_calendar_date_in_2_km": max(chosen).date().isoformat() if chosen else None}
        for label, tz in (("utc", timezone.utc), ("netherlands_civil", ZoneInfo("Europe/Amsterdam"))):
            offset = [abs((t.replace(tzinfo=tz) - utc).total_seconds()) for t in chosen]
            outcome[label] = {"within_60_seconds": sum(t <= 60 for t in offset),
                              "closest_seconds": min(offset) if offset else None,
                              "same_date": sum(t.date() == utc.astimezone(tz).date() for t in chosen)}
        audits.append(outcome)
    print(json.dumps({"source": CATALOG, "etag": vfs.remote.etag, "scope": "optical exposure centers",
                      "original_object_bytes": OBJECT_BYTES, "response_ranges": vfs.remote.receipts,
                      "bytes_transferred": sum(r["bytes"] for r in vfs.remote.receipts),
                      "candidate_camera_positions": len(positions), "analysis": audits},
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()



