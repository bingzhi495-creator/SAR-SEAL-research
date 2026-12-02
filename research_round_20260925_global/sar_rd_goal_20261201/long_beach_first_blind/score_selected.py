"""Independently score the fixed search on a bounded, cargo/tanker-only AIS release."""
from io import BytesIO, RawIOBase, SEEK_CUR, SEEK_END, SEEK_SET
from zipfile import ZipFile

import pandas as pd
import pyarrow.parquet as parquet
import requests

from score import score


URL = "https://zenodo.org/api/records/22169952/files/national_port_ais_2025.zip/content"
SIZE = 490136859
LIMIT = 6 * 1024 * 1024
FILE = "year=2025/month=01/pings_2025-01-09.parquet"
SOURCE_DAY = "ais-2025-01-09.csv.zst"
COLS = ("mmsi", "timestamp", "lon", "lat", "vessel_type", "source_file")


class Ranges(RawIOBase):
    def __init__(self, session):
        super().__init__()
        self.session = session
        self.position = self.transferred = 0
        self.etag = None

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=SEEK_SET):
        beginnings = {SEEK_SET: 0, SEEK_CUR: self.position, SEEK_END: SIZE}
        self.position = beginnings[whence] + offset
        if not 0 <= self.position <= SIZE:
            raise ValueError("Invalid archive offset")
        return self.position

    def read(self, length=-1):
        start = self.position
        stop = SIZE if length < 0 else min(start + length, SIZE)
        requested = stop - start
        if not requested:
            return b""
        if self.transferred + requested > LIMIT:
            raise ValueError("Archive read exceeds the verified memory budget")
        byte_range = f"{start}-{stop - 1}"
        headers = {"Range": f"bytes={byte_range}", "Accept-Encoding": "identity"}
        with self.session.get(URL, params={"range_key": byte_range}, headers=headers, stream=True,
                              timeout=(12, 35), allow_redirects=False) as res:
            res.raise_for_status()
            assert res.status_code == 206 and res.headers["Content-Range"] == f"bytes {byte_range}/{SIZE}"
            value = res.headers.get("ETag")
            if value and self.etag:
                assert value == self.etag
            self.etag = value or self.etag
            data = res.raw.read(requested + 1)
        assert len(data) == requested
        self.transferred += requested
        self.position = stop
        return data


def selected(midpoint, bounds):
    with requests.Session() as session:
        session.trust_env = False
        ranges = Ranges(session)
        with ZipFile(ranges) as archive:
            packed = archive.getinfo(FILE)
            assert packed.CRC == 0x30760923 and packed.compress_size == 1191386
            data = parquet.read_table(BytesIO(archive.read(packed)), columns=list(COLS)).to_pandas()
    assert len(data) == 115672 and set(data.source_file) == {SOURCE_DAY}
    t = pd.to_datetime(data.timestamp, utc=True)
    assert (t == t.dt.floor("s")).all()
    seconds = (t - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
    west, south, east, north = bounds
    keep = seconds.between(midpoint - 180, midpoint + 180)
    keep &= data.lon.between(west - .025, east + .025) & data.lat.between(south - .025, north + .025)
    rows = [(key, sec, float(x), float(y), int(code)) for key, sec, x, y, code in zip(
        data.mmsi[keep], seconds[keep], data.lon[keep], data.lat[keep], data.vessel_type[keep], strict=True)]
    assert all(70 <= row[-1] <= 89 for row in rows)
    return rows, dict(source=URL, dataset_doi="10.5281/zenodo.22169952",
                      member=FILE, member_zip_crc32=f"{packed.CRC:08x}", transferred_bytes=ranges.transferred,
                      complete_selected_member_rows=len(data), retained_locally=len(rows),
                      original_source_day=SOURCE_DAY, archive_range_etag=ranges.etag,
                      scope="Processed cargo and tanker subset in the published port panel",
                      full_official_day_read=False, formal_confirmation_scored=False)


if __name__ == "__main__":
    score(selected, archive_name="selected_archive.json", result_name="selected_results.json")
