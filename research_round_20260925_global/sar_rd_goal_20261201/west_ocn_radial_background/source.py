"""Read only the selected VV member from anonymous CEDA Level-2 OCN products."""

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO, RawIOBase, SEEK_CUR, SEEK_END, SEEK_SET
import re
from zipfile import ZipFile

import numpy as np
import requests
from scipy.io import netcdf_file
from urllib3.exceptions import ProtocolError, ReadTimeoutError

PRODUCTS = {
    "20200719": (
        "S1B_IW_OCN__2SDV_20200719T055529_20200719T055554_022536_02AC5E_EB96",
        "S1B_IW_OCN__2SDV_20200719T055554_20200719T055619_022536_02AC5E_532C",
    ),
    "20200724": ("S1A_IW_OCN__2SDV_20200724T053002_20200724T053031_033592_03E4A8_C891",),
    "20200824": ("S1A_IW_OCN__2SDV_20200824T052155_20200824T052224_034044_03F3B6_0534",),
    "20200910": ("S1A_IW_OCN__2SDV_20200910T053004_20200910T053033_034292_03FC65_006B",),
}
CEDA = "https://dap.ceda.ac.uk/neodc/"
MAX_COMPRESSED_MEMBER_BYTES = 8 << 20
MAX_EXTRACTED_MEMBER_BYTES = 18 << 20
MAX_PRODUCT_BYTES = 8 << 20
RANGE_BLOCK_BYTES = 1 << 20


def archive_url(product):
    match = re.fullmatch(
        r"S1([AB])_IW_OCN__2SDV_(\d{4})(\d{2})(\d{2})T\d{6}_"
        r"\d{8}T\d{6}_\d{6}_[A-F0-9]{6}_[A-F0-9]{4}",
        product,
    )
    if not match:
        raise ValueError("Unexpected Sentinel-1 IW OCN product identifier")
    satellite, year, month, date = match.groups()
    return (
        f"{CEDA}sentinel1{satellite.lower()}/data/IW/L2_OCN/IPF_v3/"
        f"{year}/{month}/{date}/{product}.zip"
    )


def request_bytes(session, url, start, stop, size=None):
    data = bytearray()
    for attempts in range(1, 5):
        position = start + len(data)
        key = f"{position}-{stop - 1}"
        try:
            response = session.get(
                url, params={"ocn_range": key},
                headers={"Range": f"bytes={key}", "Accept-Encoding": "identity", "Connection": "close"},
                stream=True, timeout=(8, 25), allow_redirects=False,
            )
        except (requests.ConnectionError, requests.Timeout):
            continue
        with response:
            prefix = f"bytes {key}/"
            observed = response.headers.get("Content-Range", "")
            if response.status_code != 206 or not observed.startswith(prefix):
                raise ValueError(f"Non-partial CEDA response {response.status_code}: {url}")
            total = int(observed.removeprefix(prefix))
            if size is not None and size != total:
                raise ValueError("CEDA changed the object size during read")
            size = total
            while start + len(data) < stop:
                try:
                    body = response.raw.read(min(16 << 10, stop - start - len(data)))
                except (ProtocolError, ReadTimeoutError):
                    break
                if not body:
                    break
                data.extend(body)
        if len(data) == stop - start:
            return bytes(data), total, attempts
    raise ValueError(f"Incomplete CEDA partial body after four continuations: {url}")


def fetch_block(url, size, left, right):
    with requests.Session() as session:
        session.trust_env = False
        return request_bytes(session, url, left, right, size)


class RangeZip(RawIOBase):
    def __init__(self, session, url, size):
        self.session, self.url, self.size = session, url, size
        self.position = self.bytes = self.requests = 0

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=SEEK_SET):
        pick = {SEEK_SET: 0, SEEK_CUR: self.position, SEEK_END: self.size}[whence] + offset
        if not 0 <= pick <= self.size:
            raise ValueError("Invalid ZIP offset")
        self.position = pick
        return pick

    def read(self, length=-1):
        stop = self.size if length < 0 else min(self.size, self.position + length)
        count = stop - self.position
        if not count:
            return b""
        if self.bytes + count + 32 > MAX_PRODUCT_BYTES:
            raise ValueError("Selected ZIP ranges exceed the per-product budget")
        if count <= RANGE_BLOCK_BYTES:
            raw, _, requests_made = request_bytes(self.session, self.url, self.position, stop, self.size)
        else:
            with ThreadPoolExecutor(max_workers=4) as executor:
                jobs = [
                    executor.submit(
                        fetch_block, self.url, self.size, left, min(stop, left + RANGE_BLOCK_BYTES)
                    )
                    for left in range(self.position, stop, RANGE_BLOCK_BYTES)
                ]
                chunks = [job.result() for job in jobs]
            raw = b"".join(chunk[0] for chunk in chunks)
            requests_made = sum(chunk[2] for chunk in chunks)
        self.position = stop
        self.bytes += count
        self.requests += requests_made
        return raw


def read_member(product):
    url = archive_url(product)
    with requests.Session() as session:
        session.trust_env = False
        prefix, size, requests_made = request_bytes(session, url, 0, 32)
        if not prefix.startswith(b"PK\x03\x04"):
            raise ValueError("CEDA object is not a ZIP")
        record = RangeZip(session, url, size)
        with ZipFile(record) as archive:
            candidates = [
                item for item in archive.infolist()
                if re.fullmatch(r"s1[ab]-iw-ocn-vv-.*\.nc", item.filename.split("/")[-1])
            ]
            if len(candidates) != 1:
                raise ValueError("Expected exactly one VV OCN NetCDF member")
            item = candidates[0]
            if item.compress_size > MAX_COMPRESSED_MEMBER_BYTES or item.file_size > MAX_EXTRACTED_MEMBER_BYTES:
                raise ValueError("Selected VV member exceeds the budget")
            payload = archive.read(item)
    if payload[:4] not in (b"CDF\x01", b"CDF\x02"):
        raise ValueError("Selected member is not classic NetCDF")
    return payload, {
        "public_zip": url,
        "zip_size": size,
        "read_bytes": record.bytes + 32,
        "range_requests": record.requests + requests_made,
        "member": item.filename.split("/")[-1],
        "member_bytes_compressed": item.compress_size,
        "member_bytes_extracted": item.file_size,
    }


def attribute(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value.item() if isinstance(value, np.generic) else value


def read_variables(product, names):
    payload, receipt = read_member(product)
    values, specs = {}, {}
    with netcdf_file(BytesIO(payload), mmap=False) as dataset:
        for name, variable in dataset.variables.items():
            if not name.startswith("rvl"):
                continue
            specs[name] = {
                "shape": list(variable.shape),
                "dimensions": list(variable.dimensions),
                "units": attribute(getattr(variable, "units", None)),
                "description": attribute(getattr(variable, "long_name", None)),
                "fill_value": attribute(getattr(variable, "_FillValue", None)),
            }
            if name not in names:
                continue
            raw = np.asarray(variable.data)
            values[name] = raw.astype(np.float32)
            for key in ("_FillValue", "missing_value"):
                if hasattr(variable, key):
                    values[name][raw == getattr(variable, key)] = np.nan
            values[name] *= getattr(variable, "scale_factor", 1.0)
            values[name] += getattr(variable, "add_offset", 0.0)
    return values, specs, receipt
