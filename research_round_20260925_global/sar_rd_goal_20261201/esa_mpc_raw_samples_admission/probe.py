"""Read the public SAR MPC archive directory and a bounded original IW measurement prefix."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from io import SEEK_CUR, SEEK_END, SEEK_SET, RawIOBase
import json
from pathlib import Path
import re
from struct import unpack_from
from urllib.parse import urlsplit, urlunsplit
import zlib
from zipfile import ZipFile

import requests


MPC = "https://sar-mpc.eu/test-data-sets/"
LINKS = (
    "https://sar-mpc.eu/files/S1A_RAW_Decoding_sample_20200608.zip",
    "https://sar-mpc.eu/files/S1B_RAW_Decoding_sample_20200615.zip",
    "https://sentiwiki.copernicus.eu/__attachments/1673968/DI-MPC-TN-0474-S1-L0-DecodingPackage-v2.0-appendix.zip?inst-v=b25a68c2-6428-45aa-b041-a9f2e4456245",
    "https://sentiwiki.copernicus.eu/__attachments/a_f572669102367ee701c9d0dcb7a31856f75b36aa896a0d49719b6b6faafd27bb/DI-MPC-TN-0474-S1-L0-DecodingPackage-v2.0-appendix.zip",
)
V2_IW = "S1C_IW_RAW__0SDV_20260312T044558_20260312T044631_006726_00D957_D0EB"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
RAWPAT = re.compile(r"S1[ABCD]_[A-Z0-9]{2}_RAW__0S[A-Z]{2}_[0-9T]{15}_[0-9T]{15}_\d{6}_[0-9A-F]{6}_[0-9A-F]{4}")
DATA_SUFFIX = re.compile(r"-[hv][hv]-[a-f0-9t-]+\.dat\Z", re.IGNORECASE)
ISP_SYNC = bytes.fromhex("352ef853")


class PublicZip(RawIOBase):
    def __init__(self, url):
        super().__init__()
        self.url = url
        self.size = None
        self.position = 0
        self.receipts = []
        self.network_bytes = 0
        self.range(0, 4)

    def range(self, first, count, allow_unavailable=False):
        if count <= 0 or count > (768 << 10) - self.network_bytes:
            raise ValueError("Invalid or excessive anonymous ZIP range")
        last = first + count - 1
        for proxy in (True, False, True):
            with requests.Session() as session:
                session.trust_env = proxy
                session.auth = lambda request: request
                try:
                    with session.get(self.url, stream=True, timeout=(5, 12),
                                     headers={"Range": f"bytes={first}-{last}", "Accept-Encoding": "identity"}) as reply:
                        match = re.fullmatch(rf"bytes {first}-{last}/(\d+)", reply.headers.get("Content-Range", ""))
                        if reply.status_code != 206 or match is None:
                            if allow_unavailable:
                                return {"status": reply.status_code, "range_received": reply.headers.get("Content-Range")}
                            reply.raise_for_status()
                            raise ValueError("ZIP response lacks the requested exact range")
                        data = reply.raw.read(count + 1)
                        if len(data) != count:
                            raise ValueError("Exact range response byte count did not match")
                        archive_size = int(match[1])
                        if self.size is not None and archive_size != self.size:
                            raise ValueError("ZIP changed archive size between reads")
                        self.size = archive_size
                        self.network_bytes += len(data)
                        self.receipts.append({"offset": first, "bytes": count, "sha256": sha256(data).hexdigest()})
                        parsed = urlsplit(reply.url)
                        self.resolved_url = urlunsplit((parsed.scheme, parsed.hostname, parsed.path, '', ''))
                        return data
                except requests.RequestException as error:
                    failure = error
        raise ConnectionError(f"Public publisher ranged read failed: {type(failure).__name__}") from None

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=SEEK_SET):
        bases = {SEEK_SET: 0, SEEK_CUR: self.position, SEEK_END: self.size}
        target = bases[whence] + offset
        if not 0 <= target <= self.size:
            raise OSError("Invalid archive seek")
        self.position = target
        return target

    def read(self, count=-1):
        remaining = self.size - self.position
        actual_count = remaining if count < 0 else min(count, remaining)
        if not actual_count:
            return b""
        data = self.range(self.position, actual_count)
        self.position += len(data)
        return data


class ZipMemberView(PublicZip):
    """A byte-addressable stored ZIP member, using the outer proof and read cap."""

    def __init__(self, parent, info):
        RawIOBase.__init__(self)
        if info.compress_type != 0:
            raise ValueError("Cannot range-address a compressed nested archive")
        self.parent = parent
        self.size = info.file_size
        self.position = 0
        self.base = payload_start(parent, info)

    def range(self, first, count):
        if not 0 <= first < first + count <= self.size:
            raise ValueError("Unexpected nested ZIP range")
        return self.parent.range(first + self.base, count)


def payload_start(archive, info):
    start = info.header_offset
    header = archive.range(start, 30)
    if header[:4] != b"PK\x03\x04":
        raise ValueError("Native measurement member lacks expected local header")
    name_size, extra_size = unpack_from("<2H", header, 26)
    if archive.range(start+30, name_size).decode("utf-8") != info.filename:
        raise ValueError("Member name differs between ZIP directory and local header")
    return start + 30 + name_size + extra_size


def packets(raw):
    counts = Counter()
    total = 0
    at = 0
    while at + 68 <= len(raw):
        # CCSDS length is one fewer than the full data field. The Sentinel-1
        # secondary header starts after six bytes and places sync after UTC.
        after = at + 7 + int.from_bytes(raw[at+4:at+6], "big")
        if after > len(raw):
            break
        if after < at + 68 or raw[at+12:at+16] != ISP_SYNC:
            raise ValueError("Packet boundaries disagree with the Sentinel-1 sync marker")
        counts[str(raw[at+65])] += 1
        total += 1
        at = after
    if not total:
        raise ValueError("No complete Sentinel-1 ISP packets in recovered measurement prefix")
    return total, dict(counts), at


def native_members(archive, raw_ids):
    with ZipFile(archive) as files:
        entries = files.infolist()
        native = [info for info in entries if any(raw_id + ".SAFE/" in info.filename for raw_id in raw_ids)
                  and DATA_SUFFIX.search(info.filename)]
        measurements = []
        for info in native:
            row = {"member": info.filename, "crc32_directory": f"{info.CRC:08x}",
                   "uncompressed_length": info.file_size, "compressed_length": info.compress_size,
                   "compress_type": info.compress_type, "offset": info.header_offset}
            if "_IW_" in info.filename:
                member_start = payload_start(archive, info)
                source = archive.range(member_start, 96 << 10)
                if info.compress_type == 0:
                    prefix = source
                elif info.compress_type == 8:
                    prefix = zlib.decompressobj(-15).decompress(source, 128 << 10)
                else:
                    raise ValueError("Unexpected ZIP compression for bounded measurement prefix")
                n, swaths, complete_bytes = packets(prefix)
                row.update(measurement_compressed_prefix_bytes=len(source), decoded_prefix_bytes=len(prefix),
                           validated_complete_packets=n, swath_byte_counts=swaths,
                           complete_packet_bytes=complete_bytes, decoded_prefix_sha256=sha256(prefix).hexdigest())
            measurements.append(row)
    return len(entries), measurements


def admission(url):
    archive = PublicZip(url)
    with ZipFile(archive) as files:
        entries = files.infolist()
        raw_ids = sorted(set(RAWPAT.findall(' '.join(info.filename for info in entries))))
        inner, = [i for i in entries if i.filename.rsplit('/', 1)[-1] in {raw + '.zip' for raw in raw_ids}]
    inner_count, measurements = native_members(ZipMemberView(archive, inner), raw_ids)
    if len(measurements) != 2:
        raise ValueError("Expected one native measurement member for each dual-pol channel")
    return {"publisher_url": url, "resolved_url": archive.resolved_url, "archive_bytes": archive.size,
            "members": len(entries), "product_names": raw_ids, "inner_safe_members": inner_count,
            "native_measurements": measurements,
            "total_read_bytes": archive.network_bytes, "public_range_receipts": archive.receipts}


def alternative_status(url):
    with requests.get(url, auth=lambda request: request, stream=True, timeout=(6, 12),
                      headers={"Range": "bytes=0-255", "Accept-Encoding": "identity"}) as response:
        payload = response.raw.read(256) if response.ok else b""
        return {"publisher_url": url, "status": response.status_code, "bounded_bytes_read": len(payload),
                "content_range": response.headers.get("Content-Range"), "zip_local_header": payload.startswith(b"PK\x03\x04")}


def official_footprint(raw):
    with requests.get(CMR, params={"provider": "ASF", "producer_granule_id": raw, "page_size": 5},
                      stream=True, auth=lambda request: request, timeout=(6, 12)) as response:
        response.raise_for_status()
        payload = response.raw.read(32 << 10, decode_content=True)
    matches = json.loads(payload)['feed']['entry']
    exact = [entry for entry in matches if entry['producer_granule_id'] == raw and entry.get('polygons')]
    footprint, = {entry['polygons'][0][0] for entry in exact}
    flat = list(map(float, footprint.split()))
    lat, lon = flat[::2], flat[1::2]
    return {"product": raw, "concept_ids": sorted(item['id'] for item in exact),
            "nominal_raw_bbox_lonlat": [min(lon), min(lat), max(lon), max(lat)], "public_reply_bytes": len(payload)}


def main(output):
    archives = [admission(url) for url in LINKS[:2]]
    result = {"official_list": MPC, "results": archives,
              "publisher_v2_links": [alternative_status(url) for url in LINKS[2:]],
              "footprints": [official_footprint(raw) for raw in [row['product_names'][0] for row in archives] + [V2_IW]],
              "raw_source_bytes_saved": False,
              "new_civilian_truth": 0, "new_formal_sea_area_km2": 0}
    output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    main(parser.parse_args().output)
