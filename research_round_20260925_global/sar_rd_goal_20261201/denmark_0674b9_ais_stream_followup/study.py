"""Reproduce frozen Danish RF candidates, then stream official dated AIS in memory."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import importlib
import json
from pathlib import Path
import runpy
import stat
import struct
import sys
from threading import Lock
from unittest.mock import patch
from zipfile import ZipFile
import zlib

import numpy as np
import requests
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Point, box
from shapely.ops import transform, unary_union

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
ORIGINAL = PUBLIC / "denmark_0674b9_signal_background_transfer"
OBJECT = "https://s3.eu-central-1.amazonaws.com/aisdata.ais.dk/2024/aisdk-2024-04-03.zip"
ETAG = '"95863f59fc034c75194b5d12e348508e-66"'
OBJECT_BYTES = 549963316
CSV_CRC = 0x2f8e59cc
CHUNK = 2 << 20
WORKERS = 6
RADII = (120, 200, 240)


def write(path, row):
    body = (json.dumps(row, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if path.exists() and path.read_bytes() != body:
        raise ValueError(f"Keep the original follow-up receipt: {path.name}")
    path.write_bytes(body)
    return sha256(body).hexdigest()


class Transport:
    def __init__(self):
        self.received = 0
        self.meter = Lock()

    def fetch(self, start, stop):
        output = bytearray()
        for attempt in range(3):
            low = start + len(output)
            if low == stop:
                break
            high = stop - 1
            headers = {"Range": f"bytes={low}-{high}", "If-Match": ETAG, "Accept-Encoding": "identity"}
            try:
                with requests.get(f"{OBJECT}?official_prefix_range={low}-{high}", headers=headers,
                                  stream=True, timeout=(8, 15), allow_redirects=False) as response:
                    if response.status_code in (429, 500, 502, 503, 504):
                        response.raise_for_status()
                    if (response.status_code != 206 or response.headers.get("Content-Range")
                            != f"bytes {low}-{high}/{OBJECT_BYTES}" or response.headers.get("ETag") != ETAG
                            or response.headers.get("Content-Encoding", "identity") != "identity"
                            or int(response.headers.get("Content-Length", stop-low)) != stop-low):
                        raise ValueError(f"Unverified official response at {low}: HTTP {response.status_code}")
                    for data in response.iter_content(64 << 10):
                        with self.meter:
                            self.received += len(data)
                            if self.received > OBJECT_BYTES:
                                raise ValueError("Official source body limit reached")
                        output.extend(data)
                        if len(output)>stop-start:
                            raise ValueError("Official archive response exceeded its declared byte range")
                    if len(output)!=stop-start:
                        raise OSError("Short official archive response")
            except (requests.RequestException,OSError) as exc:
                if attempt == 2:
                    raise OSError(f"Official archive transport failed at offset {low}: {type(exc).__name__}") from exc
        if len(output)!=stop-start:
            raise OSError(f"Official archive response incomplete at offset {start}")
        return bytes(output)

    def ranges(self, remote, member, receipt):
        header = remote.range(member.header_offset,member.header_offset+30)
        if header[:4]!=b"PK\x03\x04" or member.compress_type!=8 or member.CRC!=CSV_CRC:
            raise ValueError("Official compressed member or CRC differs")
        name,extra = struct.unpack_from("<HH",header,26)
        begin = member.header_offset+30+name+extra
        end = begin+member.compress_size
        if not begin < end <= OBJECT_BYTES:
            raise ValueError("Official member exceeds the archive size")
        receipt["transport"] = "pinned HTTP 206 contiguous compressed ranges; RAM only"
        receipt["https_source_etag"] = ETAG
        receipt["decoded_contiguous_compressed_bytes"] = 0
        decoder = zlib.decompressobj(-15)
        progressive = range(begin,end,CHUNK)
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            for block in range(0,len(progressive),WORKERS):
                starts = progressive[block:block+WORKERS]
                futures = [pool.submit(self.fetch,i,min(i+CHUNK,end)) for i in starts]
                for future in futures:
                    chunk = future.result()
                    receipt["decoded_contiguous_compressed_bytes"] += len(chunk)
                    yield decoder.decompress(chunk)
                print(f"Official contiguous AIS prefix: {receipt['decoded_contiguous_compressed_bytes']//(1<<20)} MiB",
                      flush=True)
        if not decoder.eof:
            raise ValueError("Official compressed stream did not reach a complete DEFLATE endpoint")


def matched_counts(gates, references, coordinates):
    outcomes = {}
    for gate,rows in gates.items():
        matrix = np.full((len(rows),len(references)),np.inf)
        for i,(_,g,_,_,_,x,y) in enumerate(rows):
            for j,positions in enumerate(references.values()):
                if g in positions:
                    east,north = positions[g]
                    matrix[i,j] = np.hypot(x-east,y-north)
        outcomes[gate] = {}
        for radius in RADII:
            close = matrix<=radius
            i,j = linear_sum_assignment(np.where(close,matrix,1e6))
            keep = close[i,j]
            bursts = [rows[k][1] for k in i[keep]]
            outcomes[gate][radius] = dict(known_matches=int(keep.sum()),
                                          known_matches_by_group={g:bursts.count(g) for g in coordinates},
                                          alerts_without_this_ais_match=len(rows)-int(keep.sum()))
    return outcomes


def standalone_source(path, align):
    if path.name!="aisdk-2024-04-03.zip" or path.stat().st_size!=OBJECT_BYTES:
        raise ValueError("Expected the previously acquired standalone official day ZIP")
    for parent in (path,*path.parents):
        attrs = getattr(parent.stat(),"st_file_attributes",0)
        if parent.is_symlink() or attrs & getattr(stat,"FILE_ATTRIBUTE_REPARSE_POINT",0):
            raise ValueError("The standalone official public copy must have an ordinary path")

    def chunks(remote, member, result):
        with ZipFile(path) as archive:
            local, = [m for m in archive.infolist() if m.filename.lower().endswith(".csv")]
            fields = ("filename","CRC","file_size","compress_size","compress_type")
            if any(getattr(member,f)!=getattr(local,f) for f in fields) or archive.testzip() is not None:
                raise ValueError("Standalone official archive failed full CRC or directory check")
        result["transport"] = "existing standalone official ZIP checked against pinned central directory"
        result["used_matching_local_zip"] = True
        result["local_complete_csv_crc_verified"] = True
        yield from align.local_chunks(path,member,remote.length)

    return chunks


def followup(gates, tested, utc, locked, original, official_copy):
    if locked != json.loads((ORIGINAL/"reference_status.json").read_bytes())["blind_sha256"]:
        raise ValueError("Blind checksum differs; the AIS stream stays unopened")
    protocol = sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest()
    blind = json.loads((ORIGINAL/"blind_transfer.json").read_bytes())
    receipt = dict(original_blind_sha256=locked, followup_protocol_sha256=protocol,
                   rebuilt_complete_blind_receipt_byte_exact=True, measured_cells=len(set.union(*tested.values())),
                   gates=blind["gates"], nominal_search_area_km2=blind["physical_area_km2"])
    write(HERE/"blind_replay.json",receipt)
    print(f"Rebuilt full blind receipt {locked}; official reference may now open.",flush=True)

    sys.path.insert(0,str(PUBLIC/"denmark_measured_center_ais"))
    align = importlib.import_module("align_ais")
    transport = Transport()

    class PinnedArchive(align.ArchiveBytes):
        def range(self,start,stop):
            if start>=stop:
                return b""
            if stop-start>self.limit-self.received:
                raise ValueError("Excessive ZIP metadata read")
            body = transport.fetch(start,stop)
            self.length = OBJECT_BYTES
            self.received += len(body)
            return body

    def official_zip_members(url):
        if url!=OBJECT:
            raise ValueError("Unexpected date or official archive URL")
        remote = PinnedArchive(OBJECT,64<<10)
        with ZipFile(remote) as archive:
            member, = [m for m in archive.infolist() if m.filename.lower().endswith(".csv")]
        if member.CRC!=CSV_CRC:
            raise ValueError("Unexpected central-directory CSV CRC")
        return remote,member

    supports = {g:unary_union([box(x-125,y-125,x+125,y+125) for x,y in children])
                for g,children in tested.items()}
    bounds = transform(original["TO_WGS"].transform,unary_union(list(supports.values()))).bounds
    try:
        chunks = transport.ranges if official_copy is None else standalone_source(official_copy,align)
        with patch.object(align,"official_zip_members",official_zip_members):
            with patch.object(align,"remote_chunks",chunks):
                tracks, source = align.census("20240403",utc,bounds,None)
    except (ValueError,OSError) as error:
        write(HERE/"transport_failure.json",dict(original_blind_sha256=locked,
              downloaded_ais_body_bytes=transport.received, network_error=str(error),
              reference_matching_run=False, stored_raw_archive_bytes=0))
        raise
    reference = {}
    for key,samples in tracks.items():
        for g,time in utc.items():
            pos,_ = align.track_position(samples,time,30)
            if pos is not None and supports[g].covers(Point(original["WGS_GRID"].transform(*pos))):
                reference.setdefault(key,{})[g] = original["WGS_LOCAL"].transform(*pos)
    write(HERE/"results.json",dict(
        **receipt, source=source, downloaded_ais_body_bytes=transport.received, stored_raw_archive_bytes=0,
        complete_time_bracket_contiguous=True, reference_groups={g:sum(g in p for p in reference.values()) for g in utc},
        unique_known_references=len(reference), outcomes=matched_counts(gates,reference,utc),
        whole_population_truth_available=False, formal_confirmation_scored=False,
    ))
    print("Sparse public AIS scoring complete.",flush=True)


def main():
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("--official-copy",type=Path)
    args = command.parse_args()
    original_main = runpy.run_path(str(ORIGINAL/"transfer.py"))["main"]
    original = original_main.__globals__

    def verified_write(name,data):
        if name=="reference_status.json":
            return ""
        expected = (ORIGINAL/name).read_bytes()
        body = (json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
        if expected!=body:
            raise ValueError(f"Published Danish blind receipt differs in {name}")
        return sha256(body).hexdigest()

    with patch.dict(original,write=verified_write,
                    after_commit=lambda _,gates,tested,utc,locked:
                    followup(gates,tested,utc,locked,original,args.official_copy)):
        original_main(None)


if __name__ == "__main__":
    main()
