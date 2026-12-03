"""Read requested native TIFF strips over public HTTP ranges without a raster cache."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import re
import struct

import numpy as np
from PIL import Image
import requests
import tifffile
from urllib3.exceptions import HTTPError

RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+)")
HEADER = 16384
MAX_OBJECT = 4 << 20
FIELDS = ("AMP", "COH12", "COH24", "COH36", "COH48")


def get_span(session, url, start, stop, version=None):
    """Resume a short response from the last completed in-memory chunk."""
    output = bytearray()
    next_byte = start
    for attempt in range(3):
        try:
            headers = {"Range": f"bytes={next_byte}-{stop-1}", "Accept-Encoding": "identity"}
            with session.get(url, headers=headers, timeout=(7, 13), stream=True) as response:
                if response.status_code == 404 and version is None:
                    return b"", None
                response.raise_for_status()
                match = RANGE.fullmatch(response.headers.get("Content-Range", ""))
                if response.status_code != 206 or match is None:
                    raise ValueError(f"Expected a byte-range response: {url}")
                first, last, total = map(int, match.groups())
                found = total, response.headers.get("ETag")
                if (not found[1] or not 0 < total <= MAX_OBJECT or first != next_byte
                        or last != min(stop, total)-1 or (version is not None and version != found)):
                    raise ValueError(f"Unexpected TIFF range or object version: {url}")
                version = found
                while next_byte <= last:
                    block = response.raw.read(min(65536, last+1-next_byte))
                    if not block:
                        break
                    output.extend(block)
                    next_byte += len(block)
                if next_byte == last+1:
                    return bytes(output), version
        except (requests.ConnectionError, requests.Timeout, HTTPError):
            if attempt == 2:
                raise
    raise ValueError(f"Unrecoverable short TIFF range: {url}")


def decode_strip(raw, rows, bits, width=1200):
    """Wrap one known-format TIFF strip so Pillow can decode the native DN bytes."""
    fields = [(256,4,width), (257,4,rows), (258,3,bits), (259,3,5), (262,3,1),
              (273,4,134), (277,3,1), (278,4,rows), (279,4,len(raw)), (284,3,1)]
    entries = b"".join(struct.pack("<HHII", tag, kind, 1, value) for tag,kind,value in fields)
    header = struct.pack("<2sHIH", b"II", 42, 8, len(fields)) + entries + bytes(4)
    with Image.open(BytesIO(header+raw)) as image:
        return np.asarray(image)


def spans(offsets, lengths, wanted):
    """Combine close strips while limiting individual transfers."""
    result = []
    for index in wanted:
        left, right = offsets[index], offsets[index]+lengths[index]
        if result and left-result[-1][1] <= 65536 and right-result[-1][0] <= 524288:
            start, _, batch = result[-1]
            result[-1] = start, right, batch+[index]
        else:
            result.append((left,right,[index]))
    return result


def tile_values(tile, metric, rows, cols, probe, grid_from_tile):
    url = f"{probe.URL}/{tile}/{tile}_spring_vv_{metric}.tif"
    with requests.Session() as session:
        session.trust_env = False
        prefix, version = get_span(session, url, 0, HEADER)
        if version is None:
            return np.full(len(rows), np.nan), {"status":404,"payload_bytes":0,"size":0}
        total, _ = version
        with tifffile.TiffFile(BytesIO(prefix)) as tiff:
            page = tiff.pages[0]
            expected_bits = 16 if metric == "AMP" else 8
            attrs = {tag:page.tags[tag].value for tag in (262,277,284,317,339)}
            if (tiff.byteorder != "<" or page.shape != (1200,1200) or page.is_tiled
                    or page.compression != 5 or page.bitspersample != expected_bits
                    or any(v != 1 for v in attrs.values())):
                raise ValueError(f"Unsupported TIFF strip encoding: {url}")
            north, west = grid_from_tile(tile)
            if (page.tags[33922].value[:5] != (0.,0.,0.,west,north)
                    or not np.allclose(page.tags[33550].value[:2], [1/1200]*2)):
                raise ValueError(f"Unexpected georeferencing: {url}")
            stride = page.rowsperstrip
            offsets, lengths = page.dataoffsets, page.databytecounts
        if any(a+n>b for a,n,b in zip(offsets,lengths,offsets[1:])) or offsets[-1]+lengths[-1]>total:
            raise ValueError(f"Unexpected overlapping or out-of-file strips: {url}")
        index = rows // stride
        out = np.empty(len(rows), dtype=np.uint16 if metric == "AMP" else np.uint8)
        count = len(prefix)
        for start, stop, batch in spans(offsets,lengths,np.unique(index)):
            raw = prefix[start:stop]
            if stop>len(prefix):
                tail, _ = get_span(session,url,max(start,len(prefix)),stop,version)
                count += len(tail)
                raw += tail
            for j in batch:
                left = offsets[j]-start
                data = decode_strip(raw[left:left+lengths[j]],min(stride,1200-j*stride),expected_bits)
                good = index==j
                out[good] = data[rows[good]%stride,cols[good]]
        if metric != "AMP" and np.any(out>100):
            raise ValueError(f"Invalid coherence encoding: {url}")
    return out, {"status":206,"payload_bytes":count,"size":total}


def sample(groups, curve):
    """Sample existing center and shifted positions. Amplitude uses only center."""
    layout, edge = {}, 0
    names, y, x = [], [], []
    offsets = np.asarray(curve.OFFSET_M)
    for key, (xy, zone) in groups.items():
        lonlat = curve.probe.inverse_utm((xy[:,None]+offsets).reshape(-1,2),zone)
        tile, row, col = curve.pixel_indexes(lonlat)
        names.append(tile)
        y.append(row)
        x.append(col)
        layout[key] = slice(edge,edge+len(tile))
        edge += len(tile)
    tile, rows, cols = map(np.concatenate,(names,y,x))
    metrics = ("AMP",*curve.CORE_METRICS)
    assert metrics == FIELDS
    out = np.full((edge,len(metrics)),np.nan,dtype=np.float32)
    intensity = np.full(edge,np.nan)
    logs, futures = {}, {}
    with ThreadPoolExecutor(max_workers=10) as workers:
        for name in sorted(set(tile)):
            assigned = np.flatnonzero(tile==name)
            for j,metric in enumerate(metrics):
                slots = assigned if j else assigned[assigned%len(offsets)==0]
                if len(slots):
                    key=name,metric
                    future=workers.submit(tile_values,*key,rows[slots],cols[slots],curve.probe,curve.grid_from_tile)
                    futures[key] = future, j, slots
        for key, (future, j, slots) in futures.items():
            dn, logs["/".join(key)] = future.result()
            if j:
                scaled = dn.astype(np.float32)/100
                scaled[dn==0] = np.nan
                out[slots,j] = scaled
            else:
                intensity[slots] = [20*np.log10(int(v))-83 if v>0 else np.nan for v in dn]
    payload = sum(item["payload_bytes"] for item in logs.values())
    planned = sum(item["size"] for item in logs.values())
    if payload > planned or planned > 100 << 20:
        raise ValueError("The archived public TIFF family exceeded its range-read bounds")
    print(f"Read {payload:,} bytes in public TIFF ranges from {planned:,} source bytes",flush=True)
    return ({k:out[s,1:].reshape(-1,len(offsets),len(metrics)-1) for k,s in layout.items()},
            {k:intensity[s][::len(offsets)] for k,s in layout.items()},
            {"source_bytes":planned,"range_payload_bytes":payload,"tiles":logs,
             "center_only_amplitude":True,"offsets_m":offsets.tolist()})
