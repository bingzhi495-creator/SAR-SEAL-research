"""Read the author Piraeus December AIS member from bounded HTTP ranges."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from struct import unpack
import csv
import io
import json
import re
import subprocess
from urllib.parse import urlencode
import zipfile
import zlib

from shapely.geometry import Polygon, Point, box
from shapely.prepared import prep

HERE = Path(__file__).resolve().parent
BASE = 'https://zenodo.org/records/6323416/files/unipi_ais_dynamic_2019.zip'
CMR = 'https://cmr.earthdata.nasa.gov/search/granules.json'
PORT = (23.47, 37.84, 23.67, 38.0)
ANCHORS = ('G1663775375-ASF', 'G1666391016-ASF')
DECEMBER = 'unipi_ais_dynamic_dec2019.csv'
CAP = 160 * 1024**2
BLOCK = 2 * 1024**2
HEAD = b'PK\x03\x04'


def fetch(url, size, byte_range=None):
    options = ['curl.exe', '-fsS', '--max-time', '30', '--max-filesize', str(size),
               '--write-out', '\n%{http_code}|%header{content-range}']
    if byte_range is not None:
        options.extend(('--range', byte_range))
    for trial in range(3):
        result = subprocess.run([*options, url], capture_output=True)
        if result.returncode == 0:
            break
        if trial == 2:
            raise ConnectionError(f'Anonymous HTTPS transfer failed ({result.returncode})')
    body, columns = result.stdout.rsplit(b'\n', 1)
    code, span = columns.split(b'|', 1)
    if len(body) > size:
        raise ValueError('An anonymous response exceeded its declared cap')
    return body, int(code), span


class RemoteZip(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        self.cursor = 0
        self.size = None
        self.received = 0
        self.requests = 0
        self.digest = sha256()
        assert self.slice(0, 4) == HEAD

    def slice(self, start, size):
        if self.received + size > CAP:
            raise ValueError('Exceeds approved aggregate AIS byte cap')
        end = start + size - 1
        body, status, span = fetch(f'{self.url}?start={start}', size, f'{start}-{end}')
        match = re.fullmatch(rb'bytes (\d+)-(\d+)/(\d+)', span)
        if status != 206 or match is None or len(body) != size:
            raise ValueError('Expected the exact partial content of the official AIS ZIP')
        got_start, got_end, total = map(int, match.groups())
        if (got_start, got_end) != (start, end) or (self.size is not None and total != self.size):
            raise ValueError('AIS range response does not match the planned object size or interval')
        self.size = total
        self.received += len(body)
        self.requests += 1
        self.digest.update(body)
        return body

    def seek(self, offset, where=0):
        self.cursor = (0, self.cursor, self.size)[where] + offset
        return self.cursor

    def tell(self):
        return self.cursor

    def read(self, size=-1):
        size = self.size - self.cursor if size < 0 else min(size, self.size - self.cursor)
        if size <= 0:
            return b''
        value = self.slice(self.cursor, size)
        self.cursor += len(value)
        return value


def utc(s):
    return datetime.fromisoformat(s.replace('Z', '+00:00')).timestamp()


def scenes():
    targets = {}
    for concept in ANCHORS:
        url = f'{CMR}?'+urlencode({'concept_id': concept})
        body, status, _ = fetch(url, 70_000)
        assert status == 200
        entry, = json.loads(body)['feed']['entry']
        geometry = [float(i) for i in entry['polygons'][0][0].split()]
        geom = Polygon(list(zip(geometry[1::2], geometry[::2]))).intersection(box(*PORT))
        assert entry['id'] == concept and not geom.is_empty
        start, stop = (utc(entry[name]) for name in ('time_start', 'time_end'))
        targets[concept] = dict(start=start, stop=stop, mid=(start + stop) / 2, geometry=prep(geom),
                                product=entry['producer_granule_id'], cmr_bytes=len(body),
                                cmr_sha256=sha256(body).hexdigest())
    return targets


def first_dynamic_member(archive):
    with zipfile.ZipFile(archive) as data:
        specification = data.getinfo(DECEMBER)
        start = specification.header_offset
    local = archive.slice(start, 30)
    assert local.startswith(HEAD) and specification.compress_type == zipfile.ZIP_DEFLATED
    name, extra = unpack('<HH', local[-4:])
    return specification, start + 30 + name + extra


def parser(header):
    names = next(csv.reader([header.decode('utf-8-sig')]))
    lower = [x.strip().lower() for x in names]
    requirements = (('mmsi', 'vessel_id', 'ship_id', 'vesselid', 'id'),
                    ('t', 'datetime', 'timestamp', 'time'), ('lon', 'longitude', 'lng'), ('lat', 'latitude'))
    chosen = [next((lower.index(key) for key in keys if key in lower), None) for keys in requirements]
    assert None not in chosen, names
    return names, chosen


def parse_time(value):
    try:
        epoch = float(value)
        return epoch if epoch < 10**11 else epoch / 1000
    except ValueError:
        dt = datetime.fromisoformat(value.replace('Z', '+00:00'))
        return dt.replace(tzinfo=dt.tzinfo or timezone.utc).timestamp()


def count(rows, columns, targets, summaries, vessels, earliest, latest, previous_time):
    ir, ti, xi, yi = columns
    order_breaks = 0
    n = 0
    for line in rows:
        values = line.split(b',')
        n += 1
        t = parse_time(values[ti].decode('ascii').strip('"'))
        if t < previous_time:
            order_breaks += 1
        previous_time = t
        if not earliest <= t <= latest:
            continue
        lon, lat = float(values[xi]), float(values[yi])
        if not (PORT[0] <= lon <= PORT[2] and PORT[1] <= lat <= PORT[3]):
            continue
        for key, target in targets.items():
            middle = target['mid']
            if abs(t - middle) > 60 or not target['geometry'].covers(Point(lon, lat)):
                continue
            observed = summaries[key]
            identifier = values[ir]
            observed['report_rows_60'] += 1
            inside = target['start'] <= t <= target['stop']
            if inside:
                observed['report_rows_during'] += 1
            state = vessels[key][identifier]
            state[0] |= int(inside)
            state[1] |= (1 if t < middle else 2) if abs(t - middle) <= 30 else 0
            state[2] |= 1 if t < middle else 2
    return previous_time, n, order_breaks


def study(probe_only=False):
    targets = scenes()
    archive = RemoteZip(BASE)
    spec, start = first_dynamic_member(archive)
    assert spec.compress_size < CAP - archive.received
    middle_span = [x['mid'] for x in targets.values()]
    earliest, latest = min(middle_span)-60, max(middle_span)+60
    by_scene = {name: Counter() for name in targets}
    vessels = {name: defaultdict(lambda: [0, 0, 0]) for name in targets}
    crc = 0
    rows = disorder = raw_bytes = total_compressed_science = 0
    previous = -1.
    leftover = b''
    columns = None
    decoder = zlib.decompressobj(-zlib.MAX_WBITS)
    for offset in range(0, min(BLOCK, spec.compress_size) if probe_only else spec.compress_size, BLOCK):
        size = min(BLOCK, spec.compress_size-offset)
        raw = decoder.decompress(archive.slice(start+offset, size))
        total_compressed_science += size
        crc = zlib.crc32(raw, crc)
        raw_bytes += len(raw)
        lines = (leftover + raw).splitlines(keepends=True)
        leftover = lines.pop() if lines and not lines[-1].endswith(b'\n') else b''
        if columns is None:
            fields, columns = parser(lines.pop(0))
            print('AIS schema:', fields, flush=True)
        previous, n, disordered = count(lines, columns, targets, by_scene, vessels, earliest, latest, previous)
        rows += n
        disorder += disordered
        if offset % (16 * BLOCK) == 0:
            print('AIS stream:', total_compressed_science, rows, datetime.fromtimestamp(previous, timezone.utc), flush=True)
    if not probe_only:
        assert decoder.eof and crc == spec.CRC and raw_bytes == spec.file_size
        if leftover:
            previous, n, disordered = count([leftover], columns, targets, by_scene, vessels, earliest, latest, previous)
            rows += n
            disorder += disordered
    results = {}
    for key, target in targets.items():
        seen = list(vessels[key].values())
        results[key] = dict(product=target['product'], cmr_bytes=target['cmr_bytes'],
                            cmr_sha256=target['cmr_sha256'], start_utc=datetime.fromtimestamp(target['start'], timezone.utc).isoformat(),
                            stop_utc=datetime.fromtimestamp(target['stop'], timezone.utc).isoformat(),
                            reports_60=by_scene[key]['report_rows_60'], reports_during=by_scene[key]['report_rows_during'],
                            distinct_in_60_s=len(seen), distinct_during=sum(x[0] for x in seen),
                            distinct_both_sides_30_s=sum(x[1] == 3 for x in seen), distinct_both_sides_60_s=sum(x[2] == 3 for x in seen))
    return dict(scenes=results, complete_member=not probe_only, decoded_rows=rows, decoded_csv_bytes=raw_bytes,
                compressed_ais_science_bytes=total_compressed_science, filename=DECEMBER, official_zip=BASE,
                checked_crc=not probe_only, received_ais_bytes=archive.received,
                received_ais_sha256=archive.digest.hexdigest(), request_count=archive.requests,
                nonmonotonic_rows=disorder, individual_positions_saved=False, formal_scored_area_km2=0)


if __name__ == '__main__':
    parser_cli = ArgumentParser(description=__doc__)
    parser_cli.add_argument('--probe-only', action='store_true')
    args = parser_cli.parse_args()
    target = HERE / ('stream_probe.json' if args.probe_only else 'actual_ais.json')
    target.write_text(json.dumps(study(args.probe_only), indent=2, sort_keys=True) + '\n', encoding='utf8')
