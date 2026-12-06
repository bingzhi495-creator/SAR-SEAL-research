"""Bounded DeepOWT point/event and Sentinel-1 public catalogue matching."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5, sha256
from io import BytesIO, RawIOBase
from pathlib import Path
from time import sleep
import json
import math
import re
import runpy
import struct
import sys

import pyarrow.parquet as pq
import requests
import shapely

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'sarfish_holdout_honduras_reference'))
from probe import parse, registry

REPO = 'Zenodo-ML/DeepOWT-v5.25.1-Deep-Learning-Dense-Sentinel-1-Time-Series-Offshore-Wind'
REVISION = '25eb567206569aeb1f56296cfb0b5abafb1eb380'
MIRROR = f'https://huggingface.co/datasets/{REPO}/resolve/{REVISION}'
DOI = '10.5281/zenodo.23160399'
CDSE = 'https://catalogue.dataspace.copernicus.eu/odata/v1/Products'
USGS = 'https://energy.usgs.gov/api/uswtdb/v1/turbines'
BIG = ('deepowt_time_series.parquet', 4_925_454_891)
TABLES = {'DeepOWT_pnt_locations.parquet': 312_140, 'training_monotemporal.parquet': 41_250}
PUBLISHER_MD5 = {'DeepOWT_pnt_locations.parquet': '9307d03e40cfba7d83a7433cc3d506f5',
                 'training_monotemporal.parquet': '26f50bf9b56aecea082195060f65a993',
                 'deepowt_time_series.parquet': '671dd4e371ac62a57bfb9dab98a19a8e'}
COLS = ['unit_id', 'acquisition_date', 'orbit_direction', 'gold_label', 'is_test', 'is_depl_end_ref']
MAX_SERIES_BYTES = 8 * 1024 * 1024
FIXED = {'deployed turbine', 'turbine foundation', 'platform'}
PRODUCT = re.compile(r'(\d{8}T\d{6})_(\d{8}T\d{6})_(\d{6})_([A-F0-9]{6})')


def public_once(url, limit, *, params=None, extra_headers=None, expect_range=None):
    headers = {'Accept-Encoding': 'identity', **(extra_headers or {})}
    with requests.get(url, params=params, headers=headers, timeout=(9, 22),
                      stream=True, auth=lambda request: request) as response:
        response.raise_for_status()
        if expect_range and (response.status_code, response.headers.get('Content-Range')) != (206, expect_range):
            raise OSError('Unverified HTTP byte range')
        body = response.raw.read(limit + 1, decode_content=True)
        assert len(body) <= limit
        receipt = dict(status=response.status_code, url=url,
                       bytes=len(body), sha256=sha256(body).hexdigest(), md5=md5(body).hexdigest(),
                       range=response.headers.get('Content-Range'))
    return body, receipt


def public(url, limit, **kwargs):
    for attempt in range(3):
        try:
            return public_once(url, limit, **kwargs)
        except requests.RequestException as error:
            if error.response is not None and error.response.status_code not in {408, 429, 500, 502, 503, 504}:
                raise OSError(f'Public source status {error.response.status_code}: {url}') from None
            if attempt == 2:
                raise OSError(f'Public network failed: {url} ({type(error).__name__})') from None
            sleep(1 + attempt)


def small_table(name):
    data, receipt = public(f'{MIRROR}/{name}', TABLES[name])
    assert len(data) == TABLES[name] and receipt['md5'] == PUBLISHER_MD5[name]
    return pq.read_table(BytesIO(data)), receipt


class PortalFile(RawIOBase):
    """Expose approved Parquet ranges to Arrow and prevent every whole-file read."""

    def __init__(self, ranges=None):
        self.offset = 0
        self.receipts = []
        self.received = 0
        self.ranges = ranges or {}
        trailer = self.fetch(BIG[1] - 8, 8)
        assert trailer[4:] == b'PAR1'
        footer_size, = struct.unpack('<I', trailer[:4])
        assert 64 * 1024 <= footer_size <= 512 * 1024
        self.footer_at = BIG[1] - footer_size - 8
        self.footer = self.fetch(self.footer_at, footer_size + 8)
        self.metadata = pq.read_metadata(BytesIO(b'PAR1' + self.footer))

    def fetch(self, offset, size):
        if not 0 < size <= MAX_SERIES_BYTES - self.received:
            raise OSError('Cumulative public Parquet read cap reached')
        end = offset + size - 1
        extent = f'bytes {offset}-{end}/{BIG[1]}'
        data, receipt = public(f'{MIRROR}/{BIG[0]}', size,
                               extra_headers={'Range': f'bytes={offset}-{end}'}, expect_range=extent)
        if len(data) != size:
            raise OSError('Truncated public Parquet range')
        self.received += size
        self.receipts.append(receipt)
        return data

    def seek(self, target, whence=0):
        base = (0, self.offset, BIG[1])[whence]
        self.offset = base + target
        return self.offset

    def tell(self):
        return self.offset

    def read(self, size=-1):
        if size == 0:
            return b''
        start = self.offset
        end = start + size
        if size < 0 or end > BIG[1]:
            raise OSError('Unbounded Parquet read rejected')
        self.offset = end
        if start >= self.footer_at:
            return self.footer[start - self.footer_at:end - self.footer_at]
        if start == 0 and size == 4:
            return b'PAR1'
        for (lo, hi), data in self.ranges.items():
            if lo <= start and end <= hi:
                return data[start - lo:end - lo]
        raise OSError(f'Unplanned Parquet bytes {start}:{end}')

    def readable(self):
        return True

    def seekable(self):
        return True


def relevant_chunks(metadata, ids):
    groups = {}
    for i in range(metadata.num_row_groups):
        row_group = metadata.row_group(i)
        columns = {column.path_in_schema: column for column in
                   (row_group.column(j) for j in range(row_group.num_columns))}
        limits = columns['unit_id'].statistics
        if not any(limits.min <= key <= limits.max for key in ids):
            continue
        chunks = []
        for name in COLS:
            column = columns[name]
            start = column.dictionary_page_offset if column.has_dictionary_page else column.data_page_offset
            assert start > 3
            chunks.append((start, start + column.total_compressed_size))
        groups[i] = chunks
    return groups


def read_group(series, chunks):
    # Adjacent selected chunks may be read together. Gaps can contain unselected columns.
    merged = []
    for start, end in sorted(chunks):
        if merged and start == merged[-1][1]:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    if sum(end - start for start, end in merged) > MAX_SERIES_BYTES - series.received:
        raise OSError('Selected column ranges exceed the remaining byte cap')
    return {(start, end): series.fetch(start, end - start) for start, end in merged}


def catalogue_grd(name):
    (satellite, orbit, datatake), start, end = parse(name)
    day = f'{start[:4]}-{start[4:6]}-{start[6:8]}'
    lower, upper = f'{day}T00:00:00.000Z', f'{day}T23:59:59.999Z'
    args = {'$filter': f"Collection/Name eq 'SENTINEL-1' and ContentDate/Start ge {lower} "
                       f"and ContentDate/Start le {upper} and startswith(Name,'{satellite}_IW_GRDH_1SDV') "
                       f"and contains(Name,'_{orbit}_{datatake}_')",
            '$count': 'true', '$top': 200, '$select': 'Name,ContentDate,GeoFootprint'}
    data, receipt = public(CDSE, 180_000, params=args)
    listing = json.loads(data)
    assert listing['@odata.count'] == len(listing['value']) and not listing.get('@odata.nextLink')
    eligible = defaultdict(list)
    for candidate in listing['value']:
        focused = candidate['Name']
        focus_start, focus_end, focus_orbit, focus_take = PRODUCT.search(focused).groups()
        assert (focus_orbit, focus_take) == (orbit, datatake)
        if focus_start < end and start < focus_end:
            poly = shapely.geometry.shape(candidate['GeoFootprint'])
            assert poly.is_valid
            eligible[focus_start].append((focused, poly))
    receipt['catalogue_total'] = len(listing['value'])
    return eligible, receipt


def only_exact(rows, ids, grds):
    same_day = Counter()
    exact = defaultdict(list)
    if not grds:
        return same_day, exact
    day = next(iter(grds))[:8]
    for row in rows:
        iso_time = row['acquisition_date']
        time = iso_time.replace('-', '').replace(':', '').removesuffix('Z')
        uid = row['unit_id']
        if time[:8] != day or uid not in ids:
            continue
        same_day['events'] += 1
        for name, poly in grds.get(time, []):
            if poly.covers(ids[uid]):
                exact[(uid, time)].append((row, name))
    return same_day, exact


def usgs(source):
    params = dict(t_offshore='eq.1', select='case_id,p_year,t_conf_atr,t_conf_loc,xlong,ylat',
                  limit=300, order='case_id.asc')
    with requests.get(USGS, params=params, headers={'Prefer': 'count=exact', 'Accept-Encoding': 'identity'},
                      auth=lambda req: req, timeout=(8, 18), stream=True) as response:
        response.raise_for_status()
        body = response.raw.read(70_001, decode_content=True)
        assert len(body) <= 70_000
        total = response.headers['Content-Range']
    records = json.loads(body)
    assert total == f'0-{len(records)-1}/{len(records)}'
    points = shapely.points([(x['xlong'], x['ylat']) for x in records])
    tree = shapely.STRtree(points)
    return dict(source=USGS, records=len(records), content_range=total, bytes=len(body),
                sha256=sha256(body).hexdigest(), nonempty_catalogue_footprints=sum(
                    bool(len(tree.query(poly, predicate='covers'))) for poly in source.values()))


def compare_scanned_grid(groups, exact, ids):
    from pyproj import Transformer

    transform = Transformer.from_crs('EPSG:4326', 'EPSG:6933', always_xy=True)
    visited = defaultdict(Counter)
    union = Counter()
    for row, _ in exact:
        point = ids[row['unit_id']]
        x, y = transform.transform(point.x, point.y)
        cell = (math.floor(x / 250), math.floor(y / 250))
        covering = [number for number, cells in groups.items() if cell in cells]
        for number in covering:
            visited[number]['events'] += 1
            visited[number]['expert_fixed'] += int(row['gold_label'] in FIXED)
        if covering:
            union['events'] += 1
            union['expert_fixed'] += int(row['gold_label'] in FIXED)
    return dict(cell_counts={g:len(cells) for g,cells in groups.items()},
                by_group={g:dict(events=visited[g]['events'], expert_fixed=visited[g]['expert_fixed']) for g in groups},
                union=dict(events=union['events'], expert_fixed=union['expert_fixed']),
                check='EPSG:6933, floor on fixed 250 m grid; catalogue event vs. measured wave-support cell; no echo comparison')


def compare_nominal_groups(footprints, exact, ids):
    stats = {}
    for number, (footprint, _, receipt) in footprints.result().items():
        inside = [row for row, _ in exact if footprint.covers(ids[row['unit_id']])]
        stats[number] = dict(events=len(inside), expert_fixed=sum(row['gold_label'] in FIXED for row in inside),
                             receipt=receipt)
    return stats


def run(cache, scan_recovery, plan, recovery_executor):
    recovery = None
    nominal_recovery = None
    if scan_recovery is not None:
        support = runpy.run_path(str(scan_recovery))
        recovery = recovery_executor.submit(support['recover'])
        nominal_recovery = recovery_executor.submit(support['footprints'])
        late_support = support['recover_late']()
    source = registry(cache)
    with ThreadPoolExecutor(3) as executor:
        loc = executor.submit(small_table, next(iter(TABLES)))
        training = executor.submit(small_table, 'training_monotemporal.parquet')
        usgs_check = executor.submit(usgs, source)
        points, points_receipt = loc.result()
        indexes, train_receipt = training.result()
    assert json.loads(points.schema.metadata[b'geo'])['columns']['geometry']['crs']['id'] == {
        'authority': 'EPSG', 'code': 4326}
    locations = shapely.from_wkb(points['geometry'].to_pylist())
    location_ids = points['unit_id'].to_pylist()
    training_ids = set(indexes['unit_id'].to_pylist())
    tree = shapely.STRtree(locations)
    matches = {name: {location_ids[i]: locations[i] for i in tree.query(poly, predicate='covers')}
               for name, poly in source.items()}
    matches = {name: pts for name, pts in matches.items() if pts}
    series = PortalFile()
    selection = relevant_chunks(series.metadata, set().union(*(set(p) for p in matches.values())))
    groups = list(selection)
    planned_bytes = sum(hi - lo for ranges in selection.values() for lo, hi in ranges)
    summary = dict(doi=DOI, revision=REVISION, raw_catalogue_iw_products=len(source), raw_signal_bytes=0,
                   location_rows=points.num_rows, index_rows=indexes.num_rows,
                   indexed_training_units=len(training_ids), usgs=usgs_check.result(),
                   mirror_small_files=[points_receipt, train_receipt],
                   catalogue_matches={name: dict(nominal_location_units=len(pts),
                                                 training_index_units=len(set(pts) & training_ids))
                                      for name, pts in matches.items()},
                   temporal_rows=series.metadata.num_rows, temporal_groups=series.metadata.num_row_groups,
                   temporal_columns=COLS, selected_groups=groups, planned_bytes=planned_bytes,
                   publisher_md5=PUBLISHER_MD5, full_time_series_checksum_verified=False,
                   time_series_body_cap=MAX_SERIES_BYTES, temporal_range_receipts=series.receipts)
    if plan:
        return summary
    assert planned_bytes <= MAX_SERIES_BYTES - series.received
    with ThreadPoolExecutor(3) as executor:
        futures = {name: executor.submit(catalogue_grd, name) for name in matches}
        grds = {name: f.result() for name, f in futures.items()}
    keep = set().union(*(set(p) for p in matches.values()))
    rows = []
    for group_id, ranges in selection.items():
        series.ranges = read_group(series, ranges)
        group = pq.ParquetFile(series, metadata=series.metadata, pre_buffer=False).read_row_group(
            group_id, columns=COLS, use_threads=False)
        import pyarrow.compute as pc
        import pyarrow as pa
        group = group.filter(pc.is_in(group['unit_id'], value_set=pa.array(sorted(keep), type=group['unit_id'].type)))
        rows.extend(group.to_pylist())
    for name, ids in matches.items():
        close, joined = only_exact(rows, ids, grds[name][0])
        exact = []
        for pairs in joined.values():
            # Duplicated standard/COG catalogue names can share the same event. Conflicting rows cannot.
            records = {tuple(r.values()) for r, _ in pairs}
            if len(records) == 1:
                row = pairs[0][0]
                exact.append((row, sorted({g for _, g in pairs})))
        stats = summary['catalogue_matches'][name]
        stats.update(official_grd_receipt=grds[name][1], same_day_events=close['events'],
                     exact_in_catalogue_events=len(exact), exact_in_catalogue_sites=len({r['unit_id'] for r, _ in exact}),
                     conflicting_keys=len(joined) - len(exact),
                     expert_train_exact=Counter(r['gold_label'] for r, _ in exact if r['gold_label'] and not r['is_test']),
                     expert_test_exact=Counter(r['gold_label'] for r, _ in exact if r['gold_label'] and r['is_test']),
                     unlabelled_exact=sum(r['gold_label'] is None for r, _ in exact),
                     reviewed_deployment_end_exact=sum(bool(r['is_depl_end_ref']) for r, _ in exact),
                     exact_grd_names=sorted({g for _, hits in exact for g in hits}),
                     exact_orbit_directions=Counter(r['orbit_direction'] for r, _ in exact))
        if recovery is not None and '_0674B9_' in name:
            stats['public_measured_scan_support'] = compare_scanned_grid(recovery.result(), exact, ids)
            stats['public_group_nominal_support'] = compare_nominal_groups(nominal_recovery, exact, ids)
            stats['public_measured_late_support'] = compare_scanned_grid(late_support, exact, ids)
    summary['series_bytes_read'] = series.received
    summary['native_rd_signal_match_performed'] = False
    return summary


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('catalogue_cache', type=Path)
    p.add_argument('--plan', action='store_true')
    p.add_argument('--public-scan-recovery', type=Path)
    opts = p.parse_args()
    with ThreadPoolExecutor(1) as executor:
        result = run(opts.catalogue_cache, opts.public_scan_recovery, opts.plan, executor)
    out = HERE / ('plan.json' if opts.plan else 'result_with_public_scan.json' if opts.public_scan_recovery else 'result.json')
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n', encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k != 'temporal_range_receipts'}), flush=True)
