"""Admit older DeepOWT reference events to public Sentinel-1 native burst metadata."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import runpy

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import shapely
from shapely.geometry import Polygon
from shapely.ops import unary_union

HERE = Path(__file__).resolve().parent
deepowt = runpy.run_path(str(HERE.parent / 'deepowt_native_iw_admission' / 'probe.py'))

HF = 'https://huggingface.co'
BUCKET = 'ESA-philab/RFInject-v1-L0'
CMR = 'https://cmr.earthdata.nasa.gov/search/granules.json'
GPS_EPOCH = datetime(1980, 1, 6, tzinfo=timezone.utc)
MODES = {10: 'IW1', 11: 'IW2', 12: 'IW3'}
FIRST_META = 8192
BURST_TIME_TOL_S = .002
MIN_PULSES = 64
MAX_BURSTS = 40
APERTURE_OBJECT_CAP = 16 * 1024 * 1024
CASES = {'3244': {'bounds': '117.4,33.1,120.7,35.4', 'label': 'deployed turbine'},
         'CAB1': {'bounds': '-0.9,48.0,3.4,50.6', 'label': 'water'}}


def utc_iso(value):
    return value.isoformat(timespec='microseconds').replace('+00:00', 'Z')


def iso(text):
    return datetime.fromisoformat(text.replace('Z', '+00:00'))


def name_time(text):
    return datetime.strptime(text,'%Y%m%dT%H%M%S').replace(tzinfo=timezone.utc)


def family(name):
    (satellite, orbit, datatake), first, last = deepowt['parse'](name)
    return f'{satellite}-iw-raw-s-vh-{first}-{last}-{orbit}-{datatake}.zarr'.lower()


def list_paths(path, cap, recursive):
    body, proof = deepowt['public'](f'{HF}/api/buckets/{BUCKET}/tree/{path}', cap,
                         params={'limit': 300, 'recursive': str(recursive).lower()})
    rows = json.loads(body)
    if not isinstance(rows, list) or len(rows) >= 300:
        raise ValueError('Unexpected public tree cardinality; pagination may be required')
    return rows, proof


def asf_bursts(name, bbox):
    (satellite, orbit, datatake), start, stop = deepowt['parse'](name)
    begin = name_time(start)-timedelta(seconds=6)
    end = name_time(stop)+timedelta(seconds=6)
    args = {'collection_concept_id': 'C2709161906-ASF',
            'temporal': f'{utc_iso(begin)},{utc_iso(end)}',
            'bounding_box': bbox, 'page_size': 200}
    data, proof = deepowt['public'](CMR, 480_000, params=args)
    entries = json.loads(data)['feed']['entry']
    assert len(entries) < args['page_size']
    proof |= {'query': args, 'rows_received': len(entries)}
    result = []
    for entry in entries:
        title = entry['title']
        _, _, mode, _, pol, _ = title.split('_')
        link = f'{satellite}_IW_SLC__1SDV_'
        if pol != 'VH' or mode not in MODES.values() or not any(
                link in row['href'] and f'_{orbit}_{datatake}_' in row['href'] for row in entry['links']):
            continue
        polygons = [Polygon(np.fromstring(part, sep=' ').reshape(-1, 2)[:, ::-1])
                    for collection in entry['polygons'] for part in collection]
        polygon = unary_union(polygons)
        assert polygon.is_valid and not polygon.is_empty
        result.append(dict(id=entry['id'], title=title, mode=mode, first=iso(entry['time_start']),
                           last=iso(entry['time_end']), geom=polygon))
    return result, proof


def burst_packet(data):
    txt = data.decode('ascii')
    start = txt.index('{', txt.index('[', txt.index('"metadata"')))
    first, _ = json.JSONDecoder().raw_decode(txt, start)
    assert first['signal_type_name'] == 'echo' and first['sync_marker_valid'] and not first['error_flag']
    assert first['swath_number'] in MODES and first['samples_per_line'] > 0
    return first


def native_burst(path, number):
    group = f'{path}/burst_{number}'
    root = f'{HF}/buckets/{BUCKET}/resolve/{group}'
    shape_data, shape_receipt = deepowt['public'](root+'/echo/zarr.json', 4200)
    shapes = json.loads(shape_data)
    assert shapes['zarr_format'] == 3 and shapes['data_type'] == 'complex64'
    assert shapes['chunk_key_encoding'] == {'name': 'default', 'configuration': {'separator': '/'}}
    rows, cols = shapes['shape']
    row_chunk, col_chunk = shapes['chunk_grid']['configuration']['chunk_shape']
    # The signed public object serves the byte range of a metadata-only JSON file.
    data, proof = deepowt['public'](root+'/zarr.json', FIRST_META, params={'admission_header_prefix': FIRST_META},
                         extra_headers={'Range': f'bytes=0-{FIRST_META-1}'})
    assert proof['status'] == 206 and proof['range'].startswith(f'bytes 0-{FIRST_META-1}/')
    packet = burst_packet(data)
    assert packet['samples_per_line'] == cols
    t0 = GPS_EPOCH + timedelta(seconds=packet['coarse_time'] - 18, microseconds=packet['fine_time']*1e6)
    approx_last = t0+timedelta(seconds=(rows-1)*packet['pri'])
    return dict(number=number, mode=MODES[packet['swath_number']], header_start=t0, last=approx_last,
                pri=packet['pri'], rows=rows, cols=cols, row_chunk=row_chunk, col_chunk=col_chunk,
                object_path=group, metadata=[proof, shape_receipt])


def labeled_events(clues):
    points, proof = deepowt['small_table']('DeepOWT_pnt_locations.parquet')
    assert json.loads(points.schema.metadata[b'geo'])['columns']['geometry']['crs']['id'] == {
        'authority': 'EPSG', 'code': 4326}
    locations = shapely.from_wkb(points['geometry'].to_pylist())
    ids = points['unit_id'].to_pylist()
    tree = shapely.STRtree(locations)
    candidate = {n: {ids[i]: locations[i] for i in tree.query(g,predicate='covers')}
                 for n,g in clues.items()}
    keep = set().union(*(set(points) for points in candidate.values()))
    series = deepowt['PortalFile']()
    relevant = deepowt['relevant_chunks'](series.metadata, keep)
    rows = []
    for group, plan in relevant.items():
        series.ranges = deepowt['read_group'](series, plan)
        data = pq.ParquetFile(series, metadata=series.metadata, pre_buffer=False).read_row_group(
            group, columns=deepowt['COLS'], use_threads=False)
        data = data.filter(pc.is_in(data['unit_id'], value_set=pa.array(sorted(keep), type=data['unit_id'].type)))
        rows.extend(row for row in data.to_pylist() if row['gold_label'] in {'water','deployed turbine'})
    out = {}
    for name, pts in candidate.items():
        codes = CASES[name.rsplit('_',1)[-1]]
        by_time, grd_proof = deepowt['catalogue_grd'](name)
        _, joined = deepowt['only_exact'](rows, pts, by_time)
        labels = []
        grd_end_by_name = {label: name_time(deepowt['parse'](label)[2])
                           for values in by_time.values() for label,_ in values}
        for (uid, start), pairs in joined.items():
            if len({tuple(r.values()) for r,_ in pairs}) != 1:
                raise ValueError('Conflicting exact expert event keys')
            r = pairs[0][0]
            if r['gold_label'] == codes['label']:
                labels.append((uid, pts[uid], r['is_test'], name_time(start),
                               max(grd_end_by_name[n] for _,n in pairs)))
        out[name] = (labels, grd_proof)
    return out, dict(point_receipt=proof, temporal_read=series.received,
                     temporal_group_indices=list(relevant), temporal_ranges=series.receipts)


def match_bursts(raw, asf, refs):
    opportunities = []
    ambiguous = 0
    for burst in raw:
        mate = [x for x in asf if x['mode'] == burst['mode'] and
                abs((x['first']-burst['header_start']).total_seconds()) <= BURST_TIME_TOL_S]
        if len(mate) > 1:
            ambiguous += 1
        if len(mate) != 1:
            continue
        match = mate[0]
        covered = [(ref, test) for ref, point, test,start,end in refs
                   if max(start, burst['header_start'],match['first']) < min(end, burst['last'],match['last'])
                   and match['geom'].covers(point)]
        opportunities.append((burst, match, covered))
    return opportunities, ambiguous


def plan_objects(burst):
    root = burst['object_path']+'/echo/c'
    objects, proof = list_paths(root, 130_000, recursive=True)
    present = {tuple(map(int, row['path'][len(root)+1:].split('/'))): row['size']
               for row in objects if row['type'] == 'file' and row['path'].startswith(root+'/')}
    assert len(present) == len(objects) and all(len(v)==2 and n>0 for v,n in present.items())
    grid_shape = tuple(math.ceil(n/c) for n,c in ((burst['rows'],burst['row_chunk']), (burst['cols'],burst['col_chunk'])))
    grid = {(row,col) for row in range(grid_shape[0]) for col in range(grid_shape[1])}
    if not present.keys() <= grid:
        raise ValueError('Public objects are outside the declared array grid')
    # This is a bounded full-width, central aperture budget. It does not locate the targets in pulse/range bins.
    first = (burst['rows']-MIN_PULSES)//2
    past = first+MIN_PULSES
    rows = range(first//burst['row_chunk'], (past-1)//burst['row_chunk']+1)
    needed = {(row,col) for row in rows for col in range(grid_shape[1])}
    reachable = needed & present.keys()
    sizes = sum(present[c] for c in reachable)
    return dict(shape=[burst['rows'],burst['cols']], chunk=[burst['row_chunk'],burst['col_chunk']],
                shape_chunks=len(grid), listed_chunks=len(present), missing_chunks=len(grid-present.keys()),
                fixed_center_pulses=[first,past], fixed_center_chunk_rows=list(rows),
                fixed_center_start_utc=utc_iso(burst['header_start']+timedelta(seconds=first*burst['pri'])),
                fixed_center_last_utc=utc_iso(burst['header_start']+timedelta(seconds=(past-1)*burst['pri'])),
                required_objects=len(needed), listed_required_objects=len(reachable),
                required_compressed_bytes=sizes, within_16mib=needed==reachable and sizes<=APERTURE_OBJECT_CAP,
                inventory_receipt=proof)


def run(cache, picked):
    raw_catalogue = deepowt['registry'](cache)
    chosen = {n: g for n,g in raw_catalogue.items() if n.rsplit('_',1)[-1] in picked}
    assert len(chosen) == len(picked)
    results = {}
    with ThreadPoolExecutor(2) as controls:
        expert = controls.submit(labeled_events, chosen)
        for name in chosen:
            case = name.rsplit('_',1)[-1]
            path = family(name)
            with ThreadPoolExecutor(7) as executor:
                catalogue = executor.submit(asf_bursts, name, CASES[case]['bounds'])
                objects, parent_proof = list_paths(path, 40_000, recursive=False)
                numbers = sorted(int(x['path'].split('_')[-1]) for x in objects if x['type']=='directory'
                                 and re.search(r'/burst_\d+$',x['path']))
                assert 1 <= len(numbers) <= MAX_BURSTS and numbers==list(range(len(numbers)))
                bursts = list(executor.map(lambda no: native_burst(path,no),numbers))
                asf, asf_proof = catalogue.result()
            events, event_proof = expert.result()
            refs, grd_proof = events[name]
            matches, namb = match_bursts(bursts, asf, refs)
            # Stop before accessing echo data. For the 2 most supported groups, read object lists only.
            supported = [e for e in matches if e[0]['rows'] >= MIN_PULSES and e[2]]
            supported.sort(key=lambda triple:(-sum(test for _,test in triple[2]), -len(triple[2]), triple[0]['number']))
            checked = {b['number']:plan_objects(b) for b,_,_ in supported[:2]}
            results[case] = dict(raw_product=name, official_grd_metadata=grd_proof, expert_events=len(refs),
                                 expert_counts={'test':sum(r[2] for r in refs),'train':sum(not r[2] for r in refs)},
                                 parent_tree=parent_proof, native_groups=len(bursts), asf_metadata=asf_proof,
                                 asf_subswath_counts=Counter(x['mode'] for x in asf), matched_groups=len(matches),
                                 ambiguous_groups=namb, unmatched_groups=len(bursts)-len(matches),
                                 supported_groups=len(supported),
                                 supported_unique_expert=len({uid for _,_,ls in supported for uid,_ in ls}),
                                 supported_unique_expert_test=len({uid for _,_,ls in supported for uid,t in ls if t}),
                                 object_plans=checked, unique_object_plan_expert_count=len({uid for b,_,ls in supported
                                       if b['number'] in checked and checked[b['number']]['within_16mib'] for uid,_ in ls}),
                                 native_metadata_bytes=sum(x['bytes'] for b in bursts for x in b['metadata']),
                                 groups=[dict(group=b['number'], swath=b['mode'], official_concept=a['id'],
                                              official_title=a['title'], first_native=utc_iso(b['header_start']),
                                              annotated_last_estimate=utc_iso(b['last']), first_asf=utc_iso(a['first']),
                                              start_delta_ms=abs((a['first']-b['header_start']).total_seconds())*1000,
                                              expert_events=len(c),expert_test=sum(t for _,t in c),
                                              metadata=b['metadata']) for b,a,c in matches],
                                 unmapped_native_num=[b['number'] for b in bursts if b['number'] not in
                                                     {n['number'] for n,_,_ in matches}])
            print(case,{k:v for k,v in results[case].items() if k in ('expert_events','native_groups', 'matched_groups', 'supported_groups','supported_unique_expert','supported_unique_expert_test','unique_object_plan_expert_count')},flush=True)
    return dict(cases=results, deepowt=event_proof, raw_echo_bytes=0, target_range_or_pulse_index_verified=False,
                rd_or_scores_read=False, third_party_coordinates_saved=False)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('ordinary_catalogue_cache', type=Path)
    cli.add_argument('--case', choices=sorted(CASES), action='append')
    opts = cli.parse_args()
    result = run(opts.ordinary_catalogue_cache, set(opts.case or CASES))
    label = '_'.join(sorted(result['cases']))
    (HERE/f'result_{label}.json').write_text(json.dumps(result,sort_keys=True,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()
