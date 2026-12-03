"""Read a bounded exact public NOAA projection and fixed marine water for the fourth Dec 4 case."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import json
from math import cos, radians
from pathlib import Path
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import requests
from shapely.geometry import box
from shapely.ops import transform, unary_union

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path[:0] = [str(PUBLIC / name) for name in ('charleston_all_ais_projected_read', 'sf_federal_water_mask')]
import projected_read as sparse
from sf_nhd_water import CLASSES, common_outline, federal_polygons, reference_tracks, projected_area, aggregate

CASE = 'sf_dec04_evening'
URL = 'https://ocmgeodatastor1.blob.core.windows.net/marinecadastre/ais2024/ais-2024-12-04.parquet'
SIZE = 237_703_766
ETAG = '0x8DDB03540372ACB'
MAX_BYTES = 35*1024**2
WALL_SECONDS = 380
sparse.SIZE, sparse.ETAG = SIZE, ETAG


def published(name, value):
    (HERE/name).write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf8')


def official_footer():
    with requests.Session() as client:
        client.trust_env = False
        md, n, etag, length = sparse.footer(client, URL)
    if (n,etag,md.num_rows,md.num_row_groups,length)!=(SIZE,ETAG,7_583_355,8,25_261):
        raise ValueError('NOAA immutable source shape changed')
    return md, length


def parts(md, groups, fields):
    chunks = []
    for g in groups:
        rg = md.row_group(g)
        for name in fields:
            c = rg.column(md.schema.names.index(name))
            first = min(c.data_page_offset, c.dictionary_page_offset or c.data_page_offset)
            chunks.append(sparse.Part(g,name,first,first+c.total_compressed_size))
    return chunks


def parse_part(spans, md, group, columns):
    payload = pq.ParquetFile(sparse.SparseFile([(0,b'PAR1'),*spans], SIZE), metadata=md,
                             pre_buffer=False, page_checksum_verification=True)
    return payload.read_row_group(group, columns=columns, use_threads=False)


def target_times(md, center, deadline):
    left,right = (np.datetime64((center+timedelta(seconds=q)).replace(tzinfo=None),'us') for q in (-180,180))
    col = md.schema.names.index('base_date_time')
    groups=[]
    for g in range(md.num_row_groups):
        values = md.row_group(g).column(col).statistics
        if values is None or not values.has_min_max or (np.datetime64(values.min)<=right and left<=np.datetime64(values.max)):
            groups.append(g)
    candidates, summaries = {}, {}
    def compute(item, spans):
        tab = parse_part(spans, md, item.group, [item.col])
        if tab.num_rows != md.row_group(item.group).num_rows:
            raise ValueError('Decoded row count differs from footer')
        times = tab.column(0).to_numpy()
        indices = np.flatnonzero((left<=times)&(times<=right))
        candidates[item.group] = (indices,times[indices])
        summaries[str(item.group)] = dict(rows_read=len(times),window_rows=len(indices),ordinal_buckets_65536=dict(Counter(str(i//65536) for i in indices)),
                                          ordinal_min=int(indices.min()) if indices.size else None,
                                          ordinal_max=int(indices.max()) if indices.size else None)
    plan = parts(md,groups,['base_date_time'])
    def stage(transfer):
        published('time_stage.json',dict(source=URL,source_etag=ETAG,source_size=SIZE,footer_validated_bytes=25_261,
                                         groups_with_overlapping_minmax=groups,groups_decoded=summaries,transfer=transfer))
    transfer=dict(requests=0)
    sparse.MAX_BYTES=sum(p.length for p in plan)
    verified, spans = sparse.transport(URL,plan,transfer,max(1,deadline-time.monotonic()))
    for item in verified:
        compute(item,[(off, data) for off, data in spans if item.start<=off<item.stop])
    stage(transfer)
    return candidates, transfer


def water_and_fused(scene):
    geometry = common_outline(scene['radar'])
    interval = tuple(datetime.fromisoformat(scene['radar']['tx_ref_times_utc'][i]) for i in (0,2))
    decision_region = box(*geometry.buffer(.002).bounds)
    with ThreadPoolExecutor(3) as workers:
        a = workers.submit(reference_tracks,geometry,scene,interval)
        parts = list(workers.map(lambda args:federal_polygons(decision_region,*args), CLASSES))
        tracks, provenance = a.result()
    x,y = geometry.centroid.coords[0][:2]
    mx,my = 111319.491*cos(radians(y)),111132.954
    forward = lambda x0,y0: ((x0-x)*mx,(y0-y)*my)
    inverse = lambda x0,y0: (x0/mx+x,y0/my+y)
    projected = transform(forward,unary_union([layer for layer,_ in parts]))
    tight_mask = transform(inverse,projected.buffer(-20)).intersection(geometry)
    receipt = dict(case=CASE, radar=scene['radar'], public_source_layers=[p[1] for p in parts],
                   fused_replay=provenance, geographic_common_km2=projected_area(geometry,y,x),
                   mapped_marine_km2=projected_area(geometry.intersection(transform(inverse,projected)),y,x),
                   mapped_marine_inward20m_km2=projected_area(tight_mask,y,x),
                   fused_aggregate=aggregate(tracks,geometry,tight_mask,interval),
                   AIS_rows_written=0, new_radar_signal_bytes=0, formal_scoring=False)
    published('water_and_fused.json',receipt)
    print(json.dumps({key:receipt[key] for key in ('mapped_marine_inward20m_km2','fused_aggregate')}),flush=True)
    return geometry, tight_mask, interval


def main():
    md, _ = official_footer()
    prior=json.loads((PUBLIC/'independent_open_pair_novel/sf_pair.json').read_bytes())
    scene=prior['scenes'][CASE]
    a,b = (datetime.fromisoformat(scene['radar']['tx_ref_times_utc'][i]) for i in (0,2))
    center=a+(b-a)/2
    with ThreadPoolExecutor(2) as pool:
        mask = pool.submit(water_and_fused,scene)
        selected, receipt = target_times(md,center,time.monotonic()+WALL_SECONDS)
        active = [g for g,(ix,_) in selected.items() if len(ix)]
        cost = sum(p.length for p in parts(md, active, ['geometry','mmsi','vessel_type','sog']))
        print(json.dumps(dict(active_group_count=len(active), active_groups=active,
                              full_projected_compressed_bytes=cost, time_bytes=receipt['accepted_bytes'])),flush=True)
        try:
            mask.result()
        except (requests.RequestException,ValueError,OSError,AssertionError) as failure:
            published('water_and_fused.json',dict(case=CASE,failed=type(failure).__name__,formal_scoring=False))


if __name__=='__main__':
    main()
