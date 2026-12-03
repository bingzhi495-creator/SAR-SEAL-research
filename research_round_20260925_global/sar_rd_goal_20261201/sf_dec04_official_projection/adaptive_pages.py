"""Finish the nationwide six-minute projection using only necessary Parquet pages."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime
import json
from threading import Lock
import time

import numpy as np
import shapely
from pyarrow import array, int32
import requests

import intake
from intake import CASE, ETAG, HERE, PUBLIC, SIZE, URL, published, sparse
from page_projection import DICTIONARY_PAGE, decode_page, index_column

BUDGET = 35*1024**2
HEADER_BYTES = 256
BUCKET = 65536
FIELDS = ('mmsi','vessel_type','sog')


class Transport:
    def __init__(self, prior_bytes, budget):
        self.deadline = time.monotonic()+300
        self.charged = prior_bytes
        self.budget = budget
        self.bytes = Counter()
        self.requests = 0
        self.errors = Counter()
        self.lock = Lock()

    def read(self, group, name, start, length, stage):
        with self.lock:
            if self.charged+length>self.budget:
                raise ValueError('Budget exhausted before scheduling another exact range')
            self.charged += length
        part=sparse.Part(group,name,start,start+length)
        _item, raw, requests_count, errors = sparse.get_exact(URL,part,self.deadline)
        with self.lock:
            self.bytes[stage] += len(raw)
            self.requests += requests_count
            self.errors.update(errors)
        if len(raw)!=length:
            raise TimeoutError(f'Could not receive complete {stage} exact byte range')
        return raw

    def receipt(self):
        return dict(accepted_by_stage=dict(self.bytes),accepted_bytes=sum(self.bytes.values()),
                    charged_bytes_against_stage_budget=self.charged,exact_requests=self.requests,
                    errors=dict(self.errors),maximum_bytes=self.budget)


def describe(md, group, name):
    n=md.schema.names.index(name)
    column=md.schema.column(n)
    rg=md.row_group(group)
    kind=column.physical_type
    if column.max_definition_level!=1 or column.max_repetition_level!=0 or column.logical_type.type!='NONE' and name!='base_date_time':
        raise ValueError('Page subset decoder only admits the verified flat optional source fields')
    src=rg.column(n)
    if src.compression!='SNAPPY' or src.num_values!=rg.num_rows:
        raise ValueError('Unsupported encoding or wrong row count in source column')
    offset=min(src.data_page_offset,src.dictionary_page_offset or src.data_page_offset)
    return kind,offset,offset+src.total_compressed_size,rg.num_rows


def collect_indexes(md, scope, network):
    def one(key):
        group,name=key
        physical,start,stop,rows=describe(md,group,name)
        read=lambda a,n:network.read(group,name,a,n,'index_headers')
        return key,(physical,index_column(read,group,name,start,stop,rows,network.deadline))
    with ThreadPoolExecutor(16) as pool:
        return dict(pool.map(one,scope))


def get_pages(indexes, intervals, network, stage):
    parts=[]
    dictionaries={}
    for key,(physical,pages) in indexes.items():
        dictionary=next((p for p in pages if p.page_type==DICTIONARY_PAGE),None)
        regions=intervals[key]
        selected=[p for p in pages if p.page_type!=DICTIONARY_PAGE and any(p.first_row<b and a<p.stop_row for a,b in regions)]
        if any(p.uses_dictionary for p in selected):
            if dictionary is None:
                raise ValueError('Selected dictionary page is unavailable')
            dictionaries[key]=dictionary
        parts.extend(selected)
    plan=sum(p.length for p in (*parts,*dictionaries.values()))
    if network.charged+plan>network.budget:
        raise ValueError(f'Full exact {stage} selected page payload exceeds remaining budget: {plan}')
    print(f'{stage} plans {len(parts)} pages and {len(dictionaries)} dictionaries over {plan} bytes',flush=True)
    def one(p):
        return network.read(p.group,p.name,p.start,p.length,stage)
    by_key=defaultdict(list)
    with ThreadPoolExecutor(10) as pool:
        dict_data={k:(p,raw) for (k,p),raw in zip(dictionaries.items(),pool.map(one,dictionaries.values()))}
        for p,raw in zip(parts,pool.map(one,parts)):
            key=(p.group,p.name)
            decoded=decode_page(p,raw,indexes[key][0],dict_data)
            by_key[key].append((p,decoded))
    return by_key,dict(selected_page_count=len(parts),dictionaries=len(dictionaries),planned_bytes=plan,
                       selected_extents=[asdict(p) for p in parts], dictionary_extents=[asdict(p) for p in dictionaries.values()])


def read_times_by_bucket(md, prior, network, lo,hi):
    expected= {int(g):row['ordinal_buckets_65536'] for g,row in prior['groups_decoded'].items() if row['window_rows']}
    scope = {(g,'base_date_time'): [(int(which)*BUCKET,(int(which)+1)*BUCKET) for which in buckets] for g,buckets in expected.items()}
    parts,report=get_pages(collect_indexes(md,scope,network),scope,network,'replay_time_pages')
    target={}
    for (g,_),pages in parts.items():
        indices,stamps=[],[]
        for page,values in pages:
            times=values.cast('timestamp[ms]').to_numpy()
            ix=np.flatnonzero((lo<=times)&(times<=hi))
            indices.extend(ix+page.first_row)
            stamps.extend(times[ix])
        if dict(Counter(str(i//BUCKET) for i in indices))!=expected[g]:
            raise ValueError('Time-page readback fails exhaustive timestamp side-count')
        target[g]=dict(zip(indices,stamps))
    if set(target)!=set(expected):
        raise ValueError('Some earlier target groups did not complete this exact replay')
    return target,report


def coalesce(rows):
    return [(i,i+1) for i in sorted(rows)]


def points_by_row(md, targets, outlines, network):
    broad=outlines.buffer(.018).bounds
    scope={(g,'geometry'):coalesce(times) for g,times in targets.items()}
    data,report=get_pages(collect_indexes(md,scope,network),scope,network,'geometry_pages')
    local={}
    counts={}
    for (g,_),pages in data.items():
        indices=np.array(sorted(targets[g]),dtype='int64')
        stored={}
        metrics=Counter()
        for page,values in pages:
            low,high=np.searchsorted(indices,(page.first_row,page.stop_row))
            rows=indices[low:high]
            selected=values.take(array(rows-page.first_row,type=int32())).to_pylist()
            geometry=shapely.from_wkb(selected,on_invalid='ignore')
            x,y=shapely.get_x(geometry),shapely.get_y(geometry)
            valid = np.isfinite(x)&np.isfinite(y)
            within=(broad[0]<=x)&(x<=broad[2])&(broad[1]<=y)&(y<=broad[3])
            metrics.update(decoded_times=len(rows),valid_points=int(valid.sum()),expanded_box=int(within.sum()),
                           inside_outline=int(shapely.covers(outlines, geometry).sum()))
            stored.update((int(rows[k]),(targets[g][rows[k]],float(x[k]),float(y[k]))) for k in np.flatnonzero(within))
        if metrics['decoded_times']!=len(targets[g]):
            raise ValueError('A timestamped row did not receive a matching geometry sample')
        local[g]=stored
        counts[g]=dict(metrics)
    return local,counts,report


def tracks_by_row(md, local, network):
    scope={(g,field):coalesce(rows) for g,rows in local.items() if rows for field in FIELDS}
    data,report=get_pages(collect_indexes(md,scope,network),scope,network,'identity_type_speed_pages')
    rows=defaultdict(dict)
    for (group,field),pages in data.items():
        ordered=np.array(sorted(local[group]))
        for page,values in pages:
            low,high=np.searchsorted(ordered,(page.first_row,page.stop_row))
            selected=ordered[low:high]
            datum=values.take(array(selected-page.first_row,type=int32())).to_pylist()
            for row,value in zip(selected,datum):
                rows[group,int(row)][field]=value
    if len(rows)!=sum(map(len,local.values())) or any(set(packet)!=set(FIELDS) for packet in rows.values()):
        raise ValueError('Incomplete identity/speed join; no partial counts are publishable')
    tracks=defaultdict(set)
    for (group,row),packet in rows.items():
        key=packet['mmsi']
        if not key or not 100_000_000<=key<1_000_000_000:
            continue
        when,x,y=local[group][row]
        seconds=int(when.astype('datetime64[ms]').astype('int64'))/1000.
        vessel_type=packet['vessel_type'] if packet['vessel_type'] is not None else -1
        sog=packet['sog'] if packet['sog'] is not None and np.isfinite(packet['sog']) else -1.
        tracks[key].add((seconds,x,y,vessel_type,sog))
    return tracks,report


def run(complete=False):
    prior=json.loads((HERE/'time_stage.json').read_bytes())
    if not prior['transfer']['complete'] or prior['source_etag']!=ETAG or prior['source_size']!=SIZE:
        raise ValueError('Missing complete independently verified original time projection')
    footer_bytes=prior['footer_validated_bytes']+8
    old_bytes=prior['transfer']['accepted_bytes']+2*footer_bytes
    network=Transport(footer_bytes if complete else old_bytes,36*1024**2 if complete else BUDGET)
    md,_=intake.official_footer()
    scene=json.loads((PUBLIC/'independent_open_pair_novel/sf_pair.json').read_bytes())['scenes'][CASE]
    clock=tuple(datetime.fromisoformat(scene['radar']['tx_ref_times_utc'][i]) for i in (0,2))
    mid=clock[0]+(clock[1]-clock[0])/2
    lo,hi=(np.datetime64((mid+intake.timedelta(seconds=d)).replace(tzinfo=None),'us') for d in (-180,180))
    receipt=dict(source=URL,etag=ETAG,phase='time_replay',original_ais_rows_written=0,radar_signal_bytes_read=0,
                 formal_scoring=False,complete_time_footprint_reference_scope=False,
                 budget_scope='single target replay' if complete else 'cumulative initial campaign')
    try:
        with ThreadPoolExecutor(1) as executor:
            water=executor.submit(intake.water_and_fused,scene)
            positions,receipt['time_page_replay']=read_times_by_bucket(md,prior,network,lo,hi)
            receipt['phase']='geometry'
            outline,mask,interval=water.result()
            local,receipt['geometry_row_counts'],receipt['geometry_projection']=points_by_row(md,positions,outline,network)
            receipt['phase']='identity'
            tracks,receipt['identity_projection']=tracks_by_row(md,local,network)
            receipt['official_reference_counts']=intake.aggregate(tracks,outline,mask,interval)
            receipt['complete_time_footprint_reference_scope']=True
            receipt['phase']='done'
    except (ValueError, OSError, requests.RequestException) as failure:
        receipt['terminal']=dict(type=type(failure).__name__,detail=str(failure)[:160])
    receipt['transport']=network.receipt()
    published('completed_result.json' if complete else 'result.json',receipt)
    print(json.dumps({k:receipt[k] for k in ('phase','transport','official_reference_counts','terminal') if k in receipt}),flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--complete',action='store_true',help='Use a separate, bounded targeted replay after the initial 35 MiB campaign')
    run(parser.parse_args().complete)
