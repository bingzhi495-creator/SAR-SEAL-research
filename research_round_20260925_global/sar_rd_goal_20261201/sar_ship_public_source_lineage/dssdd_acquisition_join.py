"""Audit source lineage through the author's pinned XML and official Sentinel-1 catalogues."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output
from urllib.parse import urlsplit

import requests
from shapely.geometry import Polygon

from probe import fetch, S1, RD, DSS_RAW


CMR = 'https://cmr.earthdata.nasa.gov/search/granules.json'
CDSE = 'https://catalogue.dataspace.copernicus.eu/odata/v1/Products'
ZIPPER = 'https://zipper.dataspace.copernicus.eu/odata/v1/Products'
ESA_RF = 'https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/'
REVISION = DSS_RAW.rsplit('/', 2)[-2]


def utc(s):
    return datetime.strptime(s.upper(), '%Y%m%dT%H%M%S')


def product_parts(product):
    fields = product.split('_')
    return fields[0], fields[-3], fields[-2], utc(fields[-5]), utc(fields[-4])


def audit_delivery(url):
    headers = {'Accept-Encoding': 'identity', 'Range': 'bytes=0-255'}
    with requests.Session() as session:
        session.auth = lambda request: request
        with session.get(url, headers=headers, timeout=(6, 15), stream=True, allow_redirects=False) as response:
            header = response.raw.read(256)
            dest = urlsplit(response.headers.get('Location', ''))
            record = {'official_source': url, 'status': response.status_code, 'body_bytes_read': len(header),
                      'range_success': response.status_code == 206 and header.startswith(b'PK\x03\x04'),
                      'redirect_host': dest.hostname, 'redirect_scheme': dest.scheme or None}
            if response.status_code == 307 and dest.hostname == 'sentinel1.asf.alaska.edu' and not dest.query and not dest.fragment:
                return record, dest.geturl()
            return record, None


def polygon(entry):
    lat_lon = [float(x) for x in entry['polygons'][0][0].split()]
    return Polygon(zip(lat_lon[1::2], lat_lon[0::2])).buffer(0)


def catalogue(product, chips):
    sat, orbit, take, start, stop = product_parts(product)
    matching = {'provider': 'ASF', 'producer_granule_id[]': f'{sat}_IW_RAW__*_{orbit}_{take}_*',
                'options[producer_granule_id][pattern]': 'true', 'page_size': 200}
    raw_entries = json.loads(fetch(CMR, 900_000, params=matching))['feed']['entry']
    slc_entries = json.loads(fetch(CMR, 28_000, params={'provider':'ASF','producer_granule_id':product}))['feed']['entry']
    slc, = [x for x in slc_entries if x['producer_granule_id'] == product and x['title'].endswith('-SLC')]
    scene = polygon(slc)
    receipts = []
    for x in raw_entries:
        if not x['title'].endswith('-RAW'):
            continue
        name = x['producer_granule_id']
        a, b, c, rs, re = product_parts(name)
        overlap = (min(stop,re) - max(start,rs)).total_seconds()
        if (a,b,c) != (sat,orbit,take) or overlap <= 0:
            continue
        footprint = polygon(x)
        receipts.append((overlap, footprint.intersection(scene).area/scene.area, name, x))
    overlap, shared, name, raw = max(receipts, key=lambda item:item[:3])
    details = json.loads(fetch(CDSE, 32000, params={'$filter': f"Name eq '{name}.SAFE'",
                         '$select':'Id,Name,ContentDate,ContentLength,Online'}))
    cdse, = details['value']
    asf, = [x['href'] for x in raw['links'] if urlsplit(x.get('href','')).hostname == 'datapool.asf.alaska.edu']
    with ThreadPoolExecutor(max_workers=2) as pool:
        asf_future = pool.submit(audit_delivery, asf)
        cdse_future = pool.submit(audit_delivery, f"{ZIPPER}({cdse['Id']})/$zip")
        asf_record, canonical = asf_future.result()
        cdse_record, _ = cdse_future.result()
    canonical_record, _ = audit_delivery(canonical) if canonical else (None, None)
    return {'source_SLC':product, 'source_SLC_catalogue_id':slc['id'], 'labelled_chips_with_complete_parent':len(chips),
            'labels_by_author_split':dict(Counter(chip[0] for chip in chips)),
            'RAW':name, 'ASF_RAW_catalogue_id':raw['id'], 'CDSE_RAW_catalogue_uuid':cdse['Id'],
            'CDSE_nominal_payload_size_bytes':cdse['ContentLength'], 'CDSE_online':cdse['Online'],
            'matching_RAW_science_slices_intersecting_SLC_in_UTC':len(receipts),
            'start_delta_seconds':(start-product_parts(name)[3]).total_seconds(),
            'integer_utc_second_temporal_overlap_seconds':overlap,
            'fraction_of_nominal_SLC_polygon_shared_with_selected_RAW_in_lonlat_plane':shared,
            'official_catalogue_urls':[CMR,CDSE],
            'delivery_probes':{'ASF_listed':asf_record,'ASF_canonical':canonical_record,'CDSE_zipper':cdse_record}}


def rfinject(rf_path):
    result = defaultdict(set)
    for name in json.loads(rf_path.read_bytes()):
        sat = name[:3].upper()
        groups = RD.fullmatch(name)
        if groups:
            stamp, _, orbit, take = groups.groups()
            result[(sat,orbit,take.upper())].add(utc(stamp))
    if sum(map(len,result.values())) != 145:
        raise ValueError(f'Expected 145 ordinary RFInject products, found {sum(map(len,result.values()))}')
    return result


def scan(checkout, rf_names):
    revision = check_output(['git','-C',str(checkout),'rev-parse','HEAD'], text=True).strip()
    if revision != REVISION:
        raise ValueError('DSSDD sparse checkout revision differs')
    parents = defaultdict(set)
    files_per_chip = defaultdict(dict)
    total = Counter()
    file_types = Counter()
    dig = sha256()
    xmls = sorted((checkout/'annotations').rglob('*.xml'))
    for path in xmls:
        name = path.relative_to(checkout).as_posix()
        blob = path.read_bytes()
        if len(blob)>64000:
            raise ValueError('Unexpectedly large DSSDD XML')
        dig.update(name.encode()+b'\0'+sha256(blob).digest())
        _, kind, split, filename = name.split('/')
        file_types[kind] += 1
        pair = (split,filename)
        keys = set(S1.findall(blob.decode('utf-8-sig')))
        files_per_chip[pair][kind] = keys
        total['xml_bytes'] += len(blob)
        total['xml_files_with_parent'] += bool(keys)
    if len(xmls)!=2472 or len(files_per_chip)!=1236:
        raise ValueError('Incomplete pinned DSSDD XML checkout')
    for unit, types in files_per_chip.items():
        keys = set().union(*types.values())
        if len(keys)>1:
            raise ValueError('Conflicting parent acquisition keys within the same image chip')
        for key in keys:
            parents[key].add(unit)
    inventory = rfinject(rf_names)
    joined = [key for key in parents if product_parts(key)[:3] in inventory]
    starts = [product_parts(s)[3] for s in parents]
    ranked = sorted(parents,key=lambda key:(-len(parents[key]),key))
    with ThreadPoolExecutor(max_workers=3) as pool:
        candidates = list(pool.map(lambda k: catalogue(k,parents[k]),ranked[:3]))
    summary = {'publisher_revision':revision, 'xml_paths_bytes_digest_sha256':dig.hexdigest(),
               'xml_files':len(xmls),'xml_files_by_box_type':dict(file_types), 'xml_bytes':total['xml_bytes'],
               'xml_files_with_parent':total['xml_files_with_parent'],
               'labelled_chips':len(files_per_chip),'chips_with_parent':sum(len(c) for c in parents.values()),
               'distinct_SLC_parents':len(parents),
               'SLC_parent_start_span':[min(starts).isoformat()+'Z',max(starts).isoformat()+'Z'],
               'SLC_parent_count_crossing_publisher_splits':sum(len({chip[0] for chip in values})==2 for values in parents.values()),
               'clean_RFinject_inventory_sha256':sha256(rf_names.read_bytes()).hexdigest(),
               'clean_RFinject_products':sum(map(len,inventory.values())),
               'SLC_exact_satellite_absolute_orbit_datatake_join_RFinject':sorted(joined),
               'minimum_start_utc_gap_seconds_prespatial':min(abs((p-r).total_seconds()) for p in starts for values in inventory.values() for r in values),
               'all_author_recovered_SLC_parent_products':sorted(parents),
               'three_densest_chips_by_recovered_source':candidates,
               'formal_truth_added':0,'formal_sea_area_km2_added':0,'score_status':'not_run'}
    return summary


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('publisher_sparse_checkout', type=Path)
    cli.add_argument('ordinary_rfinject_names_json', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    summary = scan(args.publisher_sparse_checkout,args.ordinary_rfinject_names_json)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)+'\n',
                           encoding='utf-8')
