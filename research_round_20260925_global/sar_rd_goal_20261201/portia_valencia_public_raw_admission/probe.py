"""Join the public PORTIA v2 annotation inventory to nominal Valencia IW Level-0 metadata."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta
import io
import json
from pathlib import Path
import re
from urllib.parse import parse_qs, quote, urlsplit
from zipfile import ZipFile

import requests
from shapely.geometry import Point, shape


HERE = Path(__file__).resolve().parent
ZENODO = 'https://zenodo.org/api/records/21409381'
CODE = 'https://gitlab.com/api/v4/projects/smaug2%2Fportia-dataset-pipeline/repository/files/'
CDSE = 'https://catalogue.dataspace.copernicus.eu/odata/v1/Products'
CMR = 'https://cmr.earthdata.nasa.gov/search/granules.json'
FILES = ('PORTIA_Binary_Detection.zip', 'PORTIA_Single_Vessel_Classification.zip', 'PORTIA_Multi_Label_Monitoring.zip', 'PORTIA_Metadata.zip')
METHODS = ('scripts/04_curate_benchmark.py',)
COLLECTION = 'C1214470561-ASF'
WINDOW = timedelta(seconds=3)
PAIRING_PAD = timedelta(seconds=60)
MAX_ANNOTATION_BYTES = 3 * 1024 * 1024


def fetch(url, limit, **kwargs):
    with requests.Session() as session:
        session.trust_env = False
        session.headers['Accept-Encoding'] = 'identity'
        with session.get(url, timeout=25, stream=True, allow_redirects=False, **kwargs) as response:
            body = response.raw.read(limit+1, decode_content=True)
            if len(body)>limit:
                raise ValueError('Response exceeded budget')
            response.raise_for_status()
            return body


def utc(value):
    return datetime.fromisoformat(value.replace('Z','+00:00'))


def label_file(spec):
    url = spec['links']['self']
    if urlsplit(url).hostname != 'zenodo.org' or spec['size'] > 1024*1024:
        raise ValueError('Unexpected label archive host or byte count')
    payload = fetch(url, spec['size'])
    labels = {}
    statistics = {}
    csv_splits = 0
    with ZipFile(io.BytesIO(payload)) as data:
        if sum(z.file_size for z in data.infolist()) > 12 * 1024 * 1024:
            raise ValueError('Expanded annotation exceeds memory budget')
        for member in data.infolist():
            if member.filename.endswith('.json'):
                stats = json.loads(data.read(member))
                statistics = {name:stats[name] for name in ('master_total_windows','distance_km','subset_totals')}
            if not member.filename.endswith('.csv'):
                continue
            with data.open(member) as handle:
                rows = csv.DictReader(io.TextIOWrapper(handle, 'utf-8-sig'))
                for row in rows:
                    key = row['window_id']
                    # Exclude the ambiguous "other" group from the explicit civil positive status.
                    civil = any(row[group] == '1' for group in ('tug','pilot','cargo','passenger','support','tanker'))
                    result = (utc(row['start_utc']), int(row['label_vessel']), civil)
                    if key in labels and labels[key] != result:
                        raise ValueError('Manifest disagreement within a benchmark')
                    labels[key] = result
            csv_splits += 1
    return labels, {'network_bytes': len(payload), 'benchmark_windows': len(labels), 'csv_split_count': csv_splits}, statistics


def fixed_sensor():
    path = quote(METHODS[0], safe='')
    payload = fetch(CODE+path+'/raw', 40*1024, params={'ref':'HEAD'})
    match = re.search(r'^HYDROPHONE_COORDS\s*=\s*\(([-\d.]+),\s*([-\d.]+)\)', payload.decode('utf-8'), re.M)
    if match is None:
        raise ValueError('Cannot confirm published static hydrophone coordinate')
    lat, lon = map(float,match.groups())
    return Point(lon,lat), len(payload)


def catalog(sensor, minimum, maximum):
    l = minimum.date().isoformat(); h = (maximum+timedelta(days=1)).date().isoformat()
    filters = ["Collection/Name eq 'SENTINEL-1'", "contains(Name,'_IW_RAW')",
               f'ContentDate/Start ge {l}T00:00:00Z', f'ContentDate/Start lt {h}T00:00:00Z',
               f"OData.CSC.Intersects(area=geography'SRID=4326;{sensor.wkt}')"]
    body = fetch(CDSE, 48*1024, params={'$filter':' and '.join(filters),'$select':'Id,Name,ContentDate,GeoFootprint',
                                      '$top':64,'$count':'true','$orderby':'ContentDate/Start asc'})
    result = json.loads(body)
    if len(result['value']) != result['@odata.count'] or '@odata.nextLink' in result:
        raise ValueError('Nominal Level-0 catalogue did not return all records')
    return result['value'], len(body)


def matches(products, sensor, labels):
    output = []
    for product in products:
        if not shape(product['GeoFootprint']).covers(sensor):
            raise ValueError('Catalogue nominal footprint missed the published hydrophone')
        first,last = [utc(product['ContentDate'][k]) for k in ('Start','End')]
        broad = [row for row in labels.values() if row[0] < last+PAIRING_PAD and row[0]+WINDOW > first-PAIRING_PAD]
        narrow = [row for row in broad if row[0] < last and row[0]+WINDOW > first]
        output.append({'name':product['Name'],'id':product['Id'],'scene_catalogue_time':product['ContentDate'],
                       'strict_all_windows':len(narrow),'strict_ais_positive_windows':sum(row[1] for row in narrow),
                       'strict_explicit_civil_class_windows':sum(row[2] for row in narrow),
                       'expanded_all_windows':len(broad),'expanded_ais_positive_windows':sum(row[1] for row in broad)})
    return output


def known_assets(path, sensor):
    records = json.loads(path.read_text())['queries']
    candidates = []
    for item in records:
        params = parse_qs(urlsplit(item['receipt']['url']).query)
        x0,y0,x1,y1 = map(float,params['bbox'][0].split(','))
        if x0<=sensor.x<=x1 and y0<=sensor.y<=y1:
            candidates.append(item['source'])
    return len(records), candidates


def raw_probe(scene):
    name = scene['name'].removesuffix('.SAFE')
    cdse = f"https://download.dataspace.copernicus.eu/odata/v1/Products({scene['id']})/$value"
    status = {'source':name,'range_requested':'bytes=0-31','payload_bytes':0,'asf_chain':[]}
    listed = fetch(CMR, 48*1024, params={'collection_concept_id':COLLECTION,'producer_granule_id':name,'page_size':2})
    entries = json.loads(listed)['feed']['entry']
    status['asf_cmr_exact_hits'] = len(entries)
    links = (v['href'] for entry in entries for v in entry.get('links',[]))
    follow = next((url for url in links if urlsplit(url).hostname=='datapool.asf.alaska.edu' and
                   urlsplit(url).path.endswith('/'+name+'.zip') and not urlsplit(url).query),None)
    with requests.Session() as session:
        session.trust_env = False
        args = {'headers':{'Range':status['range_requested'],'Accept-Encoding':'identity'},'stream':True,'allow_redirects':False,'timeout':18}
        with session.get(cdse, **args) as response:
            status['cdse_status'] = response.status_code
            if response.status_code == 206:
                status['payload_bytes'] += len(response.raw.read(32))
        for host in ('datapool.asf.alaska.edu','sentinel1.asf.alaska.edu'):
            parsed = urlsplit(follow or '')
            if parsed.scheme!='https' or parsed.hostname!=host or parsed.query:
                break
            with session.get(follow, **args) as response:
                status['asf_chain'].append([host,response.status_code])
                if response.status_code == 206:
                    status['payload_bytes'] += len(response.raw.read(32))
                    break
                follow = response.headers.get('Location')
    if urlsplit(follow or '').hostname == 'urs.earthdata.nasa.gov':
        status['asf_chain'].append(['urs.earthdata.nasa.gov','login redirect'])
    return status


def mirror_probe(scene, known):
    base = 'https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/'
    control = next(asset for asset in known if asset.endswith('_EC7F'))
    tests = [('positive_control', control, 'vh'),('target_vh',scene['name'],'vh'),('target_vv',scene['name'],'vv')]
    result = {}
    with requests.Session() as session:
        # A no-op requests auth handler keeps optional system HTTP proxy routing and disables .netrc.
        session.auth = lambda request: request
        for label, product, polarization in tests:
            tokens = product.lower().split('_')
            zarr = '-'.join((tokens[0],'iw','raw','s',polarization,*tokens[5:9]))+'.zarr'
            url = base+zarr+'/burst_0/echo/zarr.json'
            with session.get(url, headers={'Range':'bytes=0-4095'}, timeout=18, stream=True) as response:
                body = response.raw.read(4096, decode_content=True)
                is_json = 'json' in response.headers.get('Content-Type','') and response.status_code in (200,206)
                result[label] = {'http':response.status_code,'body_bytes_read':len(body),
                                 'echo_array_metadata_valid':is_json and json.loads(body).get('node_type')=='array'}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=HERE/'receipt.json')
    parser.add_argument('--roster',type=Path,default=HERE.parent/'rfinject_full_optical_catalogue_join'/'earth_search.json')
    args = parser.parse_args()
    metadata = json.loads(fetch(ZENODO,64*1024))
    selected = {item['key']:item for item in metadata['files'] if item['key'] in FILES}
    if set(selected)!=set(FILES) or sum(item['size'] for item in selected.values())>=MAX_ANNOTATION_BYTES:
        raise ValueError('Labels do not fit the documented read scope')
    with ThreadPoolExecutor(max_workers=5) as pool:
        station = pool.submit(fixed_sensor)
        files = dict(zip(FILES,pool.map(label_file,(selected[key] for key in FILES)),strict=True))
    times = {}
    label_disagreements = set()
    details = {}
    for key,(windows,numbers,_) in files.items():
        details[key] = numbers
        for ident,label in windows.items():
            old = times.get(ident)
            if old is None:
                times[ident] = label
                continue
            if old[0] != label[0]:
                raise ValueError('Shared audio window has inconsistent UTC clock')
            if old[1:] != label[1:]:
                label_disagreements.add(ident)
            times[ident] = (label[0], max(old[1],label[1]), old[2] or label[2])
    metadata_stats = files[FILES[-1]][2]
    if len(times)!=metadata_stats['master_total_windows']:
        raise ValueError('Merged files did not yield the published window total')
    low,high = min(v[0] for v in times.values()),max(v[0] for v in times.values())
    sensor,code_bytes = station.result()
    items,catalogue_bytes = catalog(sensor,low,high)
    joined = matches(items,sensor,times)
    positives = [v for v in joined if v['strict_explicit_civil_class_windows']>0]
    selected_probe = max(positives,key=lambda v:(v['strict_explicit_civil_class_windows'],v['strict_all_windows']))
    n, bbox = known_assets(args.roster,sensor)
    campaign = [asset for asset in bbox if low.date() <= datetime.strptime(asset.split('_')[5],'%Y%m%dT%H%M%S').date() <= high.date()]
    receipt = {'zenodo_record':21409381,'release_license':metadata['metadata']['license']['id'],
               'shared_windows_with_different_label_flags_in_benchmarks':len(label_disagreements),
               'label_merge_rule':'Positive flag if any of the public benchmark rows reports that flag for the identical window id and timestamp',
               'manifest_inventory':details,'publisher_metadata_summary':metadata_stats,
               'recorded_first_window_start':low.isoformat(),'recorded_last_window_start':high.isoformat(),
               'represented_utc_days':len({v[0].date() for v in times.values()}),'unique_window_ids':len(times),
               'static_hydrophone_public_point_from_code':list(sensor.coords[0]),'public_code_bytes':code_bytes,
               'catalogue_bytes':catalogue_bytes,'catalogue_nominal_scene_count':len(joined),'all_scene_matches':joined,
               'known_raw_roster_count':n,'known_raw_roster_bbox_site_assets':bbox,
               'known_raw_site_asset_campaign_count':len(campaign),
               'selected_peak_overlap_raw_availability':raw_probe(selected_probe),
               'selected_peak_overlap_cc0_rfinject_mirror':mirror_probe(selected_probe,bbox),
               'confirmed_independent_complete_vessel_reference':False,'admitted_native_rd_scene_count':0,'admitted_area_km2':0,
               'audio_bytes_downloaded':0}
    args.output.write_text(json.dumps(receipt,sort_keys=True,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()
