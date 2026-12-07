"""Test Trondheim's public camera archive against nominal time and space of known IW receivers."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
import gzip
import json
import re
import tarfile

from PIL import Image
import requests
from shapely.geometry import Point, box, shape


HERE = Path(__file__).resolve().parent
SAMPLE = ('https://data.archive.sigma2.no/dataset/d3c38c16-e692-42d8-b785-68654a0d5439/'
          'download/Maritime%20Urban%20Tracking%20Maneuver%201.tar.gz')
CDSE = 'https://catalogue.dataspace.copernicus.eu/odata/v1/Products'
SITE = Point(10.3921, 63.4342)
CAMPAIGN_DAYS = ('2024-07-17','2024-07-19')
CAP = 1024**2


def fetch(url, cap, *, params=None, byte_range=False):
    with requests.Session() as session:
        session.auth = lambda request: request
        headers = {'Accept-Encoding':'identity'}
        if byte_range:
            headers['Range']=f'bytes=0-{cap-1}'
        with session.get(url,params=params,headers=headers,stream=True,timeout=(8,20)) as response:
            if response.status_code != (206 if byte_range else 200):
                raise ValueError(f'Unexpected response {response.status_code}')
            body=response.raw.read(cap+1,decode_content=True)
            if len(body)>cap:
                raise ValueError('Response body exceeds the fixed byte limit')
            return body,{'http':response.status_code,'content_range':response.headers.get('Content-Range'),
                         'resolved_hostname':urlsplit(response.url).hostname,'bytes':len(body)}


def camera_prefix():
    prefix,receipt=fetch(SAMPLE,CAP,byte_range=True)
    if receipt['resolved_hostname']!='s3.nird.sigma2.no' or not receipt['content_range'].startswith('bytes 0-1048575/'):
        raise ValueError('Unexpected object source or byte range')
    images=[]
    with tarfile.open(fileobj=gzip.GzipFile(fileobj=BytesIO(prefix)),mode='r|') as tar:
        for member in tar:
            match=re.search(r'/(\d{19})_(left|right)\.jpg$',member.name)
            if not match or not member.isfile() or not 0<member.size<500_000:
                continue
            payload=tar.extractfile(member).read()
            if len(payload)!=member.size:
                raise ValueError('Truncated camera asset')
            with Image.open(BytesIO(payload)) as image:
                width,height=image.size
                is_jpeg=image.format=='JPEG'
                image.verify()
            if not is_jpeg:
                raise ValueError('The scientific image is not JPEG')
            unix_ns=int(match[1]); whole,fraction=divmod(unix_ns,10**9)
            camera_utc=datetime.fromtimestamp(whole,timezone.utc).strftime('%Y-%m-%dT%H:%M:%S')
            images.append({'camera_clock_utc':f'{camera_utc}.{fraction:09d}Z','image_side':match[2],
                           'decoded_dimensions':[width,height],'image_bytes':len(payload),'sha256':sha256(payload).hexdigest()})
            if len(images)==2:
                break
    if len(images)!=2:
        raise ValueError('The prefix did not yield two actual camera frames')
    return receipt | {'verified_frames':images,'pixels_persisted':False}


def footprint_inventory():
    path=HERE.parent/'rfinject_full_optical_catalogue_join'/'earth_search.json'
    rows=json.loads(path.read_text(encoding='utf-8'))['queries']
    site_mothers=[]
    exact_days=[]
    for item in rows:
        args=parse_qs(urlsplit(item['receipt']['url']).query)
        extent=box(*map(float,args['bbox'][0].split(',')))
        name=item['source']
        date=datetime.strptime(name.split('_')[5],'%Y%m%dT%H%M%S').date().isoformat()
        if date in CAMPAIGN_DAYS:
            exact_days.append(name)
        if extent.covers(SITE):
            site_mothers.append(name)
    return {'number_of_public_raw_mothers':len(rows),'all_roster_products_on_either_camera_date':exact_days,
            'camera_anchor_in_nominal_bbox_mothers':site_mothers,
            'verified_raw_mother_polygon':{name:exact_product(name) for name in site_mothers}}


def exact_product(name):
    raw,diag=fetch(CDSE,16*1024,params={'$filter':f"Name eq '{name}.SAFE'",'$top':4,'$select':'Name,ContentDate,GeoFootprint'})
    item,=json.loads(raw)['value']
    return {'covers_anchor_with_official_polygon':shape(item['GeoFootprint']).covers(SITE),
            'catalogue_acquisition_utc':item['ContentDate'],'catalogue_metadata_bytes':diag['bytes']}


def camera_date_coverage():
    filters=["Collection/Name eq 'SENTINEL-1'","contains(Name,'_IW_RAW')",
             'ContentDate/Start ge 2024-07-17T00:00:00Z','ContentDate/Start lt 2024-07-20T00:00:00Z',
             f"OData.CSC.Intersects(area=geography'SRID=4326;{SITE.wkt}')"]
    raw,diag=fetch(CDSE,24*1024,params={'$filter':' and '.join(filters),'$top':20,'$select':'Name,ContentDate,GeoFootprint',
                                      '$count':'true','$orderby':'ContentDate/Start asc'})
    doc=json.loads(raw)
    values=doc['value']
    if len(values)!=doc['@odata.count'] or '@odata.nextLink' in doc:
        raise ValueError('The full three-day catalogue preflight was not received')
    rows=[{'name':item['Name'],'acquisition_times':item['ContentDate'],
           'nominal_polygon_covers_anchor':shape(item['GeoFootprint']).covers(SITE)} for item in values]
    return diag|{'catalogue_mothers':rows,'mothers_on_camera_days':sum(item['ContentDate']['Start'][:10] in CAMPAIGN_DAYS for item in values)}


def main():
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures={key:pool.submit(fun) for key,fun in (('camera',camera_prefix),('known_raw',footprint_inventory),('regional_iw',camera_date_coverage))}
        receipt={key:f.result() for key,f in futures.items()}
    receipt.update({'admitted_native_rd_scene_count':0,'admitted_area_km2':0,'raw_echo_retrieved_in_this_probe':False})
    (HERE/'receipt.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
