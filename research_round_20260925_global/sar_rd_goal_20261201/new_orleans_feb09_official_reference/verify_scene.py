"""Reconstruct the public New Orleans aperture and independent bounded NOAA/reference coverage."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from gzip import GzipFile
from hashlib import sha256
from io import BytesIO
import json
from math import cos, radians
from pathlib import Path
import sys

import requests
from shapely import force_2d, make_valid
from shapely.geometry import box, shape
from shapely.ops import transform, unary_union

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0,str(PUBLIC/'boston_march15_official_reference'))
import read_boston as prefix_reader
from boston_pair import aggregate, radar_identity

CASE='2025-02-09-03-59-17_UMBRA-08'
BASE=('https://s3.us-west-2.amazonaws.com/umbra-open-data-catalog/sar-data/task-data/'
      f'7eed79b0-ce73-4044-8a57-c775567e4168/{CASE}/{CASE}')
WATER='https://gis.nola.gov/arcgis/rest/services/Basemaps/VectorSwitch/MapServer/6/query'
INITIAL_WATER='https://gis.nola.gov/arcgis/rest/services/Basemaps/Basemap/MapServer/50/query'
SOURCE='https://noaaocm.blob.core.windows.net/ais/csv2/csv2025/ais-2025-02-09.csv.zst'
prefix_reader.AIS=SOURCE
prefix_reader.ETAG='0x8DE89A8EF9B2805'
prefix_reader.EXPECTED_SIZE=203_508_681
prefix_reader.CAP=40*prefix_reader.SPAN


def municipal_water(common, endpoint=WATER):
    query=dict(f='geojson',where='FCode IN (46000,46006)',geometryType='esriGeometryEnvelope',
               geometry=','.join(f'{v:.9f}' for v in common.buffer(.002).bounds),inSR=4326,outSR=4326,
               spatialRel='esriSpatialRelIntersects',outFields='FCode',returnGeometry='true',
               geometryPrecision=6,maxAllowableOffset=.000018)
    with prefix_reader.session() as client:
        with client.get(endpoint,params=query,headers={'Accept-Encoding':'gzip'},stream=True,
                        timeout=(6,14),allow_redirects=False) as response:
            response.raise_for_status()
            content_encoding=response.headers.get('Content-Encoding','identity')
            packed=response.raw.read(650_001,decode_content=False)
    if len(packed)>650_000:
        raise ValueError('Compressed municipal geometry exceeds bounded response size')
    if content_encoding=='gzip':
        with GzipFile(fileobj=BytesIO(packed)) as decoder:
            raw=decoder.read(8_000_001)
        if len(raw)>8_000_000:
            raise ValueError('Expanded municipal response exceeds bounded decoder limit')
    elif content_encoding=='identity':
        raw=packed
    else:
        raise ValueError('Unsupported municipal body encoding')
    document=json.loads(raw)
    features=document.get('features',[])
    if (document.get('type')!='FeatureCollection' or not features or len(features)>=1000
            or document.get('exceededTransferLimit') or document.get('properties',{}).get('exceededTransferLimit')):
        raise ValueError('Municipal stream/river geometry is unavailable')
    if any({k.casefold():v for k,v in row['properties'].items()}['fcode'] not in (46000,46006) for row in features):
        raise ValueError('Unexpected municipal hydrographic class')
    clip=box(*common.buffer(.002).bounds)
    water=unary_union([make_valid(force_2d(shape(f['geometry']))).intersection(clip) for f in features])
    x,y=common.centroid.coords[0][:2]
    mx,my=111319.491*cos(radians(y)),111132.954
    to_m=lambda lon,lat:((lon-x)*mx,(lat-y)*my)
    to_geo=lambda a,b:(a/mx+x,b/my+y)
    projected=transform(to_m,water)
    inset=transform(to_geo,projected.buffer(-20)).intersection(common)
    if inset.is_empty:
        raise ValueError('Measured common product geometry does not intersect mapped inset river')
    return inset,dict(source=endpoint,feature_codes=[46000,46006],
                      actual_feature_codes=sorted({{k.casefold():v for k,v in f['properties'].items()}['fcode'] for f in features}),feature_count=len(features),decoded_bytes=len(raw),received_bytes=len(packed),
                      received_encoding=content_encoding,
                      sha256=sha256(raw).hexdigest(),border_inward_m=20,
                      mapped_river_in_aperture_nominal_km2=transform(to_m,water.intersection(common)).area/1e6,
                      mapped_river_in_aperture_inward20m_km2=transform(to_m,inset).area/1e6)


def run(first_map=False):
    aperture,obs,radar=radar_identity(BASE)
    print(f"Measured {radar['nonzero_finite_iq_samples']} complex samples. Actual transmit interval: "
          f"{obs[0].isoformat()}–{obs[1].isoformat()}",flush=True)
    with ThreadPoolExecutor(2) as pool:
        geometry_job=pool.submit(municipal_water,aperture,INITIAL_WATER if first_map else WATER)
        prefix_job=pool.submit(prefix_reader.finite_prefix,aperture,obs)
        try:
            mask,water=geometry_job.result()
            print(f"Municipal stream/river and nominal radar outline common area {water['mapped_river_in_aperture_inward20m_km2']:.5f} km²",flush=True)
        except (requests.RequestException,OSError,ValueError) as failure:
            mask,water=None,dict(failure_type=type(failure).__name__)
        tracks,input_receipt=prefix_job.result()
    report=dict(radar=radar,NOAA_day_prefix=input_receipt,municipal_water=water,
                aggregate_references=aggregate(tracks,aperture,mask,obs),
                original_ais_rows_written=0,original_signal_values_written=0,formal_scoring=False)
    (HERE/('result.json' if first_map else 'replayed_reference.json')).write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps(report['aggregate_references']),flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--first-map',action='store_true',help='Reproduce the original map-layer attempt')
    run(parser.parse_args().first_map)
