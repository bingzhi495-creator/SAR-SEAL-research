"""Check whether publicly reported RNLI rescue incidents bracket the D3C7 radar clock."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path

import requests
from shapely.geometry import Point, Polygon


CMR = 'https://cmr.earthdata.nasa.gov/search/granules.umm_json'
RNLI = 'https://services1.arcgis.com/evM5NkxAYjTi6XPw/arcgis/rest/services/RNLI_Return_of_Service/FeatureServer/0'


def fetch(url, params, cap=50000):
    with requests.get(url, params=params, auth=lambda req: req, stream=True, timeout=(7,12),
                      headers={'Accept-Encoding':'identity'}) as response:
        response.raise_for_status()
        body = response.raw.read(cap+1, decode_content=True)
        assert len(body) <= cap
        receipt = {'url': response.url, 'bytes':len(body), 'status': response.status_code,
                   'sha256': sha256(body).hexdigest()}
    value = json.loads(body)
    if 'error' in value:
        raise ValueError(value['error'])
    return value, receipt


def scene():
    value, proof = fetch(CMR, {'concept_id': 'G3157867652-ASF', 'page_size':1})
    raw, = value['items']
    product = raw['umm']
    assert 'D3C7' in product['GranuleUR']
    g = product['SpatialExtent']['HorizontalSpatialDomain']['Geometry']['GPolygons'][0]['Boundary']['Points']
    outline = Polygon([(p['Longitude'], p['Latitude']) for p in g])
    dates = product['TemporalExtent']['RangeDateTime']
    start, end = [datetime.fromisoformat(dates[k].replace('Z','+00:00')) for k in ('BeginningDateTime','EndingDateTime')]
    return outline, start, end, proof


def query(geom, begin, end, count=False):
    def literal(t):
        return t.strftime('%Y-%m-%d %H:%M:%S')
    parameters = {'f':'json',
                  'where':f"DateTimeOfLaunch >= TIMESTAMP '{literal(begin)}' AND DateTimeOfLaunch < TIMESTAMP '{literal(end)}'"}
    if geom is not None:
        parameters.update({'geometry':','.join(map(str,geom.bounds)), 'geometryType':'esriGeometryEnvelope', 'inSR':'4326'})
    if count:
        parameters['returnCountOnly']='true'
    else:
        parameters.update({'outSR':'4326', 'outFields':'DateTimeOfLaunch,DateOfLaunch,TimeOfLaunch,ArrivedOnScene,CasualtyCategory,VisibilityAtIncident',
                           'returnGeometry':'true', 'resultRecordCount':50})
    output, metadata = fetch(RNLI + '/query', parameters)
    assert not output.get('exceededTransferLimit')
    return output['count' if count else 'features'], metadata


def incident_rows(rows, site, before, after):
    values = []
    for event in rows:
        a = event['attributes']
        point = event['geometry']
        assert point is not None
        clock = datetime.fromtimestamp(a['DateTimeOfLaunch']/1000, tz=timezone.utc)
        if clock < before:
            distance_s = (before-clock).total_seconds()
        elif clock > after:
            distance_s = (clock-after).total_seconds()
        else:
            distance_s = 0
        values.append({'in_exact_raw_nominal_polygon':site.covers(Point(point['x'],point['y'])),
                       'launch_utc':clock.isoformat(), 'from_nearest_nominal_radar_endpoint_s':distance_s,
                       'incident_visibility':str(a['VisibilityAtIncident'] or '').strip() or None,
                       'incident_category':str(a['CasualtyCategory'] or '').strip() or None,
                       'arrived_on_scene':a['ArrivedOnScene']})
    return sorted(values,key=lambda x:x['launch_utc'])


def verify(result):
    assert result['goals']['full_water_independent_truth_km2'] == 0
    assert result['all_rnli_same_day_launches']['count'] == 36
    rows = result['mother_bbox_same_day_incidents']['rows']
    assert len(rows) == 3 and sum(r['in_exact_raw_nominal_polygon'] for r in rows) == 2
    assert min(x['from_nearest_nominal_radar_endpoint_s'] for x in rows if x['in_exact_raw_nominal_polygon']) == 25706.092
    assert all(r['from_nearest_nominal_radar_endpoint_s'] > 180 for r in rows)
    assert result['mother_bbox_search_margin_launches']['count'] == 0
    assert result['source']['date_reference']['timeZoneIANA'] == 'Etc/UTC'


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('receipt',type=Path)
    parser.add_argument('--verify',action='store_true')
    args = parser.parse_args()
    if args.verify:
        verify(json.loads(args.receipt.read_text(encoding='utf-8')))
        print('Verified UTC controls and exact scene-intersection counts')
        return
    outline,t0,t1,radar = scene()
    d0 = t0.replace(hour=0,minute=0,second=0,microsecond=0)
    d1 = d0+timedelta(days=1)
    # Outward rounding makes the query a conservative superset of ±180 seconds.
    w0 = t0.replace(microsecond=0)-timedelta(seconds=180)
    w1 = t1.replace(microsecond=0)+timedelta(seconds=181)
    with ThreadPoolExecutor(4) as ex:
        schema = ex.submit(fetch,RNLI,{'f':'json'})
        all_day = ex.submit(query,None,d0,d1,True)
        regional = ex.submit(query,outline,d0,d1)
        near = ex.submit(query,outline,w0,w1,True)
    meta, source = schema.result()
    date = meta['dateFieldsTimeReference']
    fields = {f['name']:f['alias'] for f in meta['fields'] if
              f['name'] in ('DateTimeOfLaunch','ArrivedOnScene','VisibilityAtIncident')}
    nation, nproof = all_day.result()
    loc, lproof = regional.result()
    nq, qproof = near.result()
    result = {
        'scene_read':radar, 'nominal_bounds_wsen':outline.bounds,
        'nominal_radar_utc':[t0.isoformat(), t1.isoformat()],
        'source':{'name':meta['name'], 'date_reference':date,'fields':fields,'read':source},
        'all_rnli_same_day_launches':{'count':nation,'source':nproof},
        'mother_bbox_same_day_incidents':{'rows':incident_rows(loc,outline,t0,t1),'source':lproof},
        'mother_bbox_search_margin_launches':{'count':nq,'source':qproof},
        'goals':{'same_pass_verified_vessels':0,'full_water_independent_truth_km2':0},
    }
    verify(result)
    args.receipt.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()
