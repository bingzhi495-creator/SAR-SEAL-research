"""Bounded public optical-camera metadata and exact RAW footprint overlap at Harmaja."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import runpy
from urllib.parse import urlsplit

from pyproj import Geod
import requests
from shapely import from_wkt
from shapely.geometry import Polygon, shape
from shapely.geometry.polygon import orient

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
meta=runpy.run_path(str(ROOT/'deepowt_native_iw_admission'/'probe.py'))
cmr=runpy.run_path(str(ROOT/'non_sar_catalogue_coastal_screen'/'screen.py'))
META='https://metax.fairdata.fi/rest/v2/datasets/71932a21-a194-4b47-8521-ddfca93c3f1b'
CMR='https://cmr.earthdata.nasa.gov/search/granules.json'
CDSE='https://catalogue.dataspace.copernicus.eu/odata/v1/Products'
HF='https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/'
OFFICIAL_DOWNLOAD='https://download.dataspace.copernicus.eu/odata/v1/Products'
GEOD=Geod(ellps='WGS84')


def iso(t):
    return t.isoformat().replace('+00:00','Z')


def instant(v):
    return datetime.fromisoformat(v.replace('Z','+00:00'))


def source():
    response,proof=meta['public'](META,43_000)
    obj=json.loads(response)['research_dataset']
    t,=obj['temporal']; s,=obj['spatial']
    start,end=instant(t['start_date']),instant(t['end_date'])
    point,coverage=s['as_wkt']
    ring=[tuple(map(float,line.strip().split())) for line in re.search(r'\(\((.*)\)\)',coverage)[1].split(',')]
    repaired=ring[0]!=ring[-1]
    pol=Polygon(ring)
    assert pol.is_valid and not pol.is_empty
    policy=obj['access_rights']
    result=dict(metadata_receipt=proof,publication_rights=policy,
                viewing_source_nominal_wkt_closed=repaired,nominal_camera_outline_sha256=sha256(pol.wkb).hexdigest(),
                first_utc=iso(start),reported_last_utc=iso(end),last_day_inclusive_search_limit=iso(end+timedelta(days=1)),
                direct_file_indices_in_response=any(k in obj for k in ('files','directories','remote_resources')),
                published_file_total_bytes=obj['total_files_byte_size'])
    return result,from_wkt(point),pol,start,end


def mapped_area(p):
    if p.is_empty:
        return 0.
    if p.geom_type=='Polygon':
        return abs(GEOD.geometry_area_perimeter(orient(p,sign=1))[0])/1e6
    if hasattr(p,'geoms'):
        return sum(mapped_area(s) for s in p.geoms)
    return 0.


def solar_degrees(at,lon,lat):
    dc=math.tau/365*(at.timetuple().tm_yday-1+(at.hour-12)/24.)
    day_eq=229.18*(.000075+.001868*math.cos(dc)-.032077*math.sin(dc)
                    -.014615*math.cos(2*dc)-.040849*math.sin(2*dc))
    dec=.006918-.399912*math.cos(dc)+.070257*math.sin(dc)-.006758*math.cos(2*dc)+.000907*math.sin(2*dc)-.002697*math.cos(3*dc)+.00148*math.sin(3*dc)
    minute=at.hour*60+at.minute+at.second/60.+at.microsecond/6e7
    hour=math.radians(((minute+day_eq+4*lon)%1440)/4-180)
    la=math.radians(lat)
    elevation=math.sin(la)*math.sin(dec)+math.cos(la)*math.cos(dec)*math.cos(hour)
    return math.degrees(math.asin(max(-1.,min(1.,elevation))))


def harmaja_rows(coverage,lo,hi,endpoint):
    query=coverage.envelope.buffer(.02).envelope
    if endpoint=='cdse':
        f=(f"Collection/Name eq 'SENTINEL-1' and ContentDate/Start ge {iso(lo)} "
           f"and ContentDate/Start lt {iso(hi)} and startswith(Name,'S1A_IW_RAW') "
           f"and OData.CSC.Intersects(area=geography'SRID=4326;{query.wkt}')")
        args={'$filter':f,'$select':'Name,ContentDate,GeoFootprint','$top':100,'$count':'true'}
        raw,receipt=meta['public'](CDSE,230_000,params=args)
        data=json.loads(raw)
        rows=data['value']
        assert data['@odata.count']==len(rows) and not data.get('@odata.nextLink')
        parsed=[(r['Name'].removesuffix('.SAFE'),shape(r['GeoFootprint']),instant(r['ContentDate']['Start']),
                 instant(r['ContentDate']['End'])) for r in rows]
    else:
        args=dict(collection_concept_id='C1214470561-ASF',bounding_box=','.join(map(str,query.bounds)),
                  temporal=iso(lo)+','+iso(hi),page_size=100)
        raw,receipt=meta['public'](CMR,470_000,params=args)
        rows=json.loads(raw)['feed']['entry']
        assert len(rows)<100
        parsed=[(r['title'].removesuffix('-RAW'),cmr['cmr_polygons'](r),instant(r['time_start']),instant(r['time_end']))
                for r in rows if '_IW_RAW_' in r['title']]
    return parsed,dict(receipt,query=args,returned_rows=len(rows))


def check_row(name, footprint, t0,t1, camera, lens, span, strict_end):
    joined=lens.intersection(footprint)
    common=mapped_area(joined)
    if common <= 0:
        return None
    sun=[solar_degrees(time,p[0],p[1]) for time in (t0,t1) for p in lens.exterior.coords]
    return dict(name=name,start_utc=iso(t0),end_utc=iso(t1),camera_point_in_parent=footprint.covers(camera),
                planned_camera_area_overlap_km2=round(common,3),solar_deg=[round(min(sun),3),round(max(sun),3)],
                strictly_within_provider_metadata_interval=span[0]<=t0 and t1<=strict_end,
                day_extended_temporal_opportunity=(span[0]<=t0 and t1<=span[1]))


def bucket_probe(name,pol):
    (satellite,orbit,datatake), first,last=meta['parse'](name)
    prefix=f'{satellite.lower()}-iw-raw-s-{pol}-{first.lower()}-{last.lower()}-{orbit}-{datatake.lower()}.zarr'
    url=HF+prefix+'/zarr.json'
    for attempt in range(3):
        try:
            with requests.get(url,auth=lambda r:r,timeout=(8,15),stream=True,allow_redirects=True,
                              headers={'Accept-Encoding':'identity','Range':'bytes=0-4095'}) as r:
                b=r.raw.read(4096,decode_content=True)
                status,host,interval=r.status_code,urlsplit(r.url).netloc,r.headers.get('Content-Range')
            break
        except requests.RequestException as error:
            if attempt==2:
                return dict(pol=pol,source=url,status=None,network_failure=type(error).__name__,verified_zarr_prefix=False)
    # An HTML error document is not accepted as public Zarr metadata.
    zarr=status in (200,206) and b.lstrip().startswith(b'{') and b.find(b'"attributes"')>=0
    return dict(pol=pol,status=status,body_prefix_bytes=len(b),body_prefix_sha256=sha256(b).hexdigest(),
                source=url,host=host,verified_zarr_prefix=zarr,content_range=interval)


def official_access(record, candidate_region, native_parent):
    name=record['name']
    (satellite,orbit,datatake),_,_=meta['parse'](name)
    first,last=(instant(record[k]) for k in ('start_utc','end_utc'))
    cp={'$filter':f"Name eq '{name}.SAFE'",'$top':1,'$select':'Id,Name,Online,ContentLength'}
    body,metadata=meta['public'](CDSE,10_000,params=cp)
    item,=json.loads(body)['value']
    endpoint=f"{OFFICIAL_DOWNLOAD}({item['Id']})/$value"
    access=None
    for _ in range(2):
        try:
            with requests.get(endpoint,auth=lambda r:r,timeout=(8,14),allow_redirects=False,stream=True,
                              headers={'Range':'bytes=0-0','Accept-Encoding':'identity'}) as response:
                access=dict(status=response.status_code,content_range=response.headers.get('Content-Range'),
                            content_type=response.headers.get('Content-Type'))
            break
        except requests.RequestException as err:
            access=dict(network_failure=type(err).__name__)
    bounds=candidate_region.envelope.buffer(.02).envelope.bounds
    p=dict(collection_concept_id='C2709161906-ASF',bounding_box=','.join(map(str,bounds)),
           temporal=iso(first-timedelta(seconds=8))+','+iso(last+timedelta(seconds=8)),page_size=160)
    b,burst_meta=meta['public'](CMR,550_000,params=p)
    rows=json.loads(b)['feed']['entry']
    assert len(rows)<160
    bursts={}
    for r in rows:
        title=r['title'].split('_')
        if len(title)!=6 or title[4]!='VH' or not any(
                satellite+'_IW_SLC__1SDV_' in x['href'] and f'_{orbit}_{datatake}_' in x['href'] for x in r['links']):
            continue
        t0,t1=(instant(r[k]) for k in ('time_start','time_end'))
        if max(first,t0)>=min(last,t1):
            continue
        camera_burst=candidate_region.intersection(cmr['cmr_polygons'](r))
        if mapped_area(camera_burst)>0:
            bursts[r['id']]=dict(swath=title[2],first_utc=iso(t0),end_utc=iso(t1),
                                 coverage_km2=round(mapped_area(camera_burst),3),
                                 native_parent_common_km2=round(mapped_area(camera_burst.intersection(native_parent)),3))
    return dict(official_portal_metadata=metadata,available_by_catalogue=item['Online'],product_bytes=item['ContentLength'],
                official_download_url=endpoint,official_range_admission=access,body_bytes_read=0,
                public_slc_burst_metadata=burst_meta,public_slc_bursts_covering_camera_outline=bursts)


def run(cache):
    camera_receipt,station,cam_area,start,stop=source()
    past=stop+timedelta(days=1)
    span=(start,past)
    names=meta['registry'](cache)
    eb0c,=[(name,g) for name,g in names.items() if name.endswith('_EB0C')]
    def parse_cached(entry):
        n,p=entry
        _,a,b=meta['parse'](n)
        return n,p,datetime.strptime(a,'%Y%m%dT%H%M%S').replace(tzinfo=timezone.utc),datetime.strptime(b,'%Y%m%dT%H%M%S').replace(tzinfo=timezone.utc)
    with ThreadPoolExecutor(8) as pool:
        cs=pool.submit(harmaja_rows,cam_area,start,past,'cdse')
        aa=pool.submit(harmaja_rows,cam_area,start,past,'asf')
        history=[v for row in names.items() if (v:=check_row(*parse_cached(row),station,cam_area,span,stop)) is not None]
        historical_eb0c=check_row(*parse_cached(eb0c),station,cam_area,span,stop)
        official_cdse,cp=cs.result()
        official_asf,ap=aa.result()
        cdse_overlap={v['name']:v for row in official_cdse if (v:=check_row(*row,station,cam_area,span,stop)) is not None}
        asf_overlap={v['name']:v for row in official_asf if (v:=check_row(*row,station,cam_area,span,stop)) is not None}
        plans={(n,p):pool.submit(bucket_probe,n,p) for n in cdse_overlap for p in ('vv','vh')}
        native_parents={name:footprint for name,footprint,_,_ in official_cdse}
        official={n:pool.submit(official_access,row,cam_area,native_parents[n])
                  for n,row in cdse_overlap.items() if row['solar_deg'][0]>=0}
        # A control is a known anonymous RFInject raw file, not a camera-coincident observation.
        positive=pool.submit(bucket_probe,eb0c[0],'vv').result()
        assert positive['verified_zarr_prefix']
        result={n:{} for n in cdse_overlap}
        for (n,p),ans in plans.items():
            result[n][p]=ans.result()
        exact_daylight={n:ans.result() for n,ans in official.items()}
    common=cdse_overlap.keys()&asf_overlap.keys()
    return dict(camera=camera_receipt,planned_camera_outline_area_km2=round(mapped_area(cam_area),3),
                CDSE=dict(top=cp,exact_polygon_join=cdse_overlap,daylight_common=sum(x['solar_deg'][0]>=0 for x in cdse_overlap.values()),
                          civil_twilight_common=sum(x['solar_deg'][1]>=-6 for x in cdse_overlap.values())),
                ASF=dict(top=ap,exact_polygon_join=asf_overlap),both_exact_mother_products=len(common),
                common_distinct_acquisitions=len({meta['parse'](name)[0] for name in common}),
                total_ordinary_native_scene_inventory=len(names),EB0C_nominal_camera_polygon=historical_eb0c,
                ordinary_public_native_spatial_intersections=history,
                temporal_geographic_intersections_ordinary_native=sum(r['day_extended_temporal_opportunity'] for r in history),
                exact_candidate_anonymous_raw_directory_probes=result,ordinary_anonymous_positive_control=positive,
                daylight_official_download_and_burst_probes=exact_daylight,
                anonymous_exact_camera_time_and_object_labels_available=False,
                actual_camera_file_body_bytes=0,actual_radar_waveform_bytes=0,formal_scored=False,
                fixed_protocol_sha256=sha256((HERE/'PROTOCOL_ZH.md').read_bytes()).hexdigest())


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('ordinary_catalogue_cache',type=Path)
    args=p.parse_args()
    r=run(args.ordinary_catalogue_cache)
    (HERE/'receipt.json').write_text(json.dumps(r,sort_keys=True,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print({k:r[k] for k in ('both_exact_mother_products','common_distinct_acquisitions','temporal_geographic_intersections_ordinary_native')},flush=True)
