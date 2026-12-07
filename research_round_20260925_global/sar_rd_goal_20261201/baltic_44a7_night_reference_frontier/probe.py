"""Check independent radar catalogues and derive exact conditional certification bounds for 44A7."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
from xml.etree import ElementTree as ET

from scipy.stats import chi2
import requests
from shapely.geometry import Polygon,shape

HERE=Path(__file__).resolve().parent
PUBLIC=HERE.parent
CMR='https://cmr.earthdata.nasa.gov/search/granules.umm_json'
CAPELLA='https://capella-open-data.s3.us-west-2.amazonaws.com/'
ICEYE='https://iceye-open-data-catalog.s3.us-west-2.amazonaws.com/'
UMBRA='https://api.umbra-py.space/search'
UMBRA_VENDOR='https://api.canopy.umbra.space/v2/stac/search'
UMBRA_CONTROL=('https://s3.us-west-2.amazonaws.com/umbra-open-data-catalog/sar-data/task-data/'
               '075adbf5-b3e7-47fc-98c5-105efb70a7ab/2024-10-26-05-05-41_UMBRA-06/'
               '2024-10-26-05-05-41_UMBRA-06.stac.v2.json')
DAY='2024-10-26T00:00:00Z,2024-10-26T23:59:59Z'


def get(url,params=None,cap=100_000,expected=(200,)):
    with requests.get(url,params=params,stream=True,auth=lambda r:r,timeout=(8,15),
                      headers={'Accept-Encoding':'identity'}) as response:
        raw=response.raw.read(cap+1,decode_content=True)
        if len(raw)>cap or response.status_code not in expected:
            raise ValueError(f'Scoping request returned {response.status_code}, {len(raw)} bytes at {url}')
        return raw,dict(url=response.url,status=response.status_code,bytes=len(raw),
                        sha256=sha256(raw).hexdigest(),cmr_hits=response.headers.get('CMR-Hits'))


def utc(value):
    return datetime.fromisoformat(value.replace('Z','+00:00')).timestamp()


def cmr_geom(item):
    points=item['umm']['SpatialExtent']['HorizontalSpatialDomain']['Geometry']['GPolygons'][0]['Boundary']['Points']
    return Polygon([(p['Longitude'],p['Latitude']) for p in points])


def bucket(url,prefix,wanted):
    data,proof=get(url,{'list-type':2,'prefix':prefix,'max-keys':200})
    root=ET.fromstring(data)
    if root.findtext('{*}IsTruncated')!='false':
        raise ValueError('The scoped S3 prefix is not fully inspected')
    keys=[e.text for e in root.findall('.//{*}Contents/{*}Key')]
    return dict(listed_objects=len(keys), matching_target_day=sum(wanted(item) for item in keys),
                distinct_dates_in_names=sorted(set(re.findall(r'202410\d{2}T',' '.join(keys)))),
                source=proof)


def catalogue():
    data, mother_receipt=get(CMR,{'concept_id':'G3275891210-ASF','page_size':1},20_000)
    parent,=json.loads(data)['items']
    footprint=cmr_geom(parent)
    clock=parent['umm']['TemporalExtent']['RangeDateTime']
    t0,t1=[utc(clock[key]) for key in ('BeginningDateTime','EndingDateTime')]
    bbox=','.join(map(str,footprint.bounds))
    cap_prefix='stac/capella-open-data-by-datetime/capella-open-data-2024/capella-open-data-2024-10/capella-open-data-2024-10-26/'
    query={'datetime':DAY.replace(',','/'),'limit':100}
    c={'temporal':DAY,'page_size':9,'collection_concept_id':'C3315903479-ASF'}
    with ThreadPoolExecutor(9) as ex:
        asf=ex.submit(get,CMR,c|{'bounding_box':bbox})
        world=ex.submit(get,CMR,c|{'page_size':2})
        cap=ex.submit(bucket,CAPELLA,cap_prefix,lambda _:True)
        ice=ex.submit(bucket,ICEYE,'stac-items/2024/10/',lambda k:'20241026T' in k)
        umb=ex.submit(get,UMBRA,query,180_000)
        area=ex.submit(get,UMBRA,query|{'bbox':bbox})
        co=ex.submit(get,UMBRA_CONTROL)
        va=ex.submit(get,UMBRA_VENDOR,query|{'bbox':bbox},12_000,(200,401,403))
        rcm=ex.submit(get,CMR,dict(c,collection_concept_id='C2204659595-CCMEO'))
        alos,alos_proof=asf.result()
        controls,alos_control=world.result()
        glob,umb_ra=umb.result()
        local,umb_local=area.result()
        approved,umb_control=co.result()
        ignored,vendor=va.result()
        rs,rcm_proof=rcm.result()
        cap_res=cap.result()
        ice_res=ice.result()
    world_index=json.loads(glob)
    local_index=json.loads(local)
    if any(i['rel']=='next' for i in world_index['links']+local_index['links']):
        raise ValueError('Public Umbra daily index was paginated')
    entries=world_index['features']
    if not entries or int(alos_control['cmr_hits'])==0:
        raise ValueError('Named-day positive controls returned no rows')
    exact=[]
    within=[]
    utc_nearest=float('inf')
    for row in entries:
        p=row['properties']
        ts=utc(p.get('start_datetime') or p['datetime'])
        te=utc(p.get('end_datetime') or p['datetime'])
        gap=max(0,t0-te,ts-t1)
        utc_nearest=min(utc_nearest,gap)
        if gap<=180:
            within.append(row)
        if shape(row['geometry']).intersection(footprint).area>0:
            exact.append(row)
    official=json.loads(approved)
    if not any(q['properties']['datetime']==official['properties']['datetime'] and
               shape(q['geometry']).equals(shape(official['geometry'])) for q in entries):
        raise ValueError('The direct provider control did not verify a discovery item')
    return dict(mother=mother_receipt,mother_utc=clock,
                alos2=dict(area_catalogue_returned=len(json.loads(alos)['items']),
                           global_same_day_total=int(alos_control['cmr_hits']),
                           global_control_sample_read=len(json.loads(controls)['items']),
                           area_footprints=[cmr_geom(x).intersection(footprint).area>0
                                            for x in json.loads(alos)['items']],source=[alos_proof,alos_control]),
                capella=cap_res,iceye=ice_res,
                umbra=dict(global_daily_discovery_rows=len(entries),global_discovery_rows_within_180_s=len(within),
                           smallest_global_time_gap_seconds=round(utc_nearest,3),
                           regional_server_query_returns=len(local_index['features']),
                           geographic_intersections_with_full_mother=len(exact),
                           verified_provider_control_footprint_intersects_mother=shape(official['geometry']).intersects(footprint),
                           receipts=[umb_ra,umb_local,umb_control,vendor]),
                rcm=dict(global_same_day_rows=len(json.loads(rs)['items']),source=rcm_proof),
                new_scientific_image_bytes=0)


def accounting():
    names={'review':'baltic_44a7_professional_adjudication_dry_run/aggregate.json',
           'area':'baltic_engineering_exposure_update/exact_danish_union.json',
           'lineage':'baltic_44a7_measured_focused_lineage/geometry_intersection.json',
           'location':'baltic_44a7_two_group_native_location/results.json'}
    bodies={key:(PUBLIC/name).read_bytes() for key,name in names.items()}
    data={key:json.loads(buf) for key,buf in bodies.items()}
    blind=data['review']['actual_review_status']
    measured=data['area']['surveyed_union_km2']
    s=data['lineage']['sources']
    c=lambda code,g,field:s[code]['intersection_by_44a7_measured_group'][g][field]['km2']
    field='same_window_receipt_vv_vh_zero_doppler_and_both_iw3'
    same=c('103D','1',field)+c('103D','4',field)
    if same!=0:
        raise ValueError('Same-mother literal time support changed')
    neighbor=[c('E717',g,field) for g in ('1','4')]
    separate=c('E717','1','measured_spatial_and_image_both_iw3')+c('E717','4','measured_spatial_and_image_both_iw3')
    overlap=separate-blind['reviewable_by_source']['E717']['area_km2']
    loc=data['location']['joint']['all_arms']['matched_gate']['all']
    arm=loc['radii']['200']['native_rectangle_midpoint']
    known=arm['matched']
    alarms=known+arm['unresolved_alarms']
    if known!=loc['qualified_unique']:
        raise ValueError('Retained matched AIS cohort no longer equals the published known count')
    return dict(source_sha256={names[k]:sha256(p).hexdigest() for k,p in bodies.items()},
                instrument_measured_water_km2=measured,artifacts_reviewable_km2=blind['reviewable_total_km2'],
                same_raw_mother_reviewable_km2=blind['reviewable_by_source']['103D']['area_km2'],
                adjacent_raw_same_datatake_reviewable_km2=blind['reviewable_by_source']['E717']['area_km2'],
                unrepresented_search_km2=round(measured-blind['reviewable_total_km2'],8),
                adjacent_dual_group_spatial_overlap_km2=round(overlap,8),
                exact_same_raw_literal_selected_64_zero_doppler_km2=same,
                adjacent_literal_selected_64_zero_doppler_union_km2_bounds=[max(neighbor),sum(neighbor)],
                professional_reader_complete_records=blind['verified_professional_completed_exports'],
                fixed_normalized_frequency_range_alarm_count=alarms,
                fixed_known_AIS_matches_at_200_m=known,
                maximum_new_unknown_alarms_to_keep_if_only_six_true_and_fp_budget_zero=0,
                remaining_unresolved_on_historical_fixed_arm=alarms-known,
                area_false_alarm_integer_budget_if_fully_adjudicated_at_1_per_1000=int(measured/1000),
                zero_observed_poisson_upper95_per_1000_km2_if_fully_adjudicated=1000*chi2.ppf(.95,2)/(2*measured),
                zero_observed_poisson_area_km2_for_upper95_rate_at_most_1_per_1000=1000*chi2.ppf(.95,2)/2,
                necessary_recall_percent_if_six_true_positives_and_seven_true_ships=100*known/7,
                maximum_true_ship_denominator_if_6_true_positives_and_recall_0_8=known*5//4,
                recognized_formal_area_km2=0)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('receipt',type=Path)
    a=p.parse_args()
    a.receipt.write_text(json.dumps(dict(catalogues=catalogue(),arithmetic=accounting()),
                                    indent=2,allow_nan=False)+'\n',encoding='utf-8')
