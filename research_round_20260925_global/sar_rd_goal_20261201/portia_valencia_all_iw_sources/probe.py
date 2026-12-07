"""Audit exact raw, focused burst and alternate public sources for PORTIA's seven overlaps."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from urllib.parse import urlsplit

import requests
from shapely.geometry import Point, shape


HERE = Path(__file__).resolve().parent
spec = spec_from_file_location('portia_public_manifest', HERE.parent/'portia_valencia_public_raw_admission'/'probe.py')
portia = module_from_spec(spec)
spec.loader.exec_module(portia)


CMR_COLLECTIONS = {'S1A':'C1214470561-ASF','S1C':'C3486496642-ASF'}
EOPF = 'https://stac.core.eopf.eodc.eu/search'
EOPF_COLLECTIONS = 'sentinel-1-l1-slc,sentinel-1-l1-slc-zarr3'
MIRROR = 'https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/'
BURST_ASF = 'C2709161906-ASF'
CDSE_BURSTS = portia.CDSE.removesuffix('Products')+'Bursts'
GRD_STAC = 'https://earth-search.aws.element84.com/v1/search'


def as_json(url, limit, **kwargs):
    body = portia.fetch(url,limit,**kwargs)
    return json.loads(body),len(body)


def anonymous_range(url, bytes_requested, redirects=False, optional_proxy=False):
    with requests.Session() as session:
        session.trust_env = optional_proxy
        if optional_proxy:
            session.auth = lambda request: request
        with session.get(url, headers={'Range':f'bytes=0-{bytes_requested-1}','Accept-Encoding':'identity'},
                         timeout=19,stream=True,allow_redirects=redirects) as response:
            payload = response.raw.read(bytes_requested)
            location = response.headers.get('Location','')
            receipt = {'http':response.status_code,'bytes_inspected':len(payload),
                       'partial_content_header':response.headers.get('Content-Range'),
                       'redirect_host':urlsplit(location).hostname}
            return receipt,payload,location


def raw_port(scene):
    name=scene['name'].removesuffix('.SAFE')
    cdse=f"https://download.dataspace.copernicus.eu/odata/v1/Products({scene['id']})/$value"
    response,_,_=anonymous_range(cdse,32)
    rows,size=as_json(portia.CMR,48*1024,params={'collection_concept_id':CMR_COLLECTIONS[name[:3]],
                       'producer_granule_id':name,'page_size':5})
    entries=rows['feed']['entry']
    public_urls=(l['href'] for row in entries for l in row.get('links',[]))
    asf=next((href for href in public_urls if urlsplit(href).hostname=='datapool.asf.alaska.edu'
              and urlsplit(href).path.endswith('/'+name+'.zip') and not urlsplit(href).query),None)
    chain=[]
    raw_payload=0
    for host in ('datapool.asf.alaska.edu','sentinel1.asf.alaska.edu'):
        parsed=urlsplit(asf or '')
        if parsed.scheme!='https' or parsed.hostname!=host or parsed.query:
            break
        tested, data, asf=anonymous_range(asf,32)
        chain.append({'host':host,'status':tested['http'],'redirect_host':tested['redirect_host']})
        raw_payload+=len(data) if tested['http']==206 else 0
    return {'cdse':response,'asf_collection':CMR_COLLECTIONS[name[:3]],'asf_granules':len(entries),'asf_catalogue_bytes':size,
            'asf_chain':chain,'raw_range_science_bytes':raw_payload+(response['bytes_inspected'] if response['http']==206 else 0)}


def bucket_test(name, polar):
    p=name.lower().split('_')
    prefix='-'.join((p[0],'iw','raw','s',polar,*p[5:9]))+'.zarr'
    r,body,_=anonymous_range(MIRROR+prefix+'/burst_0/echo/zarr.json',4096,redirects=True,optional_proxy=True)
    if r['http'] in (200,206):
        r['contains_echo_array_metadata']=json.loads(body).get('node_type')=='array'
    else:
        r['contains_echo_array_metadata']=False
    return r


def ordinary_labels(parent):
    data,_=as_json(portia.ZENODO,64*1024)
    specs={x['key']:x for x in data['files'] if x['key'] in portia.FILES}
    if len(specs)!=4 or sum(x['size'] for x in specs.values())>portia.MAX_ANNOTATION_BYTES:
        raise ValueError('Public annotation read failed its fixed budget')
    with ThreadPoolExecutor(max_workers=4) as pool:
        archives=list(pool.map(portia.label_file,specs.values()))
    labels={}
    for window,_,_ in archives:
        for ident,value in window.items():
            previous=labels.get(ident)
            if previous is None:
                labels[ident]=value
                continue
            if previous[0]!=value[0]:
                raise ValueError('Window clock disagreement')
            labels[ident]=(value[0],max(previous[1],value[1]),previous[2] or value[2])
    if len(labels)!=parent['unique_window_ids']:
        raise ValueError('Changed benchmark membership')
    return tuple(labels.values()), sum(archive[1]['network_bytes'] for archive in archives)


def burst_clocks(scene, point, labels):
    first,last=[portia.utc(scene['scene_catalogue_time'][k]) for k in ('Start','End')]
    pos=scene['name'].split('_')
    filters=[f'DatatakeID eq {int(pos[-2],16)}',f"PlatformSerialIdentifier eq '{pos[0][-1]}'","PolarisationChannels eq 'VH'",
             f"ContentDate/Start ge {(first-timedelta(seconds=8)).isoformat()}",
             f"ContentDate/Start le {(last+timedelta(seconds=8)).isoformat()}",
             f"OData.CSC.Intersects(area=geography'SRID=4326;{point.wkt}')"]
    result,size=as_json(CDSE_BURSTS,48*1024,params={'$filter':' and '.join(filters),'$top':15,'$orderby':'ContentDate/Start asc'})
    if any(key.lower().endswith('nextlink') for key in result):
        raise ValueError('Burst query response requires pagination')
    relevant=[row for row in labels if row[0]<last and row[0]+portia.WINDOW>first]
    output=[]
    content_window_indices=set()
    azimuth_window_indices=set()
    for item in result['value']:
        if not shape(item['GeoFootprint']).covers(point):
            continue
        start,stop=[portia.utc(item['ContentDate'][k]) for k in ('Start','End')]
        azi=portia.utc(item['AzimuthTime'])
        direct=[(clock,ais,civil) for clock,ais,civil in relevant if clock<stop and clock+portia.WINDOW>start]
        point_times=[(clock,ais,civil) for clock,ais,civil in relevant if clock<=azi<clock+portia.WINDOW]
        content_window_indices.update(i for i,(clock,_,civil) in enumerate(relevant) if civil and clock<stop and clock+portia.WINDOW>start)
        azimuth_window_indices.update(i for i,(clock,_,civil) in enumerate(relevant) if civil and clock<=azi<clock+portia.WINDOW)
        output.append({'id':item['Id'],'burst_name':item['Name'],'parent_slc':item['ParentProductName'],
                       'swath':item['SwathIdentifier'],'catalogue_interval_utc':item['ContentDate'],'catalogue_azimuth_time':item['AzimuthTime'],
                       'burst_content_interval_all_windows':len(direct),'burst_content_interval_civil_windows':sum(row[2] for row in direct),
                       'azimuth_time_all_windows':len(point_times),'azimuth_time_civil_windows':sum(row[2] for row in point_times)})
    return {'evidence':output,'catalogue_bytes':size,
            'civil_windows_distinct_with_any_local_content_interval':len(content_window_indices),
            'civil_windows_distinct_with_any_local_azimuth_time':len(azimuth_window_indices),
            'scope':'Point at static hydrophone only; vessel direction and position not available'}


def match_eopf(point):
    location=point.buffer(.02).envelope.bounds
    seen={}
    for label,when,region in (('campaign_hydrophone','2025-05-16T00:00:00Z/2025-06-13T00:00:00Z',location),
                              ('campaign_global_control','2025-05-16T00:00:00Z/2025-06-13T00:00:00Z',None),
                              ('positive_public_slc_control','2026-05-01T00:00:00Z/2026-05-31T23:00:00Z',None)):
        params={'collections':EOPF_COLLECTIONS,'datetime':when,'limit':1}
        if region is not None:
            params['bbox']=','.join(map(str,region))
        result,size=as_json(EOPF,32*1024,params=params)
        seen[label]={'metadata_bytes':size,'first_item_ids':[row['id'] for row in result.get('features',[])],
                     'has_next_link':any(link.get('rel')=='next' for link in result.get('links',[]))}
    return seen


def smallest_scene_summary(scene,point):
    first,last=[portia.utc(scene['scene_catalogue_time'][k]) for k in ('Start','End')]
    start=(first-timedelta(seconds=2)).isoformat()
    end=(last+timedelta(seconds=2)).isoformat()
    j,size=as_json(portia.CMR,48*1024,params={'collection_concept_id':BURST_ASF,'temporal':f'{start},{end}',
                        'point':f'{point.x},{point.y}','page_size':16})
    take=scene['name'].split('_')[-2]
    chains={}
    for row in j['feed']['entry']:
        for resource in row.get('links',[]):
            href=resource['href']
            parts=urlsplit(href)
            if parts.scheme!='https' or parts.hostname!='sentinel1-burst.asf.alaska.edu' or parts.query:
                continue
            if take not in parts.path or '/VH/' not in parts.path or not parts.path.endswith(('.tiff','.xml')):
                continue
            suffix=parts.path.split('.')[-1]
            if suffix in chains:
                continue
            summary,_,_=anonymous_range(href,32)
            chains[suffix]=summary
    return {'cmr_bursts':len(j['feed']['entry']),'catalogue_bytes':size,'science_and_meta_range':chains}


def public_grd_subset(scene, burst, point):
    first,last=[portia.utc(burst['catalogue_interval_utc'][k]) for k in ('Start','End')]
    query={'collections':'sentinel-1-grd','limit':12,
           'datetime':f'{(first-timedelta(minutes=2)).isoformat()}/{(last+timedelta(minutes=2)).isoformat()}',
           'bbox':','.join(map(str,point.buffer(.007).envelope.bounds))}
    data,size=as_json(GRD_STAC,48*1024,params=query)
    orbit,take=scene['name'].split('_')[-3:-1]
    for record in data.get('features',[]):
        if not record['id'].endswith(f'_{orbit}_{take}') or not shape(record['geometry']).covers(point):
            continue
        asset=urlsplit(record['assets']['vh']['href'])
        if asset.scheme!='s3' or asset.hostname!='sentinel-s1-l1c' or asset.query:
            continue
        name=record['id'].split('_')
        start,end=[datetime.strptime(t,'%Y%m%dT%H%M%S').replace(tzinfo=timezone.utc) for t in name[-4:-2]]
        if not start<=first<last<=end:
            continue
        target=f'https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com{asset.path}'
        header,payload,_=anonymous_range(target,4096)
        return {'stac_bytes':size,'parent_grd':record['id'],'focused_vh_range':header,
                'tiff_header_valid':payload[:4] in (b'II*\x00',b'MM\x00*'),'actual_raster_pixels_read':0,'native_raw_bytes':0}
    return {'stac_bytes':size,'parent_grd':None,'actual_raster_pixels_read':0,'native_raw_bytes':0}


def prioritized_additions(rows,point):
    additions={}
    for row in rows:
        scene=row['scene']
        if scene['name'].endswith('_6320.SAFE'):
            continue
        confirmed=[b for b in row['official_local_burst']['evidence'] if b['burst_content_interval_civil_windows']]
        if confirmed:
            focused=max(confirmed,key=lambda b:b['burst_content_interval_civil_windows'])
            additions[scene['name']]={'asf_slc':smallest_scene_summary(scene,point),'public_grd':public_grd_subset(scene,focused,point)}
    return additions


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=HERE/'receipt.json')
    parser.add_argument('--parent',type=Path,default=HERE.parent/'portia_valencia_public_raw_admission'/'receipt.json')
    args=parser.parse_args()
    previous=json.loads(args.parent.read_text())
    point=Point(*previous['static_hydrophone_public_point_from_code'])
    scenes=[x for x in previous['all_scene_matches'] if x['strict_explicit_civil_class_windows']>0]
    if len(scenes)!=7:
        raise ValueError('Changed scene roster')
    def one(scene):
        old=scene['name'].endswith('_6320.SAFE')
        return {'scene':scene,'raw':previous['selected_peak_overlap_raw_availability'] if old else raw_port(scene),
                'raw_probe_reused':old,
                'mirror_vh_vv':previous['selected_peak_overlap_cc0_rfinject_mirror'] if old else
                {pol:bucket_test(scene['name'],pol) for pol in ('vv','vh')}}
    with ThreadPoolExecutor(max_workers=8) as pool:
        scene_requests=[pool.submit(one,scene) for scene in scenes]
        catalog=pool.submit(match_eopf,point)
        files=pool.submit(ordinary_labels,previous)
        labels,size=files.result()
        timing=[pool.submit(burst_clocks,scene,point,labels) for scene in scenes]
        rows=[a.result()|{'official_local_burst':b.result()} for a,b in zip(scene_requests,timing,strict=True)]
    strongest=sorted(rows,key=lambda r:r['scene']['strict_explicit_civil_class_windows'],reverse=True)[:2]
    with ThreadPoolExecutor(max_workers=2) as pool:
        focused=dict(zip((r['scene']['name'] for r in strongest),
                         pool.map(lambda r:smallest_scene_summary(r['scene'],point),strongest),strict=True))
    out={'label_zip_bytes':size,'parent_input_windows':len(labels),'scenes':rows,'eopf_subsets':catalog.result(),
         'asf_slc_alternative_in_largest_two_mother_clock_matches':focused,
         'additional_public_alternatives_for_local_burst_time_overlaps':prioritized_additions(rows,point),
         'raw_range_probe_new_scenes':sum(not row['raw_probe_reused'] for row in rows),
         'new_fully_adjudicated_rd_scenes':0,'new_certified_water_area_km2':0,'audio_bytes_read':0}
    args.output.write_text(json.dumps(out,sort_keys=True,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
