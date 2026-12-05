"""Admit the independent wide New York Bight Capella pass using exact official NOAA pages."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from hashlib import sha256
import json
from math import cos, radians
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import requests
from scipy.interpolate import CubicHermiteSpline
from shapely import force_2d, make_valid
from shapely.geometry import box, shape
from shapely.ops import transform, unary_union

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path[:0] = [str(PUBLIC / p) for p in ('sf_dec04_official_projection','port_said_clock_second_look')]
import intake
import adaptive_pages as adaptive
from adaptive_pages import Transport, points_by_row, tracks_by_row
from intake import CLASSES, federal_polygons, sparse
from verify_clock import MetadataDownload, metadata, pvp_array, fit_ephemeris, regional_url
from boston_pair import aggregate

DATE='2024-10-01'
TARGET='CAPELLA_C09_SM_{}_HH_20241001001135_20241001001151'
BASE=('https://capella-open-data.s3.us-west-2.amazonaws.com/stac/capella-open-data-by-datetime/'
      'capella-open-data-2024/capella-open-data-2024-10/capella-open-data-2024-10-01/')
COLLECT_ID='1c2dcb82-e83f-4ff2-aeed-d17b56ee20c3'
URL='https://ocmgeodatastor1.blob.core.windows.net/marinecadastre/ais2024/ais-2024-10-01.parquet'
SIZE,ETAG,NROWS,NGROUPS,FOOTER=269_424_473,'0x8DDB02801B1B3BA',8_570_408,9,26_865
COST=41*1024**2
FALLBACK_OCEAN=HERE.parents[1]/'independent_pass_inventory/catalog_cache/ocean.json'

intake.HERE, intake.URL, intake.ETAG, intake.SIZE = HERE,URL,ETAG,SIZE
intake.sparse.ETAG,intake.sparse.SIZE=ETAG,SIZE
adaptive.URL=URL


def publish(filename,value):
    (HERE/filename).write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf8')


def locked_footer():
    with requests.Session() as client:
        client.trust_env=False
        md,n,tag,length=sparse.footer(client,URL)
    if (n,tag,md.num_rows,md.num_row_groups,length)!=(SIZE,ETAG,NROWS,NGROUPS,FOOTER):
        raise ValueError('Live NOAA archive identity differs from its public lock')
    return md


def radar():
    reader=MetadataDownload()
    try:
        stac={}
        paths={}
        for k in ('CPHD','GEC'):
            label=TARGET.format(k)
            paths[k]=f'{BASE}{label}/{label}.json'
            stac[k]=json.loads(reader.fetch(paths[k]))
            if stac[k]['properties']['capella:collect_id']!=COLLECT_ID:
                raise ValueError('Official paired product collection ID changed')
        geom=force_2d(shape(stac['CPHD']['geometry'])).intersection(force_2d(shape(stac['GEC']['geometry'])))
        if geom.is_empty or not geom.is_valid:
            raise ValueError('Invalid public common scene outline')
        reader.range_url=regional_url(stac['CPHD']['assets']['HH']['href'])
        meta=metadata(reader)
        xml=meta[1]; data,=xml.findall('Data/Channel')
        n,ns=[int(data.findtext(k)) for k in ('NumVectors','NumSamples')]
        if meta[4]!='CI4':
            raise ValueError('Expected actual CI4 waveform geometry')
        epoch=pd.Timestamp(xml.findtext('Global/Timeline/CollectionStart'))
        indices=(0,n//4,n//2,3*n//4,n-1)
        pvps=[pvp_array(reader,meta,index,1)[1] for index in indices]
        points=[{'TxTime':p['TxTime'],'RcvTime':p['RcvTime'],'TxPos':p['TxPos'][0],'RcvPos':p['RcvPos'][0]} for p in pvps]
        companion_url=regional_url(stac['GEC']['assets']['metadata']['href'])
        aligned=json.loads(reader.fetch(companion_url))['collect']
        state=aligned['state']; orbit=state['state_vectors']
        if state['coordinate_system']['type']!='ecef':
            raise ValueError('Wrong official orbit reference frame')
        rel=(pd.to_datetime([p['time'] for p in orbit],utc=True)-epoch).total_seconds()
        curve=CubicHermiteSpline(rel,[p['position'] for p in orbit],[p['velocity'] for p in orbit],axis=0,extrapolate=False)
        tx=fit_ephemeris(curve,rel,epoch,points,'TxTime','TxPos')
        rx=fit_ephemeris(curve,rel,epoch,points,'RcvTime','RcvPos')
        err=max(u['four_held_out_position_residual_max_m'] for u in (tx,rx))
        delay=(pd.Timestamp(rx['orbit_aligned_first_middle_last_utc'][-1])-pd.Timestamp(aligned['stop_timestamp'])).total_seconds()
        if err>.02 or abs(delay)>.002:
            raise ValueError(f'GEC-relative PVP clock validation failed: {err} m, {delay} s')
        signal_base,signal_size=meta[2]['SIGNAL']; channel_offset=int(data.findtext('SignalArrayByteOffset'))
        ix=min(n-1,n//2)
        samples=min(128,ns)
        start=signal_base+channel_offset+4*(ix*ns+(ns-samples)//2)
        if start<signal_base or start+4*samples>signal_base+signal_size:
            raise ValueError('Fixed waveform probe leaves the verified signal block')
        echo=reader.fetch(reader.range_url,(start,start+4*samples-1))
        values=np.frombuffer(echo,dtype='>i2').reshape(-1,2)
        if not np.any(values):
            raise ValueError('Fixed waveform probe lacks a nonzero complex sample')
        interval=tuple(pd.Timestamp(tx['orbit_aligned_first_middle_last_utc'][i]).to_pydatetime(warn=False) for i in (0,2))
        result=dict(collect_id=COLLECT_ID,stac=paths,public_cphd=reader.range_url,public_gec_metadata=companion_url,
                    cphd_total_bytes=reader.size,etag=reader.etag,raw_dimensions=[n,ns],polarization='HH',domain='FX',format='CI4',
                    radar_response_bytes=reader.received,actual_signal_probe_samples=samples,
                    actual_signal_probe_nonzero=int(np.any(values!=0,axis=1).sum()),actual_signal_probe_sha256=sha256(echo).hexdigest(),
                    actual_signal_probe_bytes=len(echo),actual_signal_probe_vector=ix,tx=tx,rx=rx,receive_end_minus_gec_s=delay,
                    common_geographic_km2=area(geom,geom),orbit_vector_count=len(orbit))
        publish('radar.json',result)
        print('Same collect real waveform and Tx clock:',result['actual_signal_probe_nonzero'],[q.isoformat() for q in interval],flush=True)
        return geom,interval,result
    finally:
        reader.session.close()


def project(geom, outline, backward=False):
    lon,lat=outline.centroid.coords[0][:2]
    x,y=111319.491*cos(radians(lat)),111132.954
    if backward:
        return transform(lambda e,n:(e/x+lon,n/y+lat),geom)
    return transform(lambda a,b:((a-lon)*x,(b-lat)*y),geom)


def area(geom,outline):
    return project(geom,outline).area/1e6


def water(geom):
    region=box(*geom.buffer(.002).bounds)
    with ThreadPoolExecutor(2) as pool:
        try:
            features=list(pool.map(lambda cl:federal_polygons(region,*cl),CLASSES))
            features,receipts=zip(*features)
            shore=unary_union([force_2d(f).intersection(region) for f in features])
            if shore.is_empty:
                raise ValueError('USGS marine geometry empty')
            semantics='USGS mapped SeaOcean and Estuary'
        except (ValueError,OSError,AssertionError,requests.RequestException) as failure:
            raw=FALLBACK_OCEAN.read_bytes()
            digest=sha256(raw).hexdigest()
            if digest!='f9696a1337c746a0f6c8c13bc60d0f230d2ef8d105198d5657726c8f8e763fc2':
                raise ValueError('Fallback Natural Earth coastline snapshot changed')
            shore=make_valid(shape(json.loads(raw)['features'][0]['geometry'])).intersection(region)
            receipts=[dict(source='https://www.naturalearthdata.com/downloads/10m-physical-vectors/10m-ocean/',
                           geometry_sha256=digest,NHD_failure_type=type(failure).__name__)]
            semantics='Natural Earth marine water map'
    wet=project(project(shore,geom).buffer(-20),geom,backward=True).intersection(geom)
    if wet.is_empty:
        raise ValueError('No fixed marine water in the broad pass')
    report=dict(mask_input=semantics,official_sources=receipts,common_nominal_water_km2=area(shore.intersection(geom),geom),
                common_20m_inset_mapped_water_km2=area(wet,geom),not_actual_radar_process_area=True)
    publish('water.json',report)
    print('Independent mapped-water area:',report['common_20m_inset_mapped_water_km2'],flush=True)
    return wet,report


def time_stage(md,clock):
    center=clock[0]+(clock[-1]-clock[0])/2
    selected, totals=intake.target_times(md,center,time.monotonic()+150)
    path=HERE/'time_stage.json'
    proof=json.loads(path.read_bytes()); proof['footer_validated_bytes']=FOOTER
    publish('time_stage.json',proof)
    if not totals['complete']:
        raise TimeoutError('Not all timestamp ranges intersecting the exact time predicate completed')
    return {g:dict(zip(ix,ts)) for g,(ix,ts) in selected.items() if ix.size},totals


def run():
    start=time.monotonic()
    evidence=dict(source=URL,source_etag=ETAG,published_source_total_rows=NROWS,
                  individual_report_rows_written=0,formal_rd_scoring=False,complete_archive_time_and_geometry_scope=False)
    with ThreadPoolExecutor(2) as executor:
        radar_job=executor.submit(radar)
        md_job=executor.submit(locked_footer)
        geom,clock,radar_record=radar_job.result()
        water_job=executor.submit(water,geom)
        md=md_job.result()
        times,stage=time_stage(md,clock)
        print('Actual complete NOAA time records:', {g:len(rows) for g,rows in times.items()},flush=True)
        network=Transport(stage['accepted_bytes']+FOOTER+8,COST)
        try:
            local,evidence['geometry_row_counts'],evidence['geometry_projection']=points_by_row(md,times,geom,network)
            print('Projected official geometry local reports:',sum(map(len,local.values())),flush=True)
            tracks,evidence['identity_projection']=tracks_by_row(md,local,network)
            wet,mask_record=water_job.result()
            agg=aggregate(tracks,geom,wet,clock)
            evidence.update(complete_archive_time_and_geometry_scope=True,strict_tight_mapped_water_admission=agg['tight_union']['civil_water']>=4,
                            aggregate_references=agg)
        except (requests.RequestException,ValueError,OSError,AssertionError) as failure:
            evidence['terminal']=dict(type=type(failure).__name__,reason=str(failure)[:120])
        evidence['body_transport']=network.receipt()
        evidence['total_elapsed_s']=round(time.monotonic()-start,2)
        publish('result.json',evidence)
        print(json.dumps({k:v for k,v in evidence.items() if k in ('aggregate_references','body_transport','terminal')}),flush=True)


if __name__=='__main__':
    run()
