"""Bounded official Umbra metadata and independent complete AIS day admission, no radar samples."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
import json, struct, sys, time, zlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
import shapefile
import shapely
from scipy.ndimage import binary_erosion
from shapely.geometry import shape
from shapely.ops import transform, unary_union
from urllib3.exceptions import HTTPError

BASE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(BASE/p) for p in ('independent_cphd_band_preflight','charleston_civil_ais_reference')]
from preflight import (C, GRID, HALF_POWER_WIDTH, MetadataReader, PULSES, effective_subband,
                       footprint, geometry, metadata, physical_delays, pvp_array)
from lock import domain_geometry, nominal_band, ring_sum, Transformer
from ais_reference import extract_reference

PORTS={
 'Savannah':(32617,'phase_history_rd',('13051','45053')),
 'Seattle':(32610, None, ('53033','53035')),
 'New Orleans':(32615, None, ('22071','22051')),
 'Long Beach':(32611,'long_beach_first_blind',('06037','06059')),
 'Newark':(32618,'newark_phase_history',('34013','34017','34039','36085')),
}
DATA=[
 ('2025-01-09','Long Beach','19be299e-45be-4afb-ba08-56b44d39f210','18-05-27','07',461054556,1191386,1519465,'30760923'),
 ('2025-02-09','New Orleans','7eed79b0-ce73-4044-8a57-c775567e4168','03-59-17','08',423296270,1345101,1707266,'5366942b'),
 ('2025-02-15','Newark','b411bf0d-a4c0-4e87-ab1c-516f703baf09','15-41-36','10',431629123,1473337,1866376,'4bd1a03b'),
 ('2025-03-15','Seattle','dc964cfd-0a0d-4aa4-a5ef-bed8489d073e','04-40-11','05',387994082,1518750,1952062,'991f3ff7'),
 ('2025-03-18','Seattle','9637afeb-0aad-4dde-8c76-f94c2a53f867','17-49-42','05',392468638,1461934,1881536,'98076281'),
 ('2025-03-24','Seattle','82bcfaf1-31d1-4553-bb68-d44e4d0445fc','19-23-18','08',401255371,1410438,1786505,'58792f48'),
 ('2025-05-16','Long Beach','0bf9999d-1d68-44bc-b65a-289cd4b679fa','05-43-49','08',303192218,1324648,None,'aa31a6c5'),
 ('2025-06-25','Newark','12abcf72-5312-42f7-ad36-2adb64036af6','02-46-20','08',None,None,None,None),
 ('2025-07-29','Savannah','23828ba7-f0f0-4cbd-8cce-9cdaadc78b74','16-04-07','08',None,None,None,None),
 ('2025-10-19','Newark','6a0eea95-4610-4a37-8f71-9218ecdf3d5c','16-06-33','10',None,None,None,None),
 ('2025-06-22','Long Beach','073fb113-9502-49f1-b37a-571fe53eca0e','04-38-15','05',269143928,1408802,1822418,'41b49c7c'),
 ('2025-07-19','Long Beach','207f30b2-4d08-444a-9ebc-bb970b569120','17-52-28','05',222253093,1309805,1708258,'fac32896'),
]
ARCHIVE='https://zenodo.org/records/22169952/files/national_port_ais_2025.zip'
ALTERNATE='https://zenodo.org/api/records/23943768/files/national_port_ais_2025.zip/content'
ARCSIZE=490136859
SHORE='https://www2.census.gov/geo/tiger/TIGER2024/AREAWATER/'
S3='https://s3.us-west-2.amazonaws.com/umbra-open-data-catalog/sar-data/task-data/'


def water(port):
    epsg, cache, counties = PORTS[port]
    polys=[]
    info={}
    for county in counties:
        name=f'tl_2024_{county}_areawater'
        if cache:
            data=(BASE.parent/cache/(name+'.zip')).read_bytes()
            source='already present Census grid geometry'
        else:
            with requests.Session() as s:
                s.trust_env=False
                with s.get(SHORE+name+'.zip',headers={'Accept-Encoding':'identity'},stream=True,
                           timeout=(5,12),allow_redirects=False) as r:
                    r.raise_for_status()
                    data=r.raw.read(1800001)
            source='official Census 2024 AREAWATER'
        if len(data)>1800000:
            raise ValueError('Water archive capped at 1.8 MB per county')
        with ZipFile(BytesIO(data)) as z:
            if z.testzip() is not None:
                raise ValueError('Census source CRC mismatch')
            prj=z.read(name+'.prj').decode()
            if not ('NAD_1983' in prj or 'North_American_1983' in prj):
                raise ValueError('Census source CRS unknown')
            shp=shapefile.Reader(shp=BytesIO(z.read(name+'.shp')),shx=BytesIO(z.read(name+'.shx')))
            points=[shapely.make_valid(shape(v.__geo_interface__)) for v in shp.iterShapes()]
            polys.extend(points)
            info[county]=dict(bytes=len(data),polygons=len(points),source=source)
    nad=Transformer.from_crs(4269,epsg,always_xy=True)
    return transform(nad.transform,unary_union(polys)).buffer(-20), info


def spectrum_support(radar_url, stac_url, epsg, water_future):
    outline,nbytes=footprint({'stac':stac_url})
    radar=MetadataReader(radar_url)
    try:
        m=metadata(radar); _,xml,block,_,fmt=m
        assert fmt=='CF8'
        n=int(xml.findtext('Data/Channel/NumVectors'))
        first=n//2-PULSES//2
        channel,p=pvp_array(radar,m,first,PULSES)
        if not ((p['SIGNAL']==1).all() and (np.diff(p['TxTime'])>0).all()):
            raise ValueError('bad CPHD signal flags or time order in metadata')
        row=int(channel.findtext('NumSamples'))
        starts,bs=effective_subband(p,row,2048)
        if bs!=2048:
            raise ValueError('missing common 2,048-bin central frequency support')
        offsets=block['SIGNAL'][0]+int(channel.findtext('SignalArrayByteOffset'))+(
            (first+np.arange(PULSES,dtype=np.int64))*row+starts)*8
        assert (offsets>=block['SIGNAL'][0]).all() and (offsets+2048*8<=sum(block['SIGNAL'])).all()
        cropped=dict(p,SC0=p['SC0']+starts*p['SCSS'])
        range_axis,_,_=nominal_band(cropped,2048)
        wide_axis,_,_=nominal_band(p,row)
        xyz,basis,active=geometry(xml)
        ecef=Transformer.from_crs(4978,epsg,always_xy=True)
        wgs=Transformer.from_crs(4326,epsg,always_xy=True)
        mapped,water_info=water_future.result()
        mapped=mapped.intersection(transform(wgs.transform,outline))
        wet=active.copy()
        for dx,dy in ((-1,-1),(-1,1),(1,-1),(1,1)):
            corner=xyz+(dx*basis[0]+dy*basis[1])*GRID/4
            x,y,_=ecef.transform(*np.moveaxis(corner,-1,0));wet &= shapely.contains_xy(mapped,x,y)
        if not wet.any():raise ValueError('no officially mapped eroded water in plane')
        tau,gr=physical_delays(xyz[wet],p,basis)
        valid=(tau>=range_axis[0])&(tau<range_axis[-1]); full=(tau>=wide_axis[0])&(tau<wide_axis[-1])
        mask=wet.copy();mask[wet] &= valid
        core=mask&(ring_sum(mask.astype('i4'))>=36)&binary_erosion(active)
        if not core.any():raise ValueError('no represented common wet candidate cells')
        x,y,_=ecef.transform(*np.moveaxis(xyz,-1,0)); search_domain,area=domain_geometry(np.stack((x,y),axis=-1),core)
        width=float((HALF_POWER_WIDTH/(2048*np.median(p['SCSS'])*gr[valid])).max())
        epoch=np.datetime64(xml.findtext('Global/Timeline/CollectionStart').rstrip('Z'),'ns')
        clock=[str(epoch+np.timedelta64(round(x*1e9),'ns'))+'Z' for x in (p['TxTime'][0],p['TxTime'].mean(),p['TxTime'][-1])]
        detail=dict(pvp_clock=clock,object_etag=radar.etag,vector_index=first,raw_samples_per_row=row,
                    aperture_metadata_bytes=radar.count,stac_bytes=nbytes,epsg=epsg,
                    modeled_common_water_cells=int(core.sum()),modeled_common_water_km2=area/1e6,
                    narrow_support_cells=int(valid.sum()),full_support_cells=int(full.sum()),
                    worst_hann_fwhm_m=width,fwhm_within_24_m=width<=24,
                    planned_payload_bytes=PULSES*2048*8, planned_payload_ranges=PULSES,
                    waveform_bytes_read=0,census=water_info)
        return outline,search_domain,wgs,detail
    finally:
        radar.session.close()


def grab(start, size, deadline, tally):
    """Resume only new bytes from approved, exact public ranges."""
    answer=bytearray(); stop=start+size-1
    for attempt in range(5):
        if len(answer)==size or time.monotonic()>=deadline:
            break
        a=start+len(answer); span=f'{a}-{stop}'; link=ARCHIVE if not attempt%2 else ALTERNATE
        q={'download':1} if not attempt%2 else {'range_key':span}
        try:
            with requests.Session() as s:
                s.trust_env=False
                with s.get(link,params=q,headers={'Accept-Encoding':'identity','Range':f'bytes={span}'},
                           stream=True,timeout=(6,14),allow_redirects=False) as r:
                    if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {span}/{ARCSIZE}':
                        raise ValueError(f'UTC reference archive interval refused ({r.status_code})')
                    for chunk in r.iter_content(4096):
                        if len(answer)+len(chunk)>size:
                            raise ValueError('reference body exceeds verified planned interval')
                        answer.extend(chunk)
                        tally['ais_body_bytes']+=len(chunk)
                        if time.monotonic()>=deadline:break
        except (requests.RequestException,HTTPError,ValueError):
            continue
    if len(answer)!=size:
        raise TimeoutError(f'Exact public archive view incomplete after {len(answer)} of {size} bytes')
    return bytes(answer)


def member(day, loc, packed, plain, crc, tally):
    deadline=time.monotonic()+175
    header=grab(loc,30,deadline,tally)
    assert header[:4]==b'PK\x03\x04' and struct.unpack_from('<H',header,8)[0]==8
    a,b=struct.unpack_from('<2H',header,26)
    name=grab(loc+30,a,deadline,tally).decode('utf8')
    assert name==f'year=2025/month={day[5:7]}/pings_{day}.parquet'
    first=loc+30+a+b
    data=grab(first,packed,deadline,tally)
    raw=zlib.decompress(data,-15)
    if (plain is not None and len(raw)!=plain) or zlib.crc32(raw)!=int(crc,16):
        raise ValueError('reference member invalid CRC or decoded size')
    p=pq.ParquetFile(BytesIO(raw))
    names=['mmsi','timestamp','lon','lat','vessel_type','sog','source_file']
    d=p.read(columns=names).to_pandas()
    assert set(d.source_file)=={f'ais-{day}.csv.zst'}
    return d,dict(crc=crc,date_member_rows=len(d),member_expected_length=packed,
                  reference_data_range=[first,first+packed-1],member=name,complete_verified=True)


def counts(data, outline, search, wgs, clock):
    groups,extra=extract_reference(data,'sog',outline,clock)
    by_role={}; ids={}; movers=set()
    for name,positions in groups.items():
        x,y=wgs.transform([p.lon for p in positions],[p.lat for p in positions]); keep=shapely.covers(search,shapely.points(x,y))
        p=[v for v,k in zip(positions,keep,strict=True) if k]; ids[name]={x.reference_index for x in p}
        moving={q.reference_index for q in p if q.speed_kn is not None and 1<=q.speed_kn<=50}
        if name!='bracket_120s':movers |= moving
        by_role[name]=dict(in_footprint=len(positions),modeled_common_water=len(p),speed_ge_1_kn=len(moving))
    tight=ids['direct_interval']|ids['nearest_30s']|ids['bracket_60s']
    return dict(by_role=by_role,distinct_tight_common_water=len(tight),
                distinct_moving_evidence_tight=len(tight&movers),distinct_any_common_water=len(set().union(*ids.values())),
                local_source_rows=extra['expanded_scope_rows'], conflict_excluded=extra['class_or_duplicate_position_conflicts'])


def examine(row, water_future, metadata_only):
    day,port,folder,hhmmss,satellite,loc,packed,plain,crc=row
    stem=f'{day}-{hhmmss}_UMBRA-{satellite}'; base=S3+folder+'/'+stem+'/'+stem
    state=dict(date=day,port=port,stac=base+'.stac.v2.json',cphd=base+'_CPHD.cphd',ais_body_bytes=0)
    try:
        outline,area,wgs,detail=spectrum_support(state['cphd'],state['stac'],PORTS[port][0],water_future)
        state['radar_metadata']=detail
        print('PREFLIGHT',json.dumps(state,allow_nan=False),flush=True)
        if metadata_only or loc is None:
            return state
        ais,fields=member(day,loc,packed,plain,crc,state)
        state['ais_transport']=fields
        state['coverage']=counts(ais,outline,area,wgs,detail['pvp_clock'])
    except (requests.RequestException,HTTPError,TimeoutError,ValueError,AssertionError,OSError,KeyError) as exc:
        state['terminal']=dict(type=type(exc).__name__,detail=str(exc)[:150])
    return state


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("date", nargs="+", choices=sorted(row[0] for row in DATA))
    parser.add_argument("--metadata-only", action="store_true")
    args=parser.parse_args()
    chosen=[row for row in DATA if row[0] in args.date]
    assert sum((row[6] or 0)+120 for row in chosen)+3*42393<12*1024**2
    with ThreadPoolExecutor(max_workers=4) as shore, ThreadPoolExecutor(max_workers=8) as pool:
        shore_jobs={key:shore.submit(water,key) for key in {row[1] for row in chosen}}
        jobs=[pool.submit(examine,row,shore_jobs[row[1]],args.metadata_only) for row in chosen]
        for f in as_completed(jobs):print('RESULT',json.dumps(f.result(),allow_nan=False),flush=True)
