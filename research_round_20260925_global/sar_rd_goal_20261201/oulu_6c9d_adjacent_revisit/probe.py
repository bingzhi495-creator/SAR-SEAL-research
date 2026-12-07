"""Verify Oulu 6C9D public availability, focused clocks and an anonymous matched-orbit control."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import runpy
from urllib.parse import urlsplit
from xml.etree import ElementTree as XML

import numpy as np
import requests
from scipy.interpolate import LinearNDInterpolator
from shapely.geometry import Point, shape
import tifffile

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
CMR = 'https://cmr.earthdata.nasa.gov/search/granules.umm_json'
CDSE = 'https://catalogue.dataspace.copernicus.eu/odata/v1/Products'
HF = 'https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/'
STAC = 'https://earth-search.aws.element84.com/v1/search'
PORTNET = 'https://meri.digitraffic.fi/api/port-call/v1/port-calls'
ALASKA = 'https://datapool.asf.alaska.edu/RAW/SB/'
ARCHIVE = 'https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/'
REVISIT = 'S1B_IW_GRDH_1SDV_20211004T154919_20211004T154944_028988_037591_CCE2'
TARGET = 'S1B_IW_GRDH_1SDV_20210922T154918_20210922T154943_028813_03704F_6093'
EARLIER = 'S1B_IW_RAW__0SDV_20210922T154914_20210922T154947_028813_03704F_6C9D'
LATER = 'S1B_IW_RAW__0SDV_20210922T154939_20210922T155012_028813_03704F_EB0C'
NOMINAL_BURST = ('G2988786797-ASF','G2988787072-ASF')


def clock(value):
    time = datetime.fromisoformat(value.replace('Z', '+00:00'))
    return (time if time.tzinfo else time.replace(tzinfo=timezone.utc)).timestamp()


def iso(value):
    return datetime.fromtimestamp(value, timezone.utc).isoformat(timespec='microseconds')


def get(url, cap, params=None, span=None, diagnostic=False):
    headers = {'Accept-Encoding':'gzip' if url==PORTNET else 'identity'}
    if span:
        headers['Range'] = f'bytes={span[0]}-{span[1]}'
    request = lambda: requests.get(url,params=params,headers=headers,timeout=(9,20),stream=True,
                                    auth=lambda r:r,allow_redirects=diagnostic)
    try:
        response = request()
    except requests.RequestException:
        response = request()
    with response as out:
        extent = out.headers.get('Content-Range')
        path = urlsplit(out.url)
        receipt = dict(request_url=out.request.url if not diagnostic else url,
                       status_chain=[r.status_code for r in out.history]+[out.status_code],
                       final_origin_path=path.scheme+'://'+path.netloc+path.path,
                       content_range=extent)
        if diagnostic:
            # No API error, redirect body, login response or raw bytes go to disk.
            if out.status_code != 206 or not extent or not extent.startswith('bytes 0-31/'):
                return b'', dict(receipt,accepted_range_bytes=0)
            data = out.raw.read(32)
            if len(data)!=32:
                raise ValueError('Truncated diagnostic range')
            return b'',dict(receipt,accepted_range_bytes=len(data),
                            zip_magic=data[:4]==b'PK\x03\x04',json_object_prefix=data.lstrip().startswith(b'{'))
        data = out.raw.read(cap+1,decode_content=True)
        if len(data)>cap or out.status_code!=(206 if span else 200):
            raise ValueError(f'Unexpected bounded response {out.status_code} from {url}')
        if span and (len(data)!=span[1]-span[0]+1 or not extent.startswith(f'bytes {span[0]}-{span[1]}/')):
            raise ValueError(f'Unexpected science byte range from {url}')
        return data, dict(receipt,bytes=len(data),sha256=sha256(data).hexdigest())


def directory(name, sites):
    q = {'$filter':f"Name eq '{name}.SAFE'",'$select':'Name,Id,ContentDate,Online,GeoFootprint,S3Path'}
    payload, evidence = get(CDSE,20_000,q)
    row, = json.loads(payload)['value']
    geom = shape(row['GeoFootprint'])
    return dict(name=row['Name'],id=row['Id'],online=row['Online'],s3_path=row['S3Path'],
                utc=[row['ContentDate']['Start'],row['ContentDate']['End']],
                nominal_cover={k:geom.covers(Point(lon,lat)) for k,(lat,lon) in sites.items()},receipt=evidence)


def catalogue_bursts(sites):
    values=[]
    for cid in NOMINAL_BURST:
        payload, proof = get(CMR,24_000,params={'concept_id':cid,'page_size':1})
        row, = json.loads(payload)['items']
        data = row['umm']
        interval = data['TemporalExtent']['RangeDateTime']
        polygon = data['SpatialExtent']['HorizontalSpatialDomain']['Geometry']['GPolygons'][0]['Boundary']['Points']
        coords = [(x['Longitude'],x['Latitude']) for x in polygon]
        if coords[0]!=coords[-1]:
            coords.append(coords[0])
        geom = shape({'type':'Polygon','coordinates':[coords]})
        values.append(dict(concept=cid,granule=data['GranuleUR'],source_slc=data['InputGranules'],
                           utc=[interval['BeginningDateTime'],interval['EndingDateTime']],
                           nominal_covers={k:geom.covers(Point(lon,lat)) for k,(lat,lon) in sites.items()},receipt=proof))
    return values


def routes(earlier):
    af_bytes, af = get(CMR,22_000,params={'provider':'ASF','producer_granule_id':EARLIER})
    safe, = [row for row in json.loads(af_bytes)['items'] if row['umm']['GranuleUR']==EARLIER+'-RAW']
    url, = [x['URL'] for x in safe['umm']['RelatedUrls'] if x['Type']=='GET DATA']
    if url != ALASKA+EARLIER+'.zip':
        raise ValueError('ASF published a different product archive')
    store = 'https://eodata.dataspace.copernicus.eu'+earlier['s3_path']+'/manifest.safe'
    later = 's1b-iw-raw-s-vv-20210922t154939-20210922t155012-028813-03704f.zarr/zarr.json'
    checkout = {
        'ASF_RAW_zip':url,
        'CDSE_RAW':f"https://download.dataspace.copernicus.eu/odata/v1/Products({earlier['id']})/$value",
        'CDSE_RAW_Zipper':f"https://zipper.dataspace.copernicus.eu/odata/v1/Products({earlier['id']})/$value",
        'CDSE_RAW_S3_manifest':store,
        'RFInject_6C9D_VV':HF+'s1b-iw-raw-s-vv-20210922t154914-20210922t154947-028813-03704f.zarr/zarr.json',
        'RFInject_6C9D_VH':HF+'s1b-iw-raw-s-vh-20210922t154914-20210922t154947-028813-03704f.zarr/zarr.json',
        'RFInject_EB0C_VV_control':HF+later,
    }
    with ThreadPoolExecutor(5) as pool:
        replies = {key:pool.submit(get,val,32,span=(0,31),diagnostic=True) for key,val in checkout.items()}
        evidence = {key:f.result()[1] for key,f in replies.items()}
    return dict(asf_listing=af,asf_public_granule=safe['meta']['concept-id'],
                anonymous_archive_attempts=evidence,
                successfully_read_new_source_echo_bytes=0)


def root(name, year, month, day):
    return f'{ARCHIVE}{year}/{month}/{day}/IW/DV/{name}/'


def focused(root_url, sites, pol):
    xml, proof = get(root_url+f'annotation/iw-{pol}.xml',2_000_000)
    doc = XML.fromstring(xml)
    header = doc.find('adsHeader')
    coords = []
    for node in doc.iter('geolocationGridPoint'):
        values = [float(node.findtext(field)) for field in ('longitude','latitude','line','pixel','incidenceAngle')]
        coords.append(values+[clock(node.findtext('azimuthTime'))])
    matrix = np.array(coords)
    interp = LinearNDInterpolator(matrix[:,:2],matrix[:,2:])
    fields = ('firstAzimuthLine','lastAzimuthLine','firstRangeSample','lastRangeSample')
    iw = {row.findtext('swath'):[tuple(int(b.findtext(field)) for field in fields)
                                 for b in row.findall('.//swathBounds')]
          for row in doc.findall('.//swathMerge')}
    local = {}
    for key,(lat,lon) in sites.items():
        line,pixel,incid,time = interp(lon,lat)
        if not np.isfinite(time):
            raise ValueError('Focus annotation lacks target coverage')
        bands = [swath for swath,rects in iw.items() if any(
                 a<=line<=b and c<=pixel<=d for a,b,c,d in rects)]
        local[key] = dict(zero_doppler_geolocation_utc=iso(time), incidence_angle_deg=round(float(incid),6),
                          swath_merge_support=bands)
    return dict(product_time=[header.findtext(k)+'Z' for k in ('startTime','stopTime')],
                absolute_orbit=int(header.findtext('absoluteOrbitNumber')),
                datatake=f"{int(header.findtext('missionDataTakeId')):06X}",locations=local,receipt=proof)


def matched_revisit(sites, previous):
    params = {'collections':'sentinel-1-grd','bbox':'25.4147,64.99735,25.4154,64.99775',
              'datetime':'2021-10-04T15:48:30Z/2021-10-04T15:52:00Z','limit':10}
    data, cat = get(STAC,25_000,params)
    stac, = json.loads(data)['features']
    a=stac['properties']
    if stac['id'] != REVISIT.rsplit('_',1)[0] or a['sat:relative_orbit']!=87:
        raise ValueError('Unexpected later acquisition or orbit')
    url = root(REVISIT,2021,10,4)
    px = focused(url,sites,'vv')
    t0=min(clock(d['zero_doppler_geolocation_utc']) for d in px['locations'].values())
    t1=max(clock(d['zero_doppler_geolocation_utc']) for d in px['locations'].values())
    port_data, port_receipt = get(PORTNET,180_000,{'locode':'FIOUL','from':'2021-09-28T00:00:00Z',
                                                   'to':'2021-11-03T00:00:00Z'})
    entries = json.loads(port_data)['portCalls']
    occupied = []
    for rec in entries:
        for step in rec['portAreaDetails']:
            first,last = step.get('ata'),step.get('atd')
            if first and last and clock(first)<=t0<=t1<=clock(last):
                occupied.append((step.get('portAreaCode'),step.get('berthCode')))
    pairs = {'OR102':('OR','102'),'NS201':('NS','201')}

    # Reuse exactly the comparison geometries and classifier of the earlier public receipt.
    aspect = runpy.run_path(str(PARENT/'oulu_focused_grd_boundary'/'study.py'))
    tiff_url = url+'measurement/iw-vv.tiff'
    hdr, hdr_receipt = get(tiff_url,262_144,span=(0,262_143))
    with tifffile.TiffFile(BytesIO(hdr)) as tif:
        image = tif.pages[0]
        ties = np.asarray(image.tags[33922].value).reshape(-1,6)
        lat,lon=sites['OR102']
        col,row = map(lambda y:int(round(y)),LinearNDInterpolator(ties[:,3:5],ties[:,:2])(lon,lat))
        nr,nc = image.tilelength,image.tilewidth
        ind = (row//nr)*((image.imagewidth+nc-1)//nc)+col//nc
        left, n = image.dataoffsets[ind],image.databytecounts[ind]
        if not 0<n<=1_500_000 or not (35<=row%nr<nr-35 and 35<=col%nc<nc-35):
            raise ValueError('Revisit local fixed comparison exceeds declared science read')
        data, tile_proof = get(tiff_url,n,span=(left,left+n-1))
        tile,_,_=image.decode(data,ind)
        y,x = row%nr,col%nc
        amp = tile[0,y-35:y+36,x-35:x+36,0]
        if amp.shape!=(71,71) or (amp<=0).any():
            raise ValueError('No complete positive data support in the planned revisit window')
        rows,cols=np.mgrid[row-35:row+36,col-35:col+36]
        points=LinearNDInterpolator(ties[:,:2],ties[:,3:5])(cols,rows)
        along,water=aspect['coordinates'](points[:,:,0],points[:,:,1])
        stats=aspect['measure'](amp,along,water)
    comparison = {key:previous['rasters']['6093_vv']['shape_statistics']['zones'][key]
                  for key in aspect['ZONES']}
    return dict(product=REVISIT,stac_receipt=cat,relative_orbit=a['sat:relative_orbit'],
                pass_direction=a['sat:orbit_state'],focused=px, portnet_receipt=port_receipt,
                portnet_n_history_rows=len(entries),portnet_all_fioul_covering_intervals=len(occupied),
                portnet_reported_intervals={k:occupied.count(v) for k,v in pairs.items()},
                via_public_vv_tiff=dict(header=hdr_receipt,tile=tile_proof, core_valid_pixels=int(amp.size),
                                       zones_follow_previous=True,stats=stats,earlier_vv_zones=comparison),
                no_confirmed_empty_water=True,new_native_echo_bytes=0)


def main():
    pts = json.loads((PARENT/'oulu_eb0c_berth_georeference'/'receipt.json').read_bytes())['berth_references']
    sites={k:v['representative_lat_lon'] for k,v in pts.items()}
    previous=json.loads((PARENT/'oulu_focused_grd_boundary'/'receipt.json').read_bytes())
    lineage=previous['lineage']['6093']
    if lineage['raw']!=EARLIER+'.SAFE':
        raise ValueError('6093 source lacks the exact earlier Level-0 product')
    geom=json.loads((PARENT/'oulu_eb0c_berth_native_windows'/'geometry_refined.json').read_bytes())['windows']
    base=root(TARGET,2021,9,22)
    with ThreadPoolExecutor(6) as pool:
        names=pool.submit(directory,EARLIER,sites),pool.submit(directory,LATER,sites)
        burst=pool.submit(catalogue_bursts,sites)
        annotations=[pool.submit(focused,base,sites,pol) for pol in ('vv','vh')]
        revisit=pool.submit(matched_revisit,sites,previous)
        earlier,later=[f.result() for f in names]
        checks=routes(earlier)
        vv,vh=[f.result() for f in annotations]
        official=burst.result()
        control=revisit.result()
    native = {}
    for site,data in geom.items():
        times=[clock(t) for t in data['header_utc']]
        local=[clock(t) for t in data['planned_window_utc']]
        t=clock(vv['locations'][site]['zero_doppler_geolocation_utc'])
        other=clock(vh['locations'][site]['zero_doppler_geolocation_utc'])
        native[site]=dict(previous_EB0C_64_utc=data['planned_window_utc'],previous_EB0C_public_group_utc=data['header_utc'],
                          focused_6093_vv_point_clock_inside_existing_EB0C_group=times[0]<=t<=times[1],
                          focused_6093_vv_point_clock_inside_existing_EB0C_64=local[0]<=t<=local[1],
                          vv_point_clock_after_EB0C_64_ms=round(1000*(t-local[1]),3),
                          same_geolocation_VV_minus_VH_clock_ms=round(1000*(t-other),3),
                          revisit_minus_6093_vv_incidence_deg=round(control['focused']['locations'][site]['incidence_angle_deg']
                                                                  -vv['locations'][site]['incidence_angle_deg'],6))
    return dict(earlier_L0=earlier,later_L0=later,archives=checks,focused_6093_manifest_existing=lineage,
                focused_6093_independent_annotation={'VV':vv,'VH':vh},matched_same_pass_burst=official,
                public_EB0C_existing_native_and_focused_clock_comparison=native,
                later_same_orbit_control=control,formal_scored_water_km2=0,formal_scored_vessels=0,
                matching_waveform_packets_across_L0_slices_demonstrated=False)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('receipt',type=Path)
    args=parser.parse_args()
    args.receipt.write_text(json.dumps(main(),indent=2,allow_nan=False)+'\n',encoding='utf-8')
