"""Audit anonymous AIS ship geometry and independent optical availability at OR/102."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from math import cos, radians, sin
from pathlib import Path
import re
import runpy

import numpy as np
import pandas as pd
from pyproj import Transformer
import requests
from shapely.geometry import Point, shape
import tifffile

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
EARTH = 'https://earth-search.aws.element84.com/v1/search'
CITY = 'https://kartta.ouka.fi/IMS/en'
NLS = 'https://avoin-karttakuva.maanmittauslaitos.fi/ortokuvat-ja-korkeusmallit/features/v2/collections'
NLS_AGREEMENT = 'https://sopimus-karttakuva.maanmittauslaitos.fi/metadata/features/v1/collections'
WCS = 'https://avoin-karttakuva.maanmittauslaitos.fi/avoin/wmts/1.0.0/WMTSCapabilities.xml'
SHORE = PUBLIC/'oulu_eb0c_berth_georeference'/'receipt.json'


def fetch(url, cap, params=None, span=None):
    headers = {'Accept-Encoding':'identity'}
    if span is not None:
        headers['Range'] = f'bytes={span[0]}-{span[1]}'
    with requests.get(url, params=params, headers=headers, auth=lambda r:r, timeout=(7,14), stream=True) as res:
        data = res.raw.read(cap+1,decode_content=True)
        extent = res.headers.get('Content-Range')
        if len(data)>cap or (span and (res.status_code != 206 or not extent
                                       or not extent.startswith(f'bytes {span[0]}-{span[1]}/')
                                       or len(data)!=span[1]-span[0]+1)):
            raise ValueError(f'Unexpected bounded response HTTP {res.status_code} for {url}')
        return data, dict(url_fingerprint=sha256(res.url.encode()).hexdigest(), status=res.status_code, bytes=len(data),
                          sha256=sha256(data).hexdigest(), content_range=extent)


def local_static_and_positions(cache, helper):
    calls, call_proof = helper['actual_berths']()
    records, archive_proof = helper['cache_members'](cache)
    identity = calls['OR'][1]
    static = pd.read_csv(records['metadata'],header=None,usecols=[0,2,4,5,8,9,10,11,12])
    key, = static.loc[static[4] == identity,2].unique()
    attrs = static.loc[static[2] == key]
    identical, = attrs[[5,8,9,10,11,12]].drop_duplicates().itertuples(index=False,name=None)
    kind,fix,*ab = map(int,identical)
    if not 70<=kind<=79 or min(ab)<=0:
        raise ValueError('Expected stable positive AIS offsets for the OR cargo reference')
    loc = []
    for chunk in pd.read_csv(records['location'],header=None,usecols=list(range(12)),chunksize=150_000):
        loc.append(chunk.loc[chunk[2] == key])
    pos = pd.concat(loc,ignore_index=True).sort_values(1)
    return tuple(ab), attrs[0].to_numpy()/1000, pos, helper['epoch'](calls['OR'][2][0]), call_proof, archive_proof


def unit(bearing):
    angle = radians(bearing)
    return np.array([sin(angle),cos(angle)])


def signed_offsets(east_north, quay):
    return [round(float(np.dot(east_north,unit(quay[k]))),3) for k in ('indicated_quay_axis_deg','water_bearing_deg')]


def use_quay(point, quay):
    x,y = quay['position_lonlat_deg']
    return np.array([6_371_000*radians(point[0]-x)*cos(radians(y)),6_371_000*radians(point[1]-y)])


def brackets(pos, t):
    time = pos[1].to_numpy()/1000
    ix = np.searchsorted(time,t)
    if not 0<ix<len(pos):
        raise ValueError('AIS does not bracket target time')
    lo,hi = pos.iloc[ix-1],pos.iloc[ix]
    span = np.array([t-time[ix-1],time[ix]-t])
    first,last = lo[[3,4]].to_numpy(dtype=float),hi[[3,4]].to_numpy(dtype=float)
    return first+(last-first)*span[0]/span.sum(),span


def round_bounds(values):
    return [round(float(values.min()),3),round(float(values.max()),3)]


def envelope(position, dimensions, heading, quay, rotation=0):
    front,back,port,starboard = dimensions
    long = unit(heading+rotation)
    star = unit(heading+rotation+90)
    center_delta = long*(front-back)/2+star*(starboard-port)/2
    offset = use_quay(position,quay)
    project = lambda value: signed_offsets(value,quay)
    extremes = np.array([project(offset+long*along+star*cross)
                         for along in (-back,front) for cross in (-port,starboard)])
    return dict(centre_relative_to_ais_reference_east_north_m=np.round(center_delta,3).tolist(),
                along_quay_water_normal_reference_m=project(offset),
                along_quay_water_normal_centre_m=project(offset+center_delta),
                nominal_along_quay_box_span_m=round_bounds(extremes[:,0]),
                nominal_water_normal_box_span_m=round_bounds(extremes[:,1]),
                heading_sensitivity_deg=rotation)


def orthography():
    objects = {u:fetch(u,350_000 if u==CITY else 30_000) for u in (CITY,NLS,NLS_AGREEMENT,WCS)}
    raw, output = objects[CITY]
    years = sorted({int(year) for year in re.findall(rb'"title":"Aerial Photo (\d{4})',raw)})
    return dict(city_public=[CITY,output], city_advertised_aerial_years=years,
                national_anonymous_endpoints=[dict(endpoint=u,**objects[u][1]) for u in (NLS,NLS_AGREEMENT,WCS)],
                other_instant_aerial_requires_reference_match=True)


def cog_samples(url, item, asset, coords):
    fields = item['assets'][asset]
    transform = fields['proj:transform']
    if transform[1] or transform[3] or transform[0]<=0 or transform[4]>=0:
        raise ValueError('Unsupported optical raster transform')
    epsg = item['properties'].get('proj:epsg') or int(item['properties']['proj:code'].split(':')[1])
    xy = Transformer.from_crs(4326,epsg,always_xy=True)
    points = [(int((y-transform[5])/transform[4]),int((x-transform[2])/transform[0]))
              for x,y in [xy.transform(*point) for point in coords]]
    head, header_proof = fetch(url,65_536,span=(0,65_535))
    with tifffile.TiffFile(BytesIO(head)) as tif:
        image = tif.pages[0]
        rows,columns = image.tilelength,image.tilewidth
        cross = (image.imagewidth+columns-1)//columns
        pieces = {}
        observations=[]
        for row,col in points:
            index = (row//rows)*cross + col//columns
            if index not in pieces:
                offset,count = image.dataoffsets[index],image.databytecounts[index]
                if not 0<count<=300_000 or len(pieces)>=4:
                    raise ValueError(f'Optical science read exceeds bound: {count} bytes')
                payload, tile_proof = fetch(url,count,span=(offset,offset+count-1))
                tile,_,_=image.decode(payload,index)
                pieces[index]=tile[0,:,:,0],tile_proof
            observations.append(int(pieces[index][0][row%rows,col%columns]))
    return observations,dict(asset=asset,spacing_m=transform[0],header=header_proof,
                             unique_pixel_count=len(set(points)),
                             tile_ranges=[v[1] for v in pieces.values()])


def optical(pos, helper, arrival, dimensions):
    params = {'bbox':'25.40,64.99,25.43,65.005','datetime':'2021-09-22T00:00:00Z/2021-09-22T23:59:59Z',
              'collections':'sentinel-2-l2a,landsat-c2-l2','limit':10}
    raw, source = fetch(EARTH,125_000,params)
    items=json.loads(raw)
    if len(items['features']) == 10 and any(link['rel']=='next' for link in items['links']):
        raise ValueError('The declared full UTC day response is paginated')
    result=[]
    for item in items['features']:
        if not item['id'].endswith('_1_L2A'):
            continue
        t=helper['epoch'](item['properties']['datetime'])
        local,span=brackets(pos,t)
        nearest=pos.iloc[(pos[1]/1000-t).abs().argmin()]
        ortho=shape(item['geometry'])
        bearing=float(nearest[11])
        chain=unit(bearing)
        cross=unit(bearing+90)
        ae,be,cl,dr=dimensions
        to_lonlat=lambda e,n: tuple(local+np.array([np.degrees(e/(6_371_000*cos(radians(local[1])))),
                                                     np.degrees(n/6_371_000)]))
        checks=[to_lonlat(*(chain*p+cross*q))
                for p in np.linspace(-be,ae,12) for q in (-cl,0,dr)]
        result.append(dict(product_id=item['id'], utc=item['properties']['datetime'],
                           before_actual_berthing_seconds=round(arrival-t,3),
                           range_from_port_area_anchor_m=round(helper['distance'](*local,*helper['ANCHORS']['OR']),1),
                           nearest_position_receipt_offset_seconds=round(nearest[1]/1000-t,3),
                           receipt_bracket_s=np.round(span,3).tolist(), native_aerial_orthophoto=False,
                           reported_speed_knots=float(nearest[5]), reported_heading_deg=bearing,
                           valid_nominal_optical_fov=ortho.covers(Point(local)),
                           scene_cloud_percent=item['properties']['eo:cloud_cover'],
                           chip_sample_count=len(checks)))
        if result[-1]['valid_nominal_optical_fov']:
            try:
                values,cog = cog_samples(item['assets']['scl']['href'],item,'scl',checks)
                result[-1]['scl_cog']=cog
                result[-1]['scl_values_on_software_nominal_hull']=dict(Counter(map(str,values)))
                if sum(value==6 for value in values) >= 30:
                    # Test one registered spectrum band against identical off-hull strips.
                    axial = np.arange(-155, -4, 10)
                    on = [to_lonlat(*(chain*p+cross*q)) for p in axial for q in (-8,2,12)]
                    flanks = [to_lonlat(*(chain*p+cross*q)) for p in axial for q in (-60,-45,45,60)]
                    values, science = cog_samples(item['assets']['red']['href'],item,'red',on+flanks)
                    roi, reference = np.asarray(values[:len(on)]),np.asarray(values[len(on):])
                    result[-1]['red_science_cog']=science
                    result[-1]['red_core_vs_fixed_side_strips'] = dict(
                        samples=[len(roi),len(reference)],
                        max_dn=[int(roi.max()),int(reference.max())],
                        median_dn=[float(np.median(roi)),float(np.median(reference))],
                        core_above_flank_95_percentile=int((roi>np.percentile(reference,95)).sum()))
            except (ValueError,IndexError,KeyError) as e:
                result[-1]['optical_optional_pixel_read_error']=str(e)
    return dict(catalogue_query=params, catalogue=source, official_stac_count=len(items['features']),same_morning=result)


def run(cache):
    helper=runpy.run_path(str(PUBLIC/'oulu_eb0c_ais_berth_reference'/'probe.py'))
    ab,static_times,pos,arrival,calls,archive=local_static_and_positions(cache,helper)
    t0,t1=map(helper['epoch'],helper['SITE_WINDOWS']['OR'])
    t=(t0+t1)/2
    dt=pos[1]/1000-t
    near=pos[dt.abs()<=1800]
    heading,=near[11].unique()
    positions,bracketing=brackets(pos,t)
    rough_file=PUBLIC/'oulu_eb0c_berth_native_windows'/'prelock_refined.json'
    rough_json=rough_file.read_bytes()
    rough=json.loads(rough_json)['quays']['OR102']
    detailed=SHORE.read_bytes()
    proof=json.loads(detailed)
    feature=proof['berth_references']['OR102']
    fine=dict(position_lonlat_deg=feature['representative_lat_lon'][::-1],
              indicated_quay_axis_deg=feature['along_quay_deg'],water_bearing_deg=feature['water_normal_deg'])
    rows=[envelope(positions,ab,heading,row) for row in (rough,fine)]
    with ThreadPoolExecutor(2) as pool:
        o=pool.submit(optical,pos,helper,arrival,ab)
        ortho=pool.submit(orthography)
        optics, aerial=o.result(),ortho.result()
    return dict(archive_day_dynamic_count=len(pos), author_static_report_count=len(static_times),
                reported_dimensions_bow_stern_port_starboard_m=list(ab),
                newest_prior_static_clock_delta_seconds=round(max(static_times[static_times<t])-t,3),
                first_later_static_clock_delta_seconds=round(min(static_times[static_times>t])-t,3),
                nearby_position_count=len(near), nearby_posacc_true_count=int(near[9].sum()),
                nearby_navigational_state_counts=dict(Counter(map(str,near[7]))),
                nearby_sog_values_kn=sorted(set(near[5])),nearby_cog_values_deg=sorted(set(near[6])),
                nearby_true_heading_values_deg=sorted(set(near[11])),
                actual_window_middle_bracket_seconds=np.round(bracketing,3).tolist(),
                static_length_m=ab[0]+ab[1],static_beam_m=ab[2]+ab[3],
                corrected_rough_quay=rows[0], detailed_quay=rows[1],
                detailed_quay_heading_1_degree_sensitivity=[envelope(positions,ab,heading,fine,delta) for delta in (-1,1)],
                detailed_quay_registered_check_buffer_m=25,
                portnet_proof=calls, archive_crc_proof=archive,
                quay_metadata_sha256=[sha256(rough_json).hexdigest(),sha256(detailed).hexdigest()],
                official_local_orthophoto_availability=aerial, optical_catalogue=optics,
                detected_boat_hulls=0, ground_truth_positive_area_km2=0,
                ais_static_geometry_only=True, waveforms_reprocessed=False)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('ordinary_daily_cache',type=Path)
    p.add_argument('receipt',type=Path)
    args=p.parse_args()
    args.receipt.write_text(json.dumps(run(args.ordinary_daily_cache),indent=2,allow_nan=False)+'\n',encoding='utf-8')
