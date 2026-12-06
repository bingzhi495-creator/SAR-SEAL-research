"""Check independent public optics and vessel weather timestamp data for two measured passes."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
import struct
from urllib.parse import urlsplit

import numpy as np
import requests
from pyproj import Geod
import shapely

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
meta = runpy.run_path(str(ROOT/'deepowt_native_iw_admission'/'probe.py'))
screen = runpy.run_path(str(ROOT/'non_sar_catalogue_coastal_screen'/'screen.py'))
CASES = {'3244': '2021-12-14', 'CAB1': '2020-12-27'}
MODES=('VNP03DNB','VJ103DNB')
FIELDS={'time':'>f8','HR':'>f4','lat':'>f4','lon':'>f4','PT':'>i4'}
PREFIX='https://thredds.rda.ucar.edu/thredds/dodsC/files/d548003/'
NIGHT='https://eogdata.mines.edu/wwwdata/viirs_products/vbd-pub/v23/global-saa/fnl/'
EPOCH=datetime(1662,10,15,12,tzinfo=timezone.utc).timestamp()
PT_SHIP=5
GEOD=Geod(ellps='WGS84')


def utc(x):
    return datetime.strptime(x,'%Y%m%dT%H%M%S').replace(tzinfo=timezone.utc)


def clock_gap(first,last,start,stop):
    return max((first-stop).total_seconds(),(start-last).total_seconds(),0)


def area_km2(geom):
    def area(g):
        if g.geom_type=='Polygon':
            return abs(GEOD.geometry_area_perimeter(shapely.geometry.polygon.orient(g,sign=1))[0])/1e6
        if hasattr(g,'geoms'):
            return sum(area(z) for z in g.geoms)
        return 0.0
    return round(area(geom),5)


def optical(mode, parent, first,last,day):
    found={}
    best=[]
    for name,span in [('fixed180',(first-timedelta(seconds=180),last+timedelta(seconds=180))),
                      ('whole_day',(day,day+timedelta(days=1)))]:
        ask=dict(short_name=mode,page_size=60,bounding_box=','.join(map(str,parent.bounds)),
                 temporal=','.join(x.isoformat().replace('+00:00','Z') for x in span))
        raw,receipt=meta['public'](screen['CMR'],512_000,params=ask)
        rows=json.loads(raw)['feed']['entry']
        assert len(rows)<60
        hits=[]; unclear=0
        for line in rows:
            frame=screen['cmr_polygons'](line)
            if frame.is_empty or not line.get('time_end') or not line.get('time_start'):
                unclear+=1
                continue
            if not frame.intersects(parent):
                continue
            start,stop=(datetime.fromisoformat(line[x].replace('Z','+00:00')) for x in ('time_start','time_end'))
            gap=clock_gap(first,last,start,stop)
            hits.append(dict(item=line['id'],start=start.isoformat(),end=stop.isoformat(),gap_s=round(gap,4),
                             parent_intersection_km2=area_km2(frame.intersection(parent))))
        found[name]=dict(query=ask,receipt=receipt,returned=len(rows),unknown_geolocation_or_clock=unclear,
                         intersects=sorted(hits,key=lambda x:(x['gap_s'],x['item'])))
    return found


def eog(satellite, day):
    name=day.strftime('%Y%m%d')
    url=NIGHT+f'VBD_{satellite}_d{name}_global-saa_noaa_ops_v23.csv'
    with requests.get(url,auth=lambda request:request,allow_redirects=False,stream=True,timeout=(8,14)) as result:
        dest=urlsplit(result.headers.get('Location','')); code=result.status_code
        like=result.headers.get('Content-Type','')
        return dict(url=url,http=code,destination_host=dest.netloc or None,content_type=like,
                    records_retrieved=False,login_redirect=code in (301,302,303,307,308) and dest.netloc=='eogauth.mines.edu')


def binary_dtype(base):
    dds,dproof=meta['public'](base+'.dds',16_000)
    sizes={var:int(v) for var,v in re.findall(rb'\s(\w+)\[obs = (\d+)\];',dds)}
    dims={sizes[name.encode()] for name in FIELDS}
    count,=dims
    return count,dproof


def daily(day,parent,first,last):
    base=f'{PREFIX}netcdf_r3.0.2_{day.year}/IMMA1_R3.0.2_{day.date().isoformat()}.nc'
    count,dds=binary_dtype(base)
    query=','.join(f'{name}[0:1:{count-1}]' for name in FIELDS)
    raw,receipt=meta['public'](base+'.dods?'+query,5*1024**2)
    header,sep,bin_body=raw.partition(b'\nData:\n')
    assert sep
    fields={}; offset=0
    for n,f in FIELDS.items():
        assert f'{n}[obs = {count}];'.encode() in header
        assert struct.unpack_from('>II',bin_body,offset)==(count,count)
        fields[n]=np.frombuffer(bin_body,dtype=f,count=count,offset=offset+8)
        offset+=8+count*np.dtype(f).itemsize
    assert offset==len(bin_body)
    times=fields['time'].astype(float)*86400+EPOCH
    h=fields['HR'].astype(float)
    lat=fields['lat'].astype(float)
    lon=(fields['lon'].astype(float)+180)%360-180
    valid=(np.isfinite(times)&np.isfinite(h)&(h>=0)&(h<24)&(abs(times-day.timestamp()-h*3600)<=1)&
           np.isfinite(lon)&np.isfinite(lat)&(abs(lat)<=90))
    x,y,u,v=parent.bounds
    bbox=valid&(lon>=x)&(lon<=u)&(lat>=y)&(lat<=v)
    inside=np.zeros(count,dtype=bool)
    inside[bbox]=shapely.intersects_xy(parent,lon[bbox],lat[bbox])
    gap=np.maximum.reduce([first.timestamp()-times,times-last.timestamp(),np.zeros(count)])
    def summarize(mask):
        items=Counter(map(int,fields['PT'][mask]))
        return dict(rows=int(mask.sum()),strict_ship_PT5=items[PT_SHIP],by_platform=items)
    out={f'{w}s':summarize(inside&(gap<=w)) for w in (0,180,1800)}
    distances=gap[inside&(fields['PT']==PT_SHIP)]
    gates={w:dict(classes=summarize(inside&(gap<=w))) for w in (0,180,1800)}
    return dict(day_file=base,dds_receipt=dds,day_receipt=receipt,total_rows=count,
                valid_time_and_position_rows=int(valid.sum()),bbox_full_day=int(bbox.sum()),
                nominal_raw_area_full_day=summarize(inside),inside_and_fixed_time=out,
                nearest_explicit_ship_PT5_from_original_interval_s=(None if not len(distances) else round(float(distances.min()),4)),
                declarations_each_visible_row_has_time_and_h_agreement=True,
                full_vector_check=True)


def run(cache):
    historical=meta['registry'](cache)
    identified={name.rsplit('_',1)[-1]:(name,poly) for name,poly in historical.items() if name.rsplit('_',1)[-1] in CASES}
    assert set(identified)==set(CASES)
    matrix={}; queries={}
    with ThreadPoolExecutor(9) as pool:
        for case,(name,poly) in identified.items():
            _,a,b=meta['parse'](name)
            start,end=utc(a),utc(b)
            day=datetime.fromisoformat(CASES[case]+'T00:00:00+00:00')
            matrix[case]=dict(raw_product=name,nominal_parent_geometry_sha256=sha256(poly.wkb).hexdigest(),
                         fixed_acquisition_utc=[start.isoformat(),end.isoformat()])
            queries[case]=(pool.submit(daily,day,poly,start,end),
                           {v:pool.submit(optical,v,poly,start,end,day) for v in MODES},
                           {v:pool.submit(eog,v,day) for v in ('npp','j01')})
        for case,(ship,opt,vbd) in queries.items():
            matrix[case].update(icoads=ship.result(),dnb_geolocation={k:f.result() for k,f in opt.items()},
                               final_nightly_ship_lights_endpoint={k:f.result() for k,f in vbd.items()})
    return dict(scenes=matrix,protocol_sha256=sha256((HERE/'PROTOCOL_ZH.md').read_bytes()).hexdigest(),
                civil_ship_positions_assigned=0,optical_pixels_read=False,raw_waveforms_read=False,
                entered_measured_grid_recalculation=False,identities_or_tracks_persisted=False,formal_scored=False)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('ordinary_public_catalogue_cache',type=Path)
    a=p.parse_args()
    evidence=run(a.ordinary_public_catalogue_cache)
    (HERE/'receipt.json').write_text(json.dumps(evidence,sort_keys=True,indent=2)+'\n',encoding='utf-8')
    for case, row in evidence['scenes'].items():
        print(case, row['icoads']['inside_and_fixed_time'], {k: {a:(d['returned'],len(d['intersects'])) for a,d in x.items()}
              for k,x in row['dnb_geolocation'].items()},flush=True)
