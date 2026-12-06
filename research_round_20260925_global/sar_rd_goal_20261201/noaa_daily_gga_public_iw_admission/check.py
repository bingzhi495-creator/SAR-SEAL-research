"""Join public OMAO UTC-second GNSS to exact public IW mother catalogue entries."""

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy

from pyproj import Geod
import requests
from shapely.geometry import Point
from shapely.ops import nearest_points


HERE=Path(__file__).resolve().parent
COMMON=runpy.run_path(str(HERE.parent/'seepersea_native_clock_admission'/'check.py'))
BASE='https://www.ncei.noaa.gov/data/oceans/omao/DAILY/'
MARINE={
    'savannah': dict(date='2024-10-03', sensor='NF/2024/10/03/20241003T000000Z_GNSS-6445-1742-%24GPGGA.RAW.log',
                     names=('F81F','6F0B'), window=('23:29:51','23:31:05'), location=(-81,31.9)),
    'houston': dict(date='2025-01-02',sensor='PI/2025/01/02/20250102T000000Z_GNSS-64453022-%24GPGGA.RAW.log',
                   names=('056F',), window=('00:18:40','00:19:30'), location=(-94.8,29.6)),
}
GEOD=Geod(ellps='WGS84')
LINE_TIME=re.compile(r'^([0-9-]{10}T[0-9:.]+Z),[^$]+\$([A-Z]+GGA,[^\r\n]*?)\*([0-9A-F]{2})$')


class BoundedSensor:
    def __init__(self,path):
        self.url=BASE+path
        self.etag=None
        self.reads=[]
        self.received=0
        self.total=None
        self.read(0,8191)

    def read(self,first,last):
        size=last-first+1
        assert size>0 and self.received+size<=2_000_000
        headers={'Range':f'bytes={first}-{last}','Accept-Encoding':'identity'}
        if self.etag:
            headers['If-Match']=self.etag
        for attempt in range(3):
            try:
                with requests.get(self.url,params={'r':first},timeout=(8,14),auth=lambda r:r,stream=True,headers=headers) as response:
                    total=response.headers.get('Content-Range','').split('/')[-1]
                    tag=response.headers.get('ETag')
                    if response.status_code!=206 or not re.fullmatch(r'\d+',total) or not tag:
                        raise OSError(f'Unverified NOAA delivery status {response.status_code}')
                    assert response.headers['Content-Range']==f'bytes {first}-{last}/{total}'
                    assert self.etag in (None,tag) and self.total in (None,int(total))
                    self.etag=tag
                    self.total=int(total)
                    data=response.raw.read(size+1,decode_content=False)
                break
            except requests.RequestException as error:
                if attempt==2:
                    raise OSError(f'NOAA file transport: {type(error).__name__}') from None
        assert len(data)==size
        self.received+=size
        self.reads.append(dict(start=first,end=last,status=206,bytes=size,sha256=sha256(data).hexdigest()))
        return data

    def records(self,first,last):
        lines=self.read(first,last).decode('ascii',errors='replace').splitlines()[1:-1]
        rows=[]
        for line in lines:
            match=LINE_TIME.fullmatch(line)
            if match:
                stamp=COMMON['instant'](re.sub(r'(\.\d{6})\d+Z$',r'\1Z',match[1])); fields=match[2].split(',')
                rows.append((stamp,verified_fix(stamp,fields,match[2],match[3])))
        return rows

    def around(self,first,last):
        # Approximate byte-to-time scheduling, then require both time endpoints in the same real read.
        offset=first.hour*3600+first.minute*60+first.second
        center=round(self.total*offset/86400)
        for width in (32_768,131_072,524_288):
            rows=self.records(max(0,center-width),min(self.total-1,center+width))
            if len(rows)>1 and rows[0][0]<=first<=last<=rows[-1][0]:
                assert all(rows[i][0]>=rows[i-1][0] for i in range(1,len(rows)))
                return [(t,p) for t,p in rows if first<=t<=last]
        raise RuntimeError('Could not bracket the requested UTC window')


def convert(note,hemi,width):
    result=float(note[:width])+float(note[width:])/60
    return -result if hemi in ('W','S') else result


def verified_fix(stamp,fields,payload,code):
    checksum=0
    for c in payload:
        checksum ^= ord(c)
    if checksum!=int(code,16) or fields[6] in ('','0') or not fields[2] or not fields[4]:
        return None
    value=fields[1]
    instrument=(int(value[:2])*3600+int(value[2:4])*60+float(value[4:]))
    host=stamp.hour*3600+stamp.minute*60+stamp.second+stamp.microsecond/1e6
    clock=min(abs(host-instrument),86400-abs(host-instrument))
    if clock>2 or fields[3] not in ('N','S') or fields[5] not in ('E','W'):
        return None
    return Point(convert(fields[4],fields[5],3),convert(fields[2],fields[3],2))


def asf(metadata):
    date=metadata['date']
    first,last=(date+'T'+t+'Z' for t in metadata['window'])
    lon,lat=metadata['location']
    bounding_box=','.join(map(str,(lon-1.7,lat-1.5,lon+1.7,lat+1.5)))
    args=dict(collection_concept_id='C1214470561-ASF',temporal=first+','+last,bounding_box=bounding_box,page_size=40)
    raw,proof=COMMON['PUBLIC']['public'](COMMON['ASF'],140_000,params=args)
    items=json.loads(raw)['feed']['entry']
    assert len(items)<40
    rows={}
    for item in items:
        name=item['title'].removesuffix('-RAW')
        if '_IW_RAW_' in name and name[-4:] in metadata['names']:
            rows[name]=item
    assert len(rows)==len(metadata['names'])
    return rows,proof


def metrics(rows,geometry,first,last):
    strict=[(t,p) for t,p in rows if first<=t<=last]
    usable=[(t,p) for t,p in strict if p is not None]
    distances=[]
    for _,p in usable:
        a,b=nearest_points(geometry,p)
        distances.append(GEOD.inv(a.x,a.y,b.x,b.y)[2]/1000)
    return dict(rows=len(strict),valid_gnss_rows=len(usable),exact_mother_footprint_rows=sum(geometry.covers(p) for _,p in usable),
                minimum_footprint_distance_km=round(min(distances),3) if distances else None,
                first_valid_gnss_utc=COMMON['iso'](usable[0][0]) if usable else None,
                last_valid_gnss_utc=COMMON['iso'](usable[-1][0]) if usable else None)


def observe(metadata):
    matches,receipt=asf(metadata)
    products={}
    stream=BoundedSensor(metadata['sensor'])
    times=[(COMMON['instant'](m['time_start']),COMMON['instant'](m['time_end'])) for m in matches.values()]
    first=min(v[0] for v in times); last=max(v[1] for v in times)
    delay=timedelta(minutes=5)
    query=stream.around(first-delay-timedelta(seconds=3),last+timedelta(seconds=3))
    for name,item in matches.items():
        lo,hi=(COMMON['instant'](item[k]) for k in ('time_start','time_end'))
        geom=COMMON['CMR_GEOMETRY']['cmr_polygons'](item)
        products[name]=dict(catalogue_id=item['id'],raw_first=COMMON['iso'](lo),raw_last=COMMON['iso'](hi),
                            timed=metrics(query,geom,lo,hi),five_minute_earlier=metrics(query,geom,lo-delay,hi-delay))
    return dict(product_catalogue=receipt, products=products, nmea_path=stream.url,nmea_etag=stream.etag,
                nmea_file_bytes=stream.total,nmea_anonymous_bytes=stream.received, nmea_read_receipts=stream.reads,
                broader_window_total=len(query), broader_window_valid=sum(p is not None for _,p in query))


if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:
        jobs={name:pool.submit(observe,sites) for name,sites in MARINE.items()}
        results={name:future.result() for name,future in jobs.items()}
    out=dict(sites=results, raw_satellite_bytes=0, written_ship_positions=False, formal_score_evaluated=False,
             protocol_sha256=sha256((HERE/'PROTOCOL_ZH.md').read_bytes()).hexdigest())
    (HERE/'receipt.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n',encoding='utf-8')
