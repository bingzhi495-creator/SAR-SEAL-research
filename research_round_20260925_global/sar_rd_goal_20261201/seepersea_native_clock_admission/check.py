"""Match authorized, public SeePerSea navigation samples to IW Level-0 footprints."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
import runpy

from shapely.geometry import MultiPoint, Point, shape


HERE = Path(__file__).resolve().parent
PUBLIC = runpy.run_path(str(HERE.parent / 'deepowt_native_iw_admission' / 'probe.py'))
CMR_GEOMETRY = runpy.run_path(str(HERE.parent / 'non_sar_catalogue_coastal_screen' / 'screen.py'))
CDSE = 'https://catalogue.dataspace.copernicus.eu/odata/v1/Products'
ASF = 'https://cmr.earthdata.nasa.gov/search/granules.json'
DOWNLOAD = 'https://drive.usercontent.google.com/download'
SITE = 'https://raw.githubusercontent.com/dartmouthrobotics/SeePerSea/master/README.md'
SAMPLES = {
    'barbados_coastal': ('1SMQKxEG7uuSIOHPzkgj4__RUebuvNyWH','1ihVmkj9ycLVyPQtJ5FwqqIo_M0STJU1Z'),
    'sunapee_lake_control': ('179nN37uMDsT3dfmgJSYAxzrqkQ2v-wHn','1gPKPyR4J-MbQVarpURVw7PC1P_x-XaWD'),
}
CAMERA_LABELS = {
    'barbados_coastal': {0:'1-qjHF1FGIeJCvIG4PoA1hTJpVVWVho02',2:'10kuNodcrgHER4ShIsqrKT4KTgxAOG588',
                        4:'1IW_gFOCSGM_-fdbtZLDWOvH_DOwjWVyW'},
    'sunapee_lake_control': {0:'1_oEViPtjHvSXoi_Ggup-2-YQs7skgjHQ',2:'1RiwdkvGxu3Ygcl5iOl15lJx0mHuIMqVp',
                            4:'1v6zyhpJ53f1eufbeIbkLcNq_K5LrKTiY'},
}


def utc(v):
    return datetime.fromtimestamp(v,tz=timezone.utc)


def iso(v):
    return v.isoformat().replace('+00:00','Z')


def instant(v):
    return datetime.fromisoformat(v.replace('Z','+00:00'))


def item(uid):
    body, proof = PUBLIC['public'](DOWNLOAD,24_000,params={'id':uid,'export':'download'})
    return body.decode('utf-8-sig'), dict(proof,public_item=uid)


def sample(ids):
    gps, gp = item(ids[0])
    stamps, ts = item(ids[1])
    navigation = csv.DictReader(StringIO(gps))
    assert navigation.fieldnames == ['timestamp','latitude','longitude']
    rows = [(float(r['timestamp']),float(r['longitude']),float(r['latitude'])) for r in navigation]
    frames = [(int(i),float(t)) for i,t in csv.reader(StringIO(stamps))]
    clock = [t for _,t in frames]
    assert len(rows)>1 and len(frames)>1 and [i for i,_ in frames] == list(range(len(frames)))
    assert all(clock[i]>clock[i-1] for i in range(1,len(clock)))
    assert all(-180<=x<=180 and -90<=y<=90 for _,x,y in rows)
    gps_time = [t for t,_,_ in rows]
    assert all(gps_time[i]>gps_time[i-1] for i in range(1,len(gps_time)))
    assert max(gps_time)<86400<min(clock)
    geo = [Point(x,y) for _,x,y in rows]
    first,last=utc(clock[0]),utc(clock[-1])
    assert first.date()==last.date()
    return dict(gps_receipt=gp,frame_clock_receipt=ts, gps_rows=len(rows),frame_rows=len(frames),
                first_frame_utc=iso(first),last_frame_utc=iso(last),frame_seconds=round(clock[-1]-clock[0],6),
                first_gps_relative_seconds=gps_time[0],last_gps_relative_seconds=gps_time[-1],
                navigation_clock_absolute=False,unique_gps_positions=len({p.wkb for p in geo})), geo, first,last


def labels(ids):
    frames={}
    for frame,uid in ids.items():
        body,proof=item(uid)
        data=json.loads(body)
        assert data['imageData'] is None and Path(data['imagePath']).stem==f'{frame:06}'
        frames[frame]=dict(transport=proof,classes=Counter(s['label'] for s in data['shapes']))
    return frames


def catalogue(name,bounds,lo,hi):
    if name=='ASF':
        args={'collection_concept_id':'C1214470561-ASF','temporal':iso(lo)+','+iso(hi),
              'bounding_box':','.join(map(str,bounds.bounds)),'page_size':68}
        b, proof=PUBLIC['public'](ASF,350_000,params=args)
        raw=json.loads(b)['feed']['entry']
        assert len(raw)<68
        rows=[(x['title'].removesuffix('-RAW'),x['time_start'],x['time_end'],CMR_GEOMETRY['cmr_polygons'](x))
              for x in raw if '_IW_RAW_' in x['title'] and x['title'].endswith('-RAW')]
    else:
        short=(f"Collection/Name eq 'SENTINEL-1' and contains(Name,'_IW_RAW') and "
               f'ContentDate/Start ge {iso(lo)} and ContentDate/Start lt {iso(hi)} and '
               f"OData.CSC.Intersects(area=geography'SRID=4326;{bounds.wkt}')")
        args={'$filter':short,'$select':'Name,ContentDate,GeoFootprint','$top':68,'$count':'true'}
        b, proof=PUBLIC['public'](CDSE,350_000,params=args)
        data=json.loads(b); raw=data['value']
        assert data['@odata.count']==len(raw) and not data.get('@odata.nextLink')
        rows=[(x['Name'].removesuffix('.SAFE'),x['ContentDate']['Start'],x['ContentDate']['End'],shape(x['GeoFootprint']))
              for x in raw]
    return rows,dict(proof,returned_count=len(raw),iw_count=len(rows))


def distance(t0,t1,ref0,ref1):
    return max(0.,(ref0-t1).total_seconds(),(t0-ref1).total_seconds())


def nearby(rows,geo,first,last):
    result=[]
    for name,t0,t1,area in rows:
        n=sum(area.covers(p) for p in geo)
        if n:
            result.append(dict(product=name, raw_start_utc=t0, raw_end_utc=t1,covered_gps_rows=n,
                               offset_seconds=round(distance(instant(t0),instant(t1),first,last),6)))
    return sorted(result,key=lambda x:(x['offset_seconds'],x['product']))


def assess_site(ids, parent_rows):
    receipt,geo,t0,t1=sample(ids)
    search=MultiPoint(geo).envelope.buffer(.05).envelope
    day=t0.replace(hour=0,minute=0,second=0,microsecond=0)
    intervals={'ten_minutes':(t0-timedelta(minutes=10),t1+timedelta(minutes=10)),
               'same_utc_day':(day,day+timedelta(days=1)),
               'thirteen_days':(day-timedelta(days=6),day+timedelta(days=7))}
    with ThreadPoolExecutor(6) as pool:
        queries={(s,k):pool.submit(catalogue,s,search,*t) for k,t in intervals.items() for s in ('ASF','CDSE')}
        results={}
        for (source,window), job in queries.items():
            rows,proof=job.result(); candidates=nearby(rows,geo,t0,t1)
            results.setdefault(window,{})[source]=dict(catalogue=proof,candidates_covering_any_public_gps=candidates,
                                                       exact_time_and_navigation_matches=sum(x['offset_seconds']==0 for x in candidates))
    candidates=nearby(parent_rows,geo,t0,t1)
    return dict(receipt,official=results,verified_anonymous_parent_inventory=len(parent_rows),
                verified_anonymous_spatial_matches=candidates,
                verified_anonymous_strict_matches=sum(x['offset_seconds']==0 for x in candidates))


def public_inventory(cache):
    def stamp(t):
        return iso(datetime.strptime(t,'%Y%m%dT%H%M%S').replace(tzinfo=timezone.utc))
    rows=[]
    for name,footprint in PUBLIC['registry'](cache).items():
        _,first,last=PUBLIC['parse'](name)
        rows.append((name,stamp(first),stamp(last),footprint))
    return rows


def run(cache):
    readme,paper=PUBLIC['public'](SITE,24_000)
    names=sorted(set(re.findall(r'_(?:busan|barbados)-(\d{8})\d*-[0-9]+_',readme.decode('utf-8'))))
    rows=public_inventory(cache)
    assert len(rows)==145
    with ThreadPoolExecutor(4) as pool:
        jobs={label:pool.submit(assess_site,sample_ids,rows) for label,sample_ids in SAMPLES.items()}
        observations={label:pool.submit(labels,ids) for label,ids in CAMERA_LABELS.items()}
        samples={label:job.result() for label,job in jobs.items()}
        optical={label:job.result() for label,job in observations.items()}
    return dict(samples=samples,verified_small_camera_label_probes=optical,
                source_readme=paper,source_catalogue_maritime_dates=names,
                saved_reference_coordinates=False,raw_waveform_bytes=0,raw_imaging_and_point_cloud_bytes=0,
                independent_scoring=False, protocol_sha256=sha256((HERE/'PROTOCOL_ZH.md').read_bytes()).hexdigest())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ordinary_catalogue_cache',type=Path)
    args=parser.parse_args()
    output=run(args.ordinary_catalogue_cache)
    (HERE/'receipt.json').write_text(json.dumps(output,indent=2,sort_keys=True)+'\n',encoding='utf-8')

