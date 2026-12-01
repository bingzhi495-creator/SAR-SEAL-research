"""Project October's measured VV power and paired VV GRD over a predefined civil sea domain."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
from shapely import make_valid
from shapely.geometry import shape
from shapely.ops import unary_union
import tifffile

from geometry import CACHE,DATA,EPOCH,GPS_AT_REF,HERE,REFS,ROOT,PublicSession,bind_orbit,geo,iso,read_orbit,write_atomic
sys.path.insert(0,str(ROOT/'static_land_transfer'))
from transfer import centres
sys.path.insert(0,str(ROOT/'rd_power_land'))
from project import project
sys.path.insert(0,str(ROOT/'tools_local'))
from pyproj import Transformer

INVENTORY=DATA/'independent_pass_inventory/catalog_cache'


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def publish(filename,value):
    write_atomic(HERE/filename,(json.dumps(value,indent=2,allow_nan=False)+'\n').encode())


@lru_cache(maxsize=1)
def roster():
    rec,=read(INVENTORY/'vliz.json')['features']
    assert int(rec['properties']['mrgid'])==5674
    dk=make_valid(shape(rec['geometry']))
    ocean=unary_union([make_valid(shape(f['geometry'])).intersection(dk) for f in read(INVENTORY/'ocean.json')['features']])
    features=read(REFS/'matched_bursts.geojson')['features']
    sizes=[f['properties']['pulse_count'] for f in features if f['properties']['swath']=='IW3']
    typical=max(set(sizes),key=sizes.count)
    groups={}
    for f in features:
        meta=f['properties']
        if meta['swath']=='IW3' and meta['pulse_count']==typical and shape(f['geometry']).intersection(ocean).area>0:
            groups[meta['index']]=f
    return groups,ocean


@lru_cache(maxsize=4)
def header(url):
    name=url.split('/')[-3]
    cached=CACHE/'grd_overview'/name/'header.bin'
    cached.parent.mkdir(parents=True,exist_ok=True)
    if not cached.is_file():
        write_atomic(cached,byte_range(url,0,1048576))
    with tifffile.TiffFile(BytesIO(cached.read_bytes())) as t:
        p=t.pages[2]; original=t.pages[0]
        assert abs(p.shape[0]*4-original.shape[0])<4 and abs(p.shape[1]*4-original.shape[1])<4
        assert int(p.compression)==8 and int(p.predictor)==1 and t.byteorder=='<' and p.dtype==np.dtype('uint16')
        return p.shape,p.tilelength,p.tilewidth,p.dataoffsets,p.databytecounts


def byte_range(url,start,size):
    end=start+size-1
    for attempt in range(4):
        try:
            with PublicSession() as session:
                session.trust_env=bool(attempt%2)
                r=session.get(url,headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'},timeout=(10,40));r.raise_for_status()
                if r.status_code!=206 or not r.headers['Content-Range'].startswith(f'bytes {start}-{end}/') or len(r.content)!=size:
                    raise ValueError('Incomplete historical COG byte range')
                return r.content
        except (OSError,ValueError):
            if attempt==3:raise


def annotations():
    import xml.etree.ElementTree as ET
    result=[];records=[]
    parents=sorted(REFS.glob('S1A_IW_GRDH_1SDV_*_056269_06E3F0_*'))
    assert len(parents)==3
    for parent in parents:
        folder=CACHE/'official_xml'/parent.name;folder.mkdir(parents=True,exist_ok=True)
        for local,member in [('annotation_vv.xml','annotation/iw-vv.xml'),('manifest.safe','manifest.safe')]:
            target=folder/local;proof=folder/(local+'.integrity.json')
            url='https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2024/10/26/IW/DV/'+parent.name+'/'+member
            if not proof.is_file():
                with PublicSession() as s:
                    s.trust_env=False
                    res=s.head(url,timeout=(10,40));res.raise_for_status();size=int(res.headers['Content-Length']);etag=res.headers['ETag'].strip('"')
                with ThreadPoolExecutor(3) as pool:
                    contents=b''.join(pool.map(lambda off:byte_range(url,off,min(262144,size-off)),range(0,size,262144)))
                assert len(contents)==size
                if '-' not in etag:assert hashlib.md5(contents).hexdigest()==etag
                ET.fromstring(contents)
                write_atomic(target,contents)
                write_atomic(proof,json.dumps(dict(size=size,etag=etag,sha256=hashlib.sha256(contents).hexdigest())).encode())
            rec=read(proof);data=target.read_bytes()
            assert len(data)==rec['size'] and hashlib.sha256(data).hexdigest()==rec['sha256']
            doc=ET.fromstring(data)
            if local=='annotation_vv.xml':
                assert doc.findtext('adsHeader/polarisation')=='VV' and doc.findtext('adsHeader/absoluteOrbitNumber')=='56269'
                result.append(target)
            records.append(dict(product=parent.name,member=member,**rec))
    publish('product_xml.json',{'sources':records})
    return result


@lru_cache(maxsize=32)
def tile(url,i,j):
    import zlib
    shape_,h,w,offsets,counts=header(url)
    key=i*((shape_[1]+w-1)//w)+j
    start,size=int(offsets[key]),int(counts[key]);end=start+size-1
    folder=CACHE/'grd_overview'/url.split('/')[-3];folder.mkdir(parents=True,exist_ok=True)
    path=folder/f'{start}_{size}.bin'
    if not path.is_file():
        data=byte_range(url,start,size)
        if len(zlib.decompress(data))!=h*w*2:raise ValueError('Unexpected overview tile size')
        write_atomic(path,data)
    return np.frombuffer(zlib.decompress(path.read_bytes()),dtype='<u2').reshape(h,w)


def samples(url,rows,cols):
    _,h,w,_,_=header(url);rr,cc=rows//4,cols//4
    result=np.zeros((len(rr),len(cc)),dtype=np.uint16)
    keys=[(i,j) for i in np.unique(rr//h) for j in np.unique(cc//w)]
    with ThreadPoolExecutor(4) as ex:
        for (i,j),a in zip(keys,ex.map(lambda pair:tile(url,*pair),keys)):
            y=rr//h==i;x=cc//w==j
            result[np.ix_(y,x)]=a[np.ix_(rr[y]%h,cc[x]%w)]
    return result.astype(float)**2


def intensity(url,rows,cols):
    # GRD overview centers are at native 4*k + 1.5; the geometry builder supplies the same offset.
    r,c=4*(rows//4),4*(cols//4);u=((rows-r)/4)[:,None];v=((cols-c)/4)[None,:]
    top=(1-v)*samples(url,r,c)+v*samples(url,r,c+4)
    bottom=(1-v)*samples(url,r+4,c)+v*samples(url,r+4,c+4)
    return (1-u)*top+u*bottom


def run(group,power_file,timing_file):
    groups,ocean=roster()
    if group not in groups:raise ValueError('Burst outside the registered independent study')
    feature=groups[group];poly=shape(feature['geometry']); meta=feature['properties']
    packets=read(timing_file); times=np.array([r['coarse_time']+r['fine_time']-GPS_AT_REF for r in packets])
    assert len(times)==meta['pulse_count'] and abs(times[0]-(iso(meta['raw_start'])-EPOCH).total_seconds())<.001
    assert abs(times[-1]-(iso(meta['raw_end'])-EPOCH).total_seconds())<.001 and np.all(np.diff(times)>0)
    spin=packets[0]; pri=spin['pri'];starts=np.arange(0,len(times)-63,16)
    clk=dict(centres_s=(times[starts]+times[starts+63])/2,pri_s=pri,rank_swst_s=pri*spin['rank']+spin['swst'])
    power=np.load(power_file,mmap_mode='r',allow_pickle=False)
    assert power.shape[:2]==(len(starts),64) and np.issubdtype(power.dtype,np.floating)
    orbit=read_orbit(CACHE/bind_orbit())
    convert=Transformer.from_crs(4978,3035,always_xy=True)
    area=poly.intersection(ocean);out=CACHE/str(group);out.mkdir(parents=True,exist_ok=True)
    parts=[]
    for xml in annotations():
        name=xml.parent.name
        url='https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2024/10/26/IW/DV/'+name+'/measurement/iw-vv.tiff'
        data=centres(xml,poly,area,12,measurement_url=url,intensity_reader=intensity)
        if data is None:continue
        valid,xyz,focus,_=data
        if not valid.any():continue
        params=geo(packets,xml,xml.parent/'manifest.safe')
        assert power.shape[-1]==spin['samples_per_line']-round(params['fs']*spin['tx_pulse_length'])+1
        field,support=project(power,{'xyz':xyz},clk,params,return_support=True,orbit=orbit)
        keep=support>0
        if not keep.any():continue
        mask=np.zeros_like(valid);mask[valid]=keep
        rd=np.full(mask.shape,np.nan);rd[mask]=field[0,keep];focus[~mask]=np.nan
        center=xyz[:,keep].mean(axis=0);xy=np.stack(convert.transform(*center.T)[:2],axis=1)
        suffix=name[-4:];np.savez(out/('sea_'+suffix+'.npz'),mask=mask,power=rd,reference=focus,xy=xy)
        parts.append(dict(suffix=suffix,valid_sea_cells=int(mask.sum()),in_all_windows=int(np.count_nonzero(support==len(starts))),
                          cells_without_range_support=int(np.count_nonzero(~keep))))
    publish(f'grid_{group}.json',dict(group=group,polarization='VV',projection_epsg=3035,used_broadcast=False,windows=len(starts),parts=parts))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('group',type=int);p.add_argument('power',type=Path);p.add_argument('timing',type=Path)
    a=p.parse_args();run(a.group,a.power,a.timing)
