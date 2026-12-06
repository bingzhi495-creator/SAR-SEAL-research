"""Read author ZIP directories and bounded metadata to screen labelled chips for RFInject overlap."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from csv import DictReader
from datetime import datetime, timedelta
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
from struct import unpack, unpack_from
from xml.etree import ElementTree
import zlib

import requests


WANG = 'https://media.githubusercontent.com/media/CAESAR-Radi/SAR-Ship-Dataset/1eb317d0ae735190a018b2c38797b724aa7f8b0a/ship_dataset_v0.zip'
EARLE = 'https://zenodo.org/api/records/15571607/files/SEN2MS_Vessel_BBoxes.zip/content'
DSS = 'https://api.github.com/repos/liyiniiecas/A_Dual-polarimetric_SAR_Ship_Detection_Dataset/git/trees/b93c0ae86dbfcb7548cc3113a54cf11736c3ed77'
DSS_RAW = 'https://raw.githubusercontent.com/liyiniiecas/A_Dual-polarimetric_SAR_Ship_Detection_Dataset/b93c0ae86dbfcb7548cc3113a54cf11736c3ed77/'
DENSE = 'https://raw.githubusercontent.com/ZhangJunjie-Coding/DiFE-TransOBB/6974201669aa475802b808887d24564946583288/README.md'
S2 = re.compile(r'S2[ABC]_MSIL[12][AC]_(\d{8}T\d{6})_N[\d]{4}_R\d{3}_T[\dA-Z]{5}_\d{8}T\d{6}')
S1 = re.compile(r'S1[ABCD]_IW_(?:SLC_|GRD[HM])_\w{4}_\d{8}T\d{6}_\d{8}T\d{6}_\d{6}_[0-9A-F]{6}_[0-9A-F]{4}')
RD = re.compile(r's1[abcd]-iw-raw-s-[hv]{2}-(\d{8}t\d{6})-(\d{8}t\d{6})-(\d{6})-([a-f0-9]{6})\.zarr')


def fetch(url, cap, *, offset=None, size=None, params=None):
    headers = {'Accept-Encoding': 'identity'}
    if offset is not None:
        stop = offset + cap - 1
        headers['Range'] = f'bytes={offset}-{stop}'
    for proxy in (True, False, True):
        with requests.Session() as session:
            session.trust_env = proxy
            session.auth = lambda request: request
            try:
                with session.get(url, params=params, headers=headers, timeout=(6, 18), stream=True) as reply:
                    reply.raise_for_status()
                    if offset is not None and (reply.status_code != 206 or
                           reply.headers.get('Content-Range') != f'bytes {offset}-{stop}/{size}'):
                        raise ValueError('Public range does not match source extent')
                    data = reply.raw.read(cap + 1, decode_content=True)
                    if len(data) > cap or (offset is not None and len(data) != cap):
                        raise ValueError('Public read size disagrees with cap')
                    return data
            except requests.RequestException as error:
                failure = type(error).__name__
    raise ConnectionError(f'Public source access failed: {failure} {url}') from None


def archive_directory(url, size):
    tail = fetch(url, 98, offset=size-98, size=size)
    sig, disk, start_disk, n, total_n, width, start, comment = unpack('<4s4H2IH', tail[-22:])
    if (sig, disk, start_disk, comment) != (b'PK\x05\x06', 0, 0, 0) or n != total_n:
        raise ValueError('Expected a non-segmented ZIP archive')
    if n == 65535:
        extra = unpack_from('<4sQ2H2I4Q', tail)
        if extra[0] != b'PK\x06\x06' or extra[4:6] != (0, 0):
            raise ValueError('Unexpected ZIP64 archive layout')
        n, width, start = extra[7:10]
    if width > 11 << 20 or start + width > size:
        raise ValueError('Unexpected public ZIP directory extent')
    with ThreadPoolExecutor(max_workers=5) as pool:
        data = b''.join(pool.map(lambda a: fetch(url, min(1 << 20, start+width-a), offset=a, size=size),
                                 range(start, start+width, 1 << 20)))
    result = {}
    here = 0
    for _ in range(n):
        if data[here:here+4] != b'PK\x01\x02':
            raise ValueError('Corrupt ZIP directory range')
        crc, packed, plain = unpack_from('<3I', data, here+16)
        names, extra, note = unpack_from('<3H', data, here+28)
        offset = unpack_from('<I', data, here+42)[0]
        name = data[here+46:here+46+names].decode('utf8')
        result[name] = (offset, packed, plain, crc)
        here += 46 + names + extra + note
    if here != len(data) or len(result) != n:
        raise ValueError('Unexpected ZIP directory end or duplicate path')
    return result, {'publisher_url':url,'archive_bytes':size,'directory_bytes':width,'members':n,
                    'directory_sha256':sha256(data).hexdigest()}


def zip_member(directory, name, size, url):
    offset, packed, plain, crc = directory[name]
    if packed > 300_000 or plain > 300_000:
        raise ValueError('Metadata member exceeds cap')
    head = fetch(url, 30, offset=offset, size=size)
    a, b = unpack_from('<HH', head, 26)
    if head[:4] != b'PK\x03\x04' or fetch(url,a,offset=offset+30,size=size).decode() != name:
        raise ValueError('ZIP local header identity differs')
    data = fetch(url, packed, offset=offset+30+a+b, size=size)
    method = unpack_from('<H', head, 8)[0]
    if method not in (0,8):
        raise ValueError('Unexpected metadata compression')
    plain_data = zlib.decompress(data,-15) if method==8 else data
    if len(plain_data) != plain or zlib.crc32(plain_data) != crc:
        raise ValueError('Public member failed size or CRC')
    return plain_data, {'compressed_bytes':packed,'expanded_bytes':plain,'crc32':f'{crc:08x}'}


def date(value):
    return datetime.strptime(value,'%Y%m%d')


def wang(native):
    size = 426_990_175
    entries, receipt = archive_directory(WANG,size)
    files = defaultdict(set)
    for f in entries:
        path = f.rsplit('/',1)[-1]
        if path:
            base, ex = path.rsplit('.',1)
            files[base].add(ex)
    if any(x != {'jpg','txt'} for x in files.values()):
        raise ValueError('Expected JPG and label pairs only')
    labels = Counter()
    sentinel_dates = set()
    parseable_count = 0
    for key in files:
        group = 'sentinel_stem' if key.startswith('Sen_') else 'gao_stem' if key.startswith('Gao_') else 'opaque'
        labels[group]+=1
        if group == 'sentinel_stem':
            m = re.fullmatch(r'Sen_ship_[a-z]+_0(20\d{6})\d+',key)
            if m:
                sentinel_dates.add(date(m[1]))
                parseable_count += 1
    if len(sentinel_dates) < 20:
        raise ValueError('Date extraction does not cover enough of the author representation')
    chosen = next(f for f in entries if f.endswith('.txt') and f.rsplit('/',1)[-1].startswith('Sen_'))
    sample, member = zip_member(entries,chosen,size,WANG)
    tags = sorted({tag.decode() for tag in re.findall(rb'<(\w+)>',sample)})
    return receipt | {'chip_annotation_pairs':len(files),'chip_groups':dict(labels),'sample_annotation_only':member,
                      'sample_tags':tags,'parseable_sentinel_stem_pairs':parseable_count,
                      'parseable_distinct_date_codes':len(sentinel_dates),
                      'parseable_date_code_span':[min(sentinel_dates).date().isoformat(),max(sentinel_dates).date().isoformat()],
                      'same_date_code_as_clean_RFinject':len(sentinel_dates.intersection(t[0].replace(hour=0,minute=0,second=0) for t in native)),
                      'full_sentinel_1_parent_keys_in_paths':sum(bool(S1.search(f)) for f in entries)}


def earle(native):
    size = 565_141_487
    directory, receipt = archive_directory(EARLE,size)
    chosen = [name for name in directory if name.endswith('.csv')]
    if len(chosen) != 5:
        raise ValueError('Expected all five archive metadata tables')
    products = {}
    fields = {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = [pool.submit(zip_member,directory,key,size,EARLE) for key in chosen]
        for key, pending in zip(chosen,futures):
            data, source = pending.result()
            rows = list(DictReader(StringIO(data.decode('utf-8-sig'))))
            count = Counter(bool(S2.search(row['Picture_title'])) for row in rows)
            for row in rows:
                if match := S2.search(row['Picture_title']):
                    products[match[0]] = datetime.strptime(match[1],'%Y%m%dT%H%M%S')
            code = '/'.join(key.split('/')[1:3])
            fields[code] = source | {'rows':len(rows),'valid_product_id_rows':count[True]}
    same_day = [(p,t,s,e) for p,t in products.items() for s,e in native if t.date() == s.date()]
    near = [(p,t,s,e) for p,t,s,e in same_day if s-timedelta(minutes=5) <= t <= e+timedelta(minutes=5)]
    return receipt | {'metadata_tables':fields,'optical_source_count':len(products),
                      'product_utc_span':[min(products.values()).isoformat()+'Z',max(products.values()).isoformat()+'Z'],
                      'same_day_raw_optical_pairs':len(same_day),'optical_near_raw_5_min_pairs':len(near),
                      'closest_same_date_temporal_gap_seconds':min((max((s-t).total_seconds(),(t-e).total_seconds(),0)
                                  for _,t,s,e in same_day),default=None),
                      'near_optical_product_names':sorted({p for p,_,_,_ in near})}


def dssdd():
    raw = fetch(DSS,1_700_000,params={'recursive':'1'})
    tree = json.loads(raw)
    if tree['truncated']:
        raise ValueError('Truncated DSSDD author tree')
    paths = {x['path']:x.get('size') for x in tree['tree'] if x['type']=='blob'}
    chips = sorted(p for p in paths if p.startswith('originalTIF/') and p.endswith('.tif'))
    xmls = sorted(p for p in paths if p.startswith('annotations/') and p.endswith('.xml'))
    current = [(group,sorted(p for p in chips if f'/{group}/' in p)) for group in ['train','test']]
    audit = {}
    for group, items in current:
        subset = [items[0],items[len(items)//2],items[-1]]
        for chip in subset:
            tail = fetch(DSS_RAW+chip,8,offset=0,size=paths[chip]); order = '<' if tail[:2] == b'II' else '>'
            format_, position = unpack_from(order+'HI',tail,2)
            if format_ != 42 or not 6 <= paths[chip]-position <= 4096:
                raise ValueError('Unexpected TIFF reader format')
            rg = fetch(DSS_RAW+chip,paths[chip]-position,offset=position,size=paths[chip]); field_count = unpack_from(order+'H',rg)[0]
            tags = [unpack_from(order+'H',rg,2+12*i)[0] for i in range(field_count)]
            xml = f"annotations/HorizontalBox/{group}/{Path(chip).stem}.xml"
            note = fetch(DSS_RAW+xml,8000)
            root = ElementTree.fromstring(note)
            audit[f'{group}_{len(audit)+1}'] = {'tiff_ifd_tags':tags,'full_parent_key_in_xml':bool(S1.search(note.decode())),
                                                'annotation_tag_names':sorted({x.tag for x in root.iter()})}
    return {'pinned_tree_url':DSS,'tree_bytes':len(raw),'tree_sha256':sha256(raw).hexdigest(),
            'blob_paths':len(paths),'dual_polarisation_TIFF_count':len(chips),'labels_XML_count':len(xmls),
            'acquisition_keys_in_all_paths':sum(bool(S1.search(x)) for x in paths),'six_sample_header_xml_audit':audit}


def dense():
    body = fetch(DENSE,12_000)
    txt = body.decode()
    return {'pinned_publisher_readme':DENSE,'bytes':len(body),'sha256':sha256(body).hexdigest(),
            'parent_key_count_in_author_readme':len(set(S1.findall(txt))),
            'author_publishes_archive_reference':bool(re.search(r'https://pan\.baidu\.com/s/[^\s?]+',txt)),
            'archive_download_attempted':False}


def main(names, output):
    parsed = {m.groups() for row in json.loads(names.read_bytes()) if (m:=RD.fullmatch(row))}
    native = [(datetime.strptime(s,'%Y%m%dt%H%M%S'), datetime.strptime(e,'%Y%m%dt%H%M%S')) for s,e,_,_ in parsed]
    if len(native) != 145:
        raise ValueError('Unexpected RFInject acquisition counts')
    with ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = {'Wang_SAR_Ship_Dataset':pool.submit(wang,native), 'Earle_S2_manual_boxes':pool.submit(earle,native),
                    'Li_DSSDD':pool.submit(dssdd), 'DenseSARShip':pool.submit(dense)}
        result = {name:task.result() for name,task in outcomes.items()}
    result.update(ordinary_rfinject_acquisitions=len(native),
                  ordinary_rfinject_time_span=[min(s for s,_ in native).isoformat()+'Z',
                                                max(e for _,e in native).isoformat()+'Z'],
                  waveform_bytes_downloaded=0,
                  image_pixels_read=0, formal_truth_added=0, formal_sea_area_km2_added=0)
    output.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf8')


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('rf_names',type=Path)
    cli.add_argument('output',type=Path)
    args = cli.parse_args()
    main(args.rf_names,args.output)
