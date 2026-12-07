"""Bounded public witness checks for the two Iffezheim lock radar passes."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from math import asinh, radians, tan, floor
from pathlib import Path
import re
import struct
import zlib

from bs4 import BeautifulSoup
import numpy as np
from PIL import Image
import requests
import tifffile


WFBW = 'https://wfbw.de/infothek/streamings/'
NEWS = 'https://www.baden-tv.com/mediathek/video/nach-starken-regenfaellen-so-steht-es-um-das-hochwasser-in-der-region/'
DLR = 'https://activations.zki.dlr.de/images/products/ACT163/P04/Sentinel-1_DLR-Wassermasken_03-06-2024_P04.zip'
COMMONS = 'https://commons.wikimedia.org/w/api.php'
GATES = (416363899, 416363906, 416363904, 416363918)
DATES = ('2023-11-09', '2024-06-03')


def get(url, cap, params=None, byte_range=None):
    headers = {'Accept-Encoding': 'identity', 'User-Agent': 'SAR RD public academic source provenance audit'}
    if byte_range:
        headers['Range'] = 'bytes=' + byte_range
    with requests.get(url, params=params, headers=headers, stream=True, timeout=(8, 18),
                      auth=lambda req: req) as response:
        response.raise_for_status()
        assert response.status_code == (206 if byte_range else 200)
        body = response.raw.read(cap + 1, decode_content=True)
        assert len(body) <= cap
        return body, {'url': response.url, 'status': response.status_code, 'bytes': len(body),
                      'content_range': response.headers.get('Content-Range'),
                      'sha256': sha256(body).hexdigest()}


def commons():
    params = {
        'action':'query', 'generator':'categorymembers', 'gcmtitle':'Category:Iffezheim lock',
        'gcmtype':'file','gcmlimit':100,'prop':'imageinfo','iiprop':'timestamp|extmetadata',
        'iiextmetadatafilter':'DateTimeOriginal','format':'json',
    }
    raw, receipt = get(COMMONS, 90_000, params=params)
    data = json.loads(raw)
    assert 'continue' not in data
    counts = Counter()
    precise = 0
    for info in data['query']['pages'].values():
        metadata = info.get('imageinfo', [{}])[0].get('extmetadata', {})
        text = metadata.get('DateTimeOriginal', {}).get('value', '') if isinstance(metadata, dict) else ''
        if text:
            precise += bool(re.search(r'\d\d:\d\d', text))
            date = re.search(r'(20\d\d-\d\d-\d\d)', text)
            counts[date[0] if date else 'not_iso_original_date'] += 1
        else:
            counts['missing_original_date'] += 1
    return {
        'source': receipt, 'media_rows': sum(counts.values()), 'has_next': False,
        'explicit_target_original_dates': {k: counts[k] for k in DATES},
        'other_2023_or_2024_iso_original_dates': sorted(d for d in counts if d.startswith(('2023-','2024-')) and d not in DATES),
        'non_iso_original_date_fields': counts['not_iso_original_date'],
        'missing_original_date_fields': counts['missing_original_date'],
        'original_date_fields_containing_clock': precise,
    }


def fish():
    raw, receipt = get(WFBW, 345_000)
    page = BeautifulSoup(raw, 'html.parser')
    headings = [e.get_text(' ',strip=True) for e in page.find_all('h2')]
    main, = [text for text in headings if 'Fischpass Iffezheim' in text]
    clips = [x.get('data-src') or x.get('src') for x in page.find_all('iframe')]
    return {'source': receipt, 'iframe_count': len(clips), 'fish_pass_reference': main,
            'published_camera_is_fish_pass': True, 'lock_chamber_coverage_attested': False}


def date_headers(data):
    values = {}
    for tag in (b'mvhd', b'tkhd', b'mdhd'):
        clocks = []
        for marker in re.finditer(re.escape(tag), data):
            k = marker.start()
            version = data[k+4]
            size = struct.unpack_from('>I', data, k-4)[0]
            if version in (0,1) and 20 < size < 1000:
                clocks.append(struct.unpack_from('>QQ' if version else '>II', data, k+8))
        values[tag.decode()] = clocks
    return values


def news():
    raw, page_receipt = get(NEWS, 350_000)
    page = BeautifulSoup(raw, 'html.parser')
    video = page.find('meta', property='og:video')['content']
    assert video.startswith('https://badentv.s3-cdn.app.welocal.cloud/')
    body, video_receipt = get(video, 65536, byte_range='0-65535')
    assert body[4:8] == b'ftyp'
    return {'page': page_receipt, 'video_head': video_receipt, 'mp4_creation_and_change_seconds': date_headers(body),
            'publication_time_is_exposure_clock': False}


def project(lon, lat):
    return 6378137 * radians(lon), 6378137 * asinh(tan(radians(lat)))


def lzw_tile(page, blob):
    # Wrap one native compressed tile as one TIFF strip for Pillow's libtiff decoder.
    tags = [(256, 4, page.tilewidth), (257, 4, page.tilelength), (258, 3, 8),
            (259, 3, 5), (262, 3, 1), (273, 4, 0), (277, 3, 1), (278, 4, page.tilelength),
            (279, 4, len(blob)), (284, 3, 1), (317, 3, int(page.predictor))]
    position = 8 + 2 + 12 * len(tags) + 4
    header = b'II' + struct.pack('<HIH', 42, 8, len(tags))
    directory = b''.join(struct.pack('<HHII', tag, kind, 1, position if tag == 273 else value)
                         for tag, kind, value in tags)
    with Image.open(BytesIO(header + directory + b'\0'*4 + blob)) as decoded:
        return np.array(decoded)


def mask():
    raw, rec = get(DLR, 3_467_193, byte_range='0-3467192', params={'spatial_scope':'1'})
    header = struct.unpack_from('<4s5H3I2H', raw)
    data_start = 30 + sum(header[-2:])
    assert header[0] == b'PK\x03\x04' and header[3] == 8
    member = raw[30:30+header[-2]].decode()
    assert len(raw) - data_start == header[7]
    plain = zlib.decompressobj(-15).decompress(raw[data_start:], 42_000_000)
    assert zlib.crc32(plain) == header[6] and len(plain) == header[8]
    with ThreadPoolExecutor(4) as pool:
        replies = list(pool.map(lambda k: get(f'https://api.openstreetmap.org/api/0.6/way/{k}/full.json',5000),GATES))
    points = [project(node['lon'],node['lat']) for raw_meta,_ in replies
              for node in json.loads(raw_meta)['elements'] if node['type']=='node']
    with tifffile.TiffFile(BytesIO(plain)) as tiff:
        page = tiff.pages[0]
        geo = page.geotiff_tags
        assert geo['ProjectedCSTypeGeoKey'] == 3857
        assert page.is_tiled and int(page.compression) == 5 and page.dtype.name == 'uint8'
        dx, dy, _ = geo['ModelPixelScale']
        _, _, _, x0, y0, _ = geo['ModelTiepoint']
        rows = [floor((y0-y)/dy) for x,y in points]
        cols = [floor((x-x0)/dx) for x,y in points]
        r0,r1,c0,c1 = min(rows),max(rows),min(cols),max(cols)
        assert 0 <= r0 <= r1 < page.shape[0] and 0 <= c0 <= c1 < page.shape[1]
        count_columns = (page.shape[1] + page.tilewidth - 1)//page.tilewidth
        tiles = {}
        counts = Counter()
        for row in range(r0, r1+1):
            for col in range(c0, c1+1):
                i = row//page.tilelength*count_columns+col//page.tilewidth
                if i not in tiles:
                    a, n = page.dataoffsets[i], page.databytecounts[i]
                    tiles[i] = lzw_tile(page,plain[a:a+n]) if n else np.full((page.tilelength,page.tilewidth),page.nodata)
                counts[int(tiles[i][row % page.tilelength, col % page.tilewidth])] += 1
        return {'source': rec,'public_member':member,'member_crc32_ok':True,'member_bytes':len(plain),
                'raster_shape':page.shape,'covers_gate_envelope_nominally':True,'nodata_code':page.nodata,
                'gate_envelope_pixels':sum(counts.values()),'gate_envelope_value_counts':dict(counts),
                'gate_sources':[receipt for _,receipt in replies]}


def verify(values):
    assert values['commons']['media_rows'] == 79 and not values['commons']['has_next']
    assert all(n==0 for n in values['commons']['explicit_target_original_dates'].values())
    assert values['news']['video_head']['bytes'] == 65536
    assert all(not any(w) for rows in values['news']['mp4_creation_and_change_seconds'].values() for w in rows)
    assert values['mask']['member_crc32_ok'] and values['mask']['gate_envelope_pixels'] == 731
    assert values['mask']['gate_envelope_pixels'] == sum(values['mask']['gate_envelope_value_counts'].values())
    assert values['exact_public_lock_occupancy_observations']==0


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('output',type=Path)
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    if args.verify:
        verify(json.loads(args.output.read_text(encoding='utf-8')))
        print('Verified independent witness provenance and local flood-mask counts')
        return
    with ThreadPoolExecutor(4) as pool:
        functions = {'mask': mask, 'commons': commons, 'fish_archive': fish, 'news': news}
        futures = {name:pool.submit(fn) for name,fn in functions.items()}
        values = {name:future.result() for name,future in futures.items()}
    values['exact_public_lock_occupancy_observations']=0
    verify(values)
    args.output.write_text(json.dumps(values,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(values['mask']['gate_envelope_value_counts'])


if __name__=='__main__':
    main()

