import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import re
import struct
import zipfile

import fitz
import requests


HRSID = 'https://github.com/chaozhong2010/HRSID'
REVISION = '2d682fe0c023df03a8fe1b1bf2e2ac76811e43b5'
AUTHOR_RAW = f'https://raw.githubusercontent.com/chaozhong2010/HRSID/{REVISION}'
DRIVE = 'https://drive.usercontent.google.com/download'
DRIVE_ITEMS = {'annotated': ('1NY3ovgc-woDlNoQdyqzRB3t9McOBH5Ms', 614_069_765),
               'background': ('1U0Sj1SHoq-2VjXXUKwpXae6rBI3YjyDP', 415_131_915)}
COASTAL = 'https://zenodo.org/records/21695436/files/dataset_inventory.csv'
DENSE_PDF = 'https://ars.els-cdn.com/content/image/1-s2.0-S1569843226004851-mmc1.pdf'
PRODUCT = re.compile(r'S1[A-D]_(?:IW|EW|WV|SM|S[1-6])_[A-Z0-9_]{10}_\d{8}T\d{6}_\d{8}T\d{6}_\d{6}_[0-9A-F]{6}_[0-9A-F]{4}', re.IGNORECASE)
DATE_HINT = re.compile(r'(?<!\d)(?:20[12]\d[-/]\d{2}[-/]\d{2}|20[12]\d\d{4}T\d{6})(?!\d)')


def session():
    client = requests.Session()
    client.auth = lambda request: request
    return client


def read(url, limit):
    with session() as client:
        with client.get(url, timeout=(10, 20), stream=True, allow_redirects=False) as response:
            body = response.raw.read(limit + 1, decode_content=True)
            if len(body) > limit:
                raise ValueError('Public asset size exceeds read budget')
            return body, response.status_code


class PublicZip(io.RawIOBase):
    """Limited random access to a publicly downloadable Google Drive archive."""

    def __init__(self, item, size):
        self.item = item
        self.size = size
        self.position = 0
        self.client = session()
        self.bytes = 0
        self.ranges = 0

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.size)[whence] + offset
        return self.position

    def tell(self):
        return self.position

    def read(self, n=-1):
        size = self.size - self.position
        n = size if n < 0 else min(n, size)
        if n <= 0:
            return b''
        if self.bytes + n > 9_000_000:
            raise ValueError('Archive range request exceeds budget')
        first, last = self.position, self.position + n - 1
        params = {'id': self.item, 'export': 'download', 'confirm': 't'}
        with self.client.get(DRIVE, params=params, headers={'Range': f'bytes={first}-{last}'},
                             timeout=(10, 25), stream=True, allow_redirects=False) as response:
            expected = f'bytes {first}-{last}/{self.size}'
            if response.status_code != 206 or response.headers.get('Content-Range') != expected:
                raise ValueError('Public archive did not honor the requested range')
            body = response.raw.read(n + 1)
            if len(body) != n:
                raise ValueError('Public archive range was incomplete')
        self.bytes += n
        self.ranges += 1
        self.position += n
        return body

    def close(self):
        self.client.close()
        super().close()


def summaries(names):
    inherited = [re.match(r'P\d{4}(?=_)', name.rsplit('/', 1)[-1]) for name in names]
    return {'names': len(names), 'anonymous_group_prefixes': len({x[0] for x in inherited if x}),
            'names_with_esa_product_id': sum(bool(PRODUCT.search(name)) for name in names),
            'names_with_date_encoding': sum(bool(DATE_HINT.search(name)) for name in names)}


def analyze_coco(data):
    text = data.decode('utf-8')
    decoded = json.loads(text)
    rows = decoded['images']
    labels = decoded['annotations']
    if len({x['id'] for x in rows}) != len(rows):
        raise ValueError('Repeated image IDs in one published split')
    names = [row['file_name'] for row in rows]
    capture_dates = Counter(str(row.get('date_captured') or '').strip() for row in rows)
    nonempty_capture = {value: count for value, count in capture_dates.items() if value}
    return ({'bytes_after_inflate': len(data), 'n_annotation_rows': len(labels),
             'info_image_fields': sorted({i for row in rows for i in row}),
             'annotation_fields': sorted({i for row in labels for i in row}),
             'date_captured_value_counts': nonempty_capture if len(nonempty_capture) <= 10 else None,
             'nonempty_date_captured_rows': sum(nonempty_capture.values()),
             'nonempty_url_rows': sum(bool(str(row.get('url') or '').strip()) for row in rows),
             'complete_esa_product_names_any_json_field': len(PRODUCT.findall(text)),
             **summaries(names)}, set(names))


def author_archive(kind):
    item, size = DRIVE_ITEMS[kind]
    with PublicZip(item, size) as remote:
        with zipfile.ZipFile(remote) as zf:
            names = zf.namelist()
            image_names = [n for n in names if n.lower().endswith(('.jpg', '.png', '.tif', '.jpeg'))]
            text_members = [n for n in names if n.lower().endswith(('.json', '.txt', '.csv', '.xml', '.safe', '.xlsx'))]
            split_counts = None
            published_shared_names = None
            published_shared_prefixes = None
            if kind == 'annotated':
                train, train_names = analyze_coco(zf.read('HRSID_JPG/annotations/train2017.json'))
                test, test_names = analyze_coco(zf.read('HRSID_JPG/annotations/test2017.json'))
                split_counts = {'train': train, 'test': test}
                published_shared_names = len(train_names & test_names)
                published_shared_prefixes = len({n.split('_')[0] for n in train_names}
                                               & {n.split('_')[0] for n in test_names})
                if len(train_names | test_names) != len(image_names):
                    raise ValueError('Both annotation splits do not account for all published image members')
            if len(image_names) != {'annotated': 5604, 'background': 400}[kind]:
                raise ValueError('Author archive imagery census differs from documented edition')
        return {'public_author_landing': f'https://drive.google.com/file/d/{item}/view',
                'object_bytes': size, 'http_206_body_bytes': remote.bytes,
                'http_206_requests': remote.ranges, 'zip_members': len(names), 'metadata_members': text_members,
                'image_member_summary': summaries(image_names), 'coco_splits': split_counts,
                'split_duplicate_filenames': published_shared_names, 'split_shared_group_prefixes': published_shared_prefixes}


def read_demo_png():
    url = AUTHOR_RAW + '/data/P0094_0_800_3000_3800_instance_id_RGB.png'
    data, status = read(url, 10_000)
    if status != 200 or not data.startswith(b'\x89PNG\r\n\x1a\n'):
        raise ValueError('Expected author PNG could not be read')
    idx = 8
    types = []
    while idx + 12 <= len(data):
        length, typ = struct.unpack_from('>I4s', data, idx)
        types.append(typ.decode('ascii'))
        idx += 12 + length
    if idx != len(data) or types[-1] != 'IEND':
        raise ValueError('PNG chunks incomplete')
    return {'url': url, 'http': status, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest(),
            'header_chunk_types': types}


def read_coastal(radar):
    payload, status = read(COASTAL, 350_000)
    if status != 200:
        raise ValueError('Coastal inventory not available')
    dates = [datetime.strptime(row['acquisition_datetime'], '%Y-%m-%dT%H:%M:%SZ')
             for row in csv.DictReader(io.StringIO(payload.decode('utf-8-sig')))]
    separation = [(begin - time).total_seconds() if time < begin else max(0.0, (time - end).total_seconds())
                  for begin, end in radar for time in dates]
    return {'url': COASTAL, 'bytes': len(payload), 'rows': len(dates), 'distinct_seconds': len(set(dates)),
            'source_utc_minmax': [x.isoformat() + 'Z' for x in (min(dates), max(dates))],
            'record_parent_pairs': len(separation), 'within_180_s_before_geography': sum(x <= 180 for x in separation),
            'minimum_offset_seconds_before_geography': min(separation), 'label_type': 'water and land, no ship labels'}


def read_dense():
    body, status = read(DENSE_PDF, 1_800_000)
    if status != 200:
        raise ValueError('Publisher supplement not available')
    with fitz.open(stream=body, filetype='pdf') as pdf:
        text = '\n'.join(page.get_text() for page in pdf)
        pages = len(pdf)
    return {'url': DENSE_PDF, 'http': status, 'bytes': len(body), 'pages': pages,
            'esa_complete_product_references_in_text': len(PRODUCT.findall(text)),
            'date_stamps_in_extracted_pdf_text': len(DATE_HINT.findall(text)),
            'authors_report_self_annotated_s1_chips_in_paper_table_1': 500,
            'archive_contents_examined': False}


def probe_excluded():
    candidates = {
        'ShipRSImageNet': ('https://raw.githubusercontent.com/zzndream/ShipRSImageNet/main/README.md', 25_000,
                           'high-resolution optical remote sensing images'),
        'SRSDD': ('https://raw.githubusercontent.com/HeuristicLU/SRSDD-V1.0/master/README.md', 5_000,
                  'GF-3 Spotlight'),
        'SARDet_100K': ('https://raw.githubusercontent.com/zcablii/SARDet_100K/main/README.md', 120_000,
                        '116,598'),
    }
    result = {}
    for name, (url, cap, expected) in candidates.items():
        body, status = read(url, cap)
        text = body.decode('utf-8')
        if status != 200 or expected.lower() not in text.lower():
            raise ValueError(f'{name} provenance field absent')
        result[name] = {'url': url, 'http': status, 'bytes': len(body), 'source_marker_verified': expected}
    return result


def run(public_index):
    index = json.loads(public_index.read_text(encoding='utf-8'))
    parents = [query['source'] for query in index['queries']]
    dates = [[datetime.strptime(x, '%Y%m%dT%H%M%S') for x in re.findall(r'\d{8}T\d{6}', p)] for p in parents]
    if sorted(set(parents)) != sorted(parents) or len(parents) != 145:
        raise ValueError('Expected same 145 previously audited public product names')
    modes = Counter(p.split('_')[1] for p in parents)
    with ThreadPoolExecutor(max_workers=7) as pool:
        jobs = {'HRSID_annotated_archive': pool.submit(author_archive, 'annotated'),
                'HRSID_background_archive': pool.submit(author_archive, 'background'),
                'HRSID_example_instance_mask': pool.submit(read_demo_png),
                'DenseSARShip_publisher_supplement': pool.submit(read_dense),
                'coastal_Zenodo_inventory': pool.submit(read_coastal, dates),
                'other_public_sources': pool.submit(probe_excluded)}
        return {'rf_inject_index': {'parents': len(parents), 'modes': dict(modes),
                                   'HRSID_S3_mode_match_parent_count': modes['S3'],
                                   'sha256': hashlib.sha256(public_index.read_bytes()).hexdigest()},
                **{name: promise.result() for name, promise in jobs.items()},
                'new_scoreable_ship_references': 0, 'radar_payload_bytes': 0}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('public_index', type=Path)
    parser.add_argument('output', type=Path)
    opts = parser.parse_args()
    opts.output.write_text(json.dumps(run(opts.public_index), indent=2) + '\n', encoding='utf-8')
