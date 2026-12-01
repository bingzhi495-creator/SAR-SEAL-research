"""Bind a public S3 XML to its complete byte count, object ETag, local digest and XML tree."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import re
import threading
from xml.etree import ElementTree as ET

import requests


local = threading.local()


def session():
    if not hasattr(local, 'http'):
        local.http = requests.Session()
        local.http.trust_env = False
    return local.http


def byte_range(url, first, last):
    for attempt in range(5):
        try:
            response = session().get(url, params={'metadata_binding': f'{first}-{last}-{attempt}'},
                                     headers={'Range': f'bytes={first}-{last}', 'Accept-Encoding': 'identity'},
                                     timeout=(12, 25))
            response.raise_for_status()
            match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range', ''))
            assert response.status_code == 206 and match and tuple(map(int, match.groups()[:2])) == (first, last)
            assert len(response.content) == last - first + 1
            etag = response.headers['ETag'].strip('"').lower()
            return response.content, int(match.group(3)), etag
        except (requests.RequestException, AssertionError, KeyError):
            if attempt == 4:
                raise


def verified_xml(url, path, tag):
    _, size, etag = byte_range(url, 0, 0)
    # These specific small Sentinel-1 XML objects all have single-part S3 ETags.
    assert re.fullmatch('[a-f0-9]{32}', etag)
    def validate(content):
        if len(content) != size or hashlib.md5(content).hexdigest() != etag:
            return False
        return ET.fromstring(content).tag.split('}')[-1] == tag
    content = path.read_bytes() if path.is_file() else b''
    if not validate(content):
        chunks = [(i, min(size - 1, i + 131071)) for i in range(0, size, 131072)]
        def piece(bounds):
            data, total, token = byte_range(url, *bounds)
            assert token == etag and total == size
            return data
        with ThreadPoolExecutor(8) as workers:
            content = b''.join(workers.map(piece, chunks))
        assert validate(content)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + f'.{os.getpid()}.{threading.get_ident()}.part')
        temp.write_bytes(content)
        os.replace(temp, path)
    return ET.fromstring(content), dict(official_size=size, single_part_etag_md5=etag,
                                        sha256=hashlib.sha256(content).hexdigest(), parsed_complete_root=tag)


if __name__ == '__main__':
    import json
    here = Path(__file__).resolve().parent
    root = 'https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2024/10/26/IW/DV/'
    folders = sorted(p for p in (here / 'private').glob('S1A_IW_GRDH_*') if p.is_dir())
    assert len(folders) == 3
    files = [(folder, official, localname, tag) for folder in folders for official, localname, tag in
             [('annotation/iw-vv.xml', 'annotation_vv.xml', 'product'), ('manifest.safe', 'manifest.safe', 'XFDU')]]
    def check(item):
        folder, official, localname, tag = item
        tree, receipt = verified_xml(root + folder.name + '/' + official, folder / localname, tag)
        assert tree is not None
        print(folder.name[-4:], localname, receipt['official_size'], receipt['sha256'], flush=True)
        return dict(product=folder.name, member=official, **receipt)
    with ThreadPoolExecutor(6) as workers:
        records = list(workers.map(check, files))
    (here / 'metadata_receipts.json').write_text(json.dumps(records, indent=2) + '\n', encoding='utf8')
