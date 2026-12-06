import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.parse import urlencode
from xml.etree import ElementTree

import requests


SAMPLES = 'https://eof.esa.int/samples-of-eopf-products-and-adfs/'
BUCKET = 'https://dpr-common.s3.sbg.perf.cloud.ovh.net/'
SLC = BUCKET + 'eoproducts/S01SIWSLC_20240926T060410_0022_A110_T265.zarr.zip'
GIT = 'https://gitlab.eopf.copernicus.eu/'
PREFIXES = ('eoproducts/S01', 'eoproducts/S01SIWRAW', 'eoproducts/S1A_IW_RAW')


def request(url, max_bytes, headers=None):
    with requests.get(url, headers=headers, stream=True, timeout=(8, 15),
                      auth=lambda prepared: prepared, allow_redirects=False) as response:
        body = response.raw.read(max_bytes + 1, decode_content=True)
        if len(body) > max_bytes:
            raise ValueError(f'Byte limit exceeded for {url}')
        return (response.status_code, response.headers, body)


def receipt(url, status, body):
    return {'url': url, 'http_status': status, 'bytes': len(body),
            'sha256': sha256(body).hexdigest()}


def page():
    status, _, body = request(SAMPLES, 512 * 1024)
    assert status == 200
    pattern = re.escape(BUCKET + 'eoproducts/') + r'[^\s\"\'<>]+'
    objects = set(re.findall(pattern, body.decode('utf-8')))
    products = set(url.split('?')[0].rstrip('/') for url in objects
                   if url.split('?')[0].rstrip('/').endswith(('.zarr', '.zarr.zip')))
    sentinel1 = [url for url in products if url.startswith(BUCKET + 'eoproducts/S01')]
    return {**receipt(SAMPLES, status, body), 'product_links_unique': len(products),
            'sentinel1_links_unique': len(sentinel1),
            'sentinel1_raw_links': sum('RAW' in url for url in sentinel1)}


def listing(prefix):
    max_keys = 199 if prefix == PREFIXES[0] else 100
    url = BUCKET + '?' + urlencode({'list-type': 2, 'prefix': prefix, 'max-keys': max_keys})
    status, _, body = request(url, 128 * 1024)
    assert status == 200
    root = ElementTree.fromstring(body)
    keys = [key.text for key in root.findall('./{*}Contents/{*}Key')]
    count = int(root.findtext('{*}KeyCount'))
    assert count == len(keys)
    return {**receipt(url, status, body), 'prefix': prefix, 'keys': count,
            'truncated': root.findtext('{*}IsTruncated') == 'true',
            'raw_keys': sum('RAW' in key for key in keys)}


def control():
    status, headers, body = request(SLC, 1024, {'Range': 'bytes=0-1023'})
    assert status == 206 and len(body) == 1024 and body.startswith(b'PK\x03\x04')
    return {**receipt(SLC, status, body), 'content_range': headers['Content-Range'],
            'zip_signature': body[:4].hex()}


def gitlab():
    endpoints = ['L0/l0/-/raw/main/tests/payloads/s1_payload_sample.yaml',
                 'L0/l0/-/raw/main/tests/payloads/s1_workflow_sample.yaml',
                 'api/v4/projects/L0%2Fl0/repository/tree?path=tests%2Fpayloads']
    results = []
    for path in endpoints:
        status, headers, body = request(GIT + path, 16 * 1024)
        results.append({**receipt(GIT + path, status, body),
                        'redirect_to_login': headers.get('Location', '').endswith('/users/sign_in')})
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=6) as pool:
        page_future = pool.submit(page)
        prefix_futures = [pool.submit(listing, prefix) for prefix in PREFIXES]
        control_future = pool.submit(control)
        gitlab_future = pool.submit(gitlab)
        report = {'samples_page': page_future.result(),
                  'bucket_listings': [future.result() for future in prefix_futures],
                  'slc_file_control': control_future.result(),
                  'documented_gitlab_workflows': gitlab_future.result(),
                  'level0_signal_bytes': 0}
    with args.output.open('x', encoding='utf-8') as file:
        file.write(json.dumps(report, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
