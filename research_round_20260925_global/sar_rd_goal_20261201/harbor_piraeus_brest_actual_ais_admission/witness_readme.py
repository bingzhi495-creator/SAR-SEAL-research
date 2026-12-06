"""Verify the member-level AIS licensing and UTC field against its small author README."""

from hashlib import sha256
from pathlib import Path
import json
import zipfile

from stream import BASE, RemoteZip

HERE = Path(__file__).resolve().parent


if __name__ == '__main__':
    archive = RemoteZip(BASE)
    with zipfile.ZipFile(archive) as package:
        raw = package.read('README.md')
    words = raw.decode('utf-8').lower()
    assert 'wgs84' in words and 'unix timestamp' in words and 'milliseconds' in words
    assert 'cc by-nc-sa 4.0' in words and 'saronic gulf' in words
    result = dict(member_licence='CC BY-NC-SA 4.0', timestamp='UNIX milliseconds, denominator 1000',
                  horizontal_datum='WGS84', independent_deflated_readme_crc_verified=True,
                  file_sha256=sha256(raw).hexdigest(), received_range_bytes=archive.received,
                  official_archive=BASE, raw_readme_persisted=False)
    (HERE / 'piraeus_field_metadata.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n', encoding='utf8')
