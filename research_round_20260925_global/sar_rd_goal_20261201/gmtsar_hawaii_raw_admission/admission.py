import hashlib
import io
import json
import re
import subprocess
import zipfile
import zlib

import h5py

RADAR = 'https://topex.ucsd.edu/pub/gmtsar/CSK_RAW_Hawaii.tar.gz'
AIS = 'https://coast.noaa.gov/htdata/CMSP/AISDataHandler/2014/01/Zone5_2014_01.zip'


def range_bytes(url, start, stop, timeout=24):
    count = stop - start + 1
    result = subprocess.run(
        ['curl.exe', '-fsS', '--max-time', str(timeout), '--max-filesize', str(count),
         '--include', '--range', f'{start}-{stop}', url],
        capture_output=True, check=True,
    )
    headers, data = result.stdout.split(b'\r\n\r\n', 1)
    match = re.search(rb'(?im)^Content-Range: bytes (\d+)-(\d+)/(\d+)', headers)
    if not headers.startswith(b'HTTP/1.1 206 ') or not match:
        raise ValueError('Expected HTTP 206 with object length')
    a, b, total = map(int, match.groups())
    if (a, b, len(data)) != (start, stop, count):
        raise ValueError('Range mismatch')
    return data, total


def members(data):
    offset = 0
    while offset + 512 <= len(data):
        block = data[offset:offset + 512]
        name = block[:100].rstrip(b'\0').decode('ascii')
        if not name:
            break
        size = int(block[124:136].rstrip(b'\0 ').strip() or b'0', 8)
        checksum = int(block[148:156].rstrip(b'\0 ').strip(), 8)
        if checksum != sum(block[:148]) + 256 + sum(block[156:]):
            raise ValueError('Tar header checksum mismatch')
        yield name, size, data[offset + 512:offset + 512 + size]
        offset += 512 + ((size + 511) // 512) * 512


class PrefixFile(io.BytesIO):
    def __init__(self, prefix, full_size):
        super().__init__(prefix)
        self.prefix_size = len(prefix)
        self.full_size = full_size

    def seek(self, offset, whence=0):
        if whence == 2:
            return super().seek(self.full_size + offset)
        return super().seek(offset, whence)

    def readinto(self, buffer):
        offset = self.tell()
        if offset + len(buffer) > self.prefix_size:
            raise OSError(f'Unavailable HDF5 bytes {offset}-{offset + len(buffer) - 1}')
        return super().readinto(buffer)


def radar_probe():
    compressed, total = range_bytes(RADAR, 0, 131071)
    unpacked = zlib.decompressobj(31).decompress(compressed, 524288)
    result = {'url': RADAR, 'object_bytes': total, 'read_bytes': len(compressed),
              'range_sha256': hashlib.sha256(compressed).hexdigest()}
    for name, size, content in members(unpacked):
        if name == './README.txt':
            result['readme_sha256'] = hashlib.sha256(content).hexdigest()
            result['published_pair'] = re.findall(rb'CSKS2_RAW_[^\s]+',content)
            result['published_pair'] = [entry.decode('ascii') for entry in result['published_pair']]
        if name.endswith('.h5'):
            result.update({'h5_member': name, 'h5_member_bytes': size,
                           'h5_prefix_bytes': len(content), 'h5_prefix_sha256': hashlib.sha256(content).hexdigest()})
            break
    if not content.startswith(b'\x89HDF\r\n\x1a\n'):
        raise ValueError('Expected HDF5 signature')
    try:
        with h5py.File(PrefixFile(content, size), 'r') as data:
            result['accessible_top_level_keys'] = list(data)
    except OSError as error:
        if not str(error).startswith('Unavailable HDF5 bytes '):
            raise
        result['first_missing_h5_range'] = str(error)
    result['scientific_samples_decoded'] = 0

    return result


def ais_probe():
    first, total = range_bytes(AIS, 0, 0)
    archive, repeat_total = range_bytes(AIS, total - 32768, total - 1)
    if repeat_total != total or first != b'P':
        raise ValueError('Inconsistent NOAA source object')
    with zipfile.ZipFile(io.BytesIO(archive)) as opened:
        contents = [(row.filename.rsplit('/', 1)[-1], row.compress_type, row.compress_size, row.file_size)
                    for row in opened.infolist()]
    return {'url': AIS, 'object_bytes': total, 'read_bytes': len(archive) + len(first),
            'tail_sha256': hashlib.sha256(archive).hexdigest(), 'member_count': len(contents),
            'largest_member': max(contents, key=lambda row: row[2])}


if __name__ == '__main__':
    print(json.dumps({'radar': radar_probe(), 'ais': ais_probe()}, ensure_ascii=True, indent=2))
