"""Check public Polish acoustic station records against originally measured SAR clocks."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from math import cos, radians
from pathlib import Path
import subprocess
import sys
from xml.etree import ElementTree
from zipfile import ZipFile

import requests
from shapely import wkt
from shapely.geometry import Polygon
from shapely.ops import transform


REGISTRY = "https://underwaternoise.ices.dk/continuous/api/getListSubmissions"
DOWNLOAD = "https://underwaternoise.ices.dk/continuous/api/DownloadFile/{}"
STATIONS = "https://vocab.ices.dk/services/pox/GetCodeDetail/Station/{}"
FORMAT = "https://datsu.ices.dk/web/selRep.aspx?Dataset=143"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
ACQUISITIONS = {
    "44A7_1": ("G3275916855-ASF", "2024-10-26T05:08:38.646141", "2024-10-26T05:08:39.481941"),
    "44A7_4": ("G3275916926-ASF", "2024-10-26T05:08:41.404411", "2024-10-26T05:08:42.240211"),
    "5996_25": ("G3621647798-ASF", "2025-07-24T05:00:18.804710", "2025-07-24T05:00:19.640511"),
    "5996_31": ("G3621643842-ASF", "2025-07-24T05:00:24.321266", "2025-07-24T05:00:25.157066"),
}
HDF_READER = r'''
import h5py, io, json, numpy as np, sys

queries = json.loads(sys.argv[1])
with h5py.File(io.BytesIO(sys.stdin.buffer.read()), 'r') as dataset:
    t = dataset['Data/DateTime'][:].astype('U19').astype('datetime64[us]')
    y = dataset['Data/LeqMeasurementsOfChannel1'][:]
    averaging = int(dataset['Metadata/AveragingTime'][0])
    bands = dataset['Metadata/FrequencyIndex'][:].tolist()
    station = dataset['FileInformation/StationCode'][0].decode().strip('\x00')
    unit = dataset['Metadata/MeasurementUnit'][0].decode().strip('\x00')
    assert int(dataset['Metadata/MeasurementTotalNo'][0]) == len(t) == len(y)
    assert averaging == 20 and bands == [63.0, 125.0, 2000.0] and unit == 'SPL'
    assert y.shape == (len(t), len(bands)) and (np.diff(t) > np.timedelta64(0, 's')).all()
    valid = np.isfinite(y).all(axis=1) & (y >= 0).all(axis=1)
    first, last = t[0], t[-1]
    out = {'record_count':len(t), 'valid_three_band_records':int(valid.sum()), 'station':station,
           'reading_span_utc': [str(first)+'Z', str(last)+'Z'], 'averaging_seconds':averaging,
           'bands_hz':bands, 'unit':unit, 'seconds_only_reporting_resolution':True, 'queries':{}}
    for key, ts in queries.items():
        a,b=map(lambda s:np.datetime64(s,'us'),ts)
        t_valid = t[valid]
        middle = a+(b-a)//2
        distances = np.abs(t_valid-middle)/np.timedelta64(1,'s')
        i = int(np.argmin(distances))
        n0 = int(((a <= t_valid) & (t_valid <= b)).sum())
        count_near = int(((a-np.timedelta64(180,'s') <= t_valid)&(t_valid <= b+np.timedelta64(180,'s'))).sum())
        cases = {}
        for anchor, left, right in [('start',0,20),('midpoint',10,10),('end',20,0)]:
            st, en = t_valid-np.timedelta64(left,'s'), t_valid+np.timedelta64(right,'s')
            hit=(st < b)&(a < en)
            overlap=(np.minimum(en[hit],b)-np.maximum(st[hit],a))/np.timedelta64(1,'s')
            cases[anchor]={'windows_intersecting_measured_pulse_span':int(hit.sum()),
                           'union_overlap_seconds': min(float(overlap.sum()), float((b-a)/np.timedelta64(1,'s')))}
        rec={'reading_timestamps_in_exact_pulse_span':n0,'reading_timestamps_within_pulse_span_plus_180s':count_near,
             'nearest_valid_timestamp_utc':str(t_valid[i])+'Z','nearest_to_pulse_midpoint_seconds':float(distances[i]),
             'averaging_timestamp_sensitivity':cases}
        out['queries'][key]=rec
print(json.dumps(out,allow_nan=False))
'''


def read(url, byte_cap, params=None):
    for proxy in (True, False, True):
        with requests.Session() as session:
            session.trust_env = proxy
            session.auth = lambda request: request
            try:
                with session.get(url, params=params, timeout=(6, 16), stream=True) as response:
                    response.raise_for_status()
                    data = response.raw.read(byte_cap + 1, decode_content=True)
                    if len(data) > byte_cap:
                        raise ValueError(f"Public response exceeds cap: {url}")
                    return data
            except requests.RequestException as error:
                failure = type(error).__name__
    raise ConnectionError(f"{failure} accessing public source {url}") from None


def acquisition(rec):
    id_, start, stop = rec
    data = read(CMR, 18_000, params={"concept_id": id_})
    item, = json.loads(data)["feed"]["entry"]
    if item['id'] != id_ or not start.startswith(item['time_start'][:-1]):
        raise ValueError("Official footprint identity or original header start changed")
    digits = list(map(float, item['polygons'][0][0].split()))
    return Polygon(zip(digits[1::2], digits[::2])), [start, stop], {"CMR_concept": id_, "bytes": len(data)}


def metadata_position(code):
    url = STATIONS.format(code)
    raw = read(url, 15_000)
    normalized = ElementTree.fromstring(raw)
    attributes = {}
    for node in normalized.iter():
        fields = {x.tag.rsplit('}',1)[-1]:x.text for x in node}
        if fields.get('Description') and fields.get('Value'):
            attributes[fields['Description']] = fields['Value']
    geom = wkt.loads(attributes['Position'])
    point, = [section for section in geom.geoms if section.geom_type == 'Point']
    return point, {"station_dictionary_url": url, "station_dictionary_bytes": len(raw),
                   "station_active_from": attributes.get('Active From'), "station_active_to": attributes.get('Active To')}


def archive_summary(entry, queries, hdf_python):
    archive_id = entry['tblUploadID']
    url = DOWNLOAD.format(archive_id)
    raw = read(url, 3 << 20)
    with ZipFile(BytesIO(raw)) as archive:
        member, = [item for item in archive.infolist() if item.filename.endswith('.h5')]
        if member.file_size > 8 << 20 or not member.filename.endswith(entry['fileName']):
            raise ValueError("Public HDF5 member size or identity changed")
        data = archive.read(member)
    worker = subprocess.run([str(hdf_python), '-B', '-c', HDF_READER, json.dumps(queries)], input=data,
                            capture_output=True, timeout=20, check=True)
    findings = json.loads(worker.stdout)
    if findings['station'] != entry['stationCode']:
        raise ValueError("Catalog station and HDF5 metadata disagree")
    return findings | {"anonymous_download_url": url, "archive_zip_bytes": len(raw),
                       "archive_zip_sha256": sha256(raw).hexdigest(), "hdf_bytes": member.file_size,
                       "hdf_crc32_zip_verified": f'{member.CRC:08x}', "hdf_sha256": sha256(data).hexdigest()}


def spatial_context(point, polygon):
    xscale = 111_195*cos(radians(point.y))
    yscale = 111_195
    project = lambda x, y: ([(v-point.x)*xscale for v in x], [(v-point.y)*yscale for v in y])
    domain = transform(project, polygon)
    origin = wkt.loads('POINT(0 0)')
    return {"station_point_inside_nominal_radar_footprint": polygon.covers(point),
            "approximate_distance_to_nominal_boundary_km": round(domain.boundary.distance(origin)/1000, 3)}


def main(output, hdf_python):
    with ThreadPoolExecutor(max_workers=4) as pool:
        groups = dict(zip(ACQUISITIONS, pool.map(acquisition, ACQUISITIONS.values())))
    manifest = read(REGISTRY, 1_500_000)
    rows = json.loads(manifest)
    dates = {key: stop[0][:10] for key, (_, stop, _) in groups.items()}
    targets = []
    for entry in rows:
        if entry['countryCode'] != 'PL' or not (entry['startDate'] and entry['endDate']):
            continue
        queries = {key: t for key, (_, t, _) in groups.items() if entry['startDate'] <= t[1] and t[0] <= entry['endDate']}
        if queries:
            targets.append((entry, queries, hdf_python))
    if len(targets) != 11:
        raise ValueError("Target archives changed from the checked 11 Polish recordings")
    station_codes = sorted({e[0]['stationCode'] for e in targets})
    with ThreadPoolExecutor(max_workers=6) as pool:
        positions = {code: pool.submit(metadata_position, code) for code in station_codes}
        sources = {entry['tblUploadID']:pool.submit(archive_summary, entry, queries, reader)
                   for entry, queries, reader in targets}
        all_results = {}
        for id_, pending in sources.items():
            row = pending.result()
            station, info = positions[row['station']].result()
            for key, current in row['queries'].items():
                current.update(spatial_context(station, groups[key][0]))
            all_results[str(id_)] = row | info
    previous, previous_proof = metadata_position('13698')
    newer, newer_proof = positions['13703'].result()
    compare = {'historic': previous_proof | spatial_context(previous, groups['5996_31'][0]),
               'recorded_2025': newer_proof | spatial_context(newer, groups['5996_31'][0]),
               'position_shift_approx_km': round(111.195*((previous.y-newer.y)**2 +
                   ((previous.x-newer.x)*cos(radians(newer.y)))**2)**0.5,3)}
    result = {"registry_url":REGISTRY,"registry_http_bytes":len(manifest),"registry_rows":len(rows),
              "station_sources_public": len(station_codes),"official_time_format":FORMAT,
              "group_receipts":{key: meta | {"pulse_start_stop_utc": [x+'Z' for x in interval],"date": dates[key]}
                                for key, (_, interval, meta) in groups.items()},
              "completed_archive_count":len(targets),"files":all_results,"station_two_version_crosscheck":compare,
              "raw_audio_or_coordinates_saved":False,"new_full_scene_ship_references":0,
              "new_full_scene_false_alarm_area_km2":0,"formal_grading_performed":False}
    output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n",encoding="utf8")


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--hdf-python', type=Path, default=Path(sys.executable))
    args = parser.parse_args()
    main(args.output,args.hdf_python)
