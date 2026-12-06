from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import md5, sha256
from io import BytesIO
import json
from pathlib import Path
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import requests
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import brentq
from scipy.signal import fftconvolve
from shapely.geometry import Point, Polygon
import zstandard


C = 299_792_458.0
FS = 4 * 37.53472224e6 * 3 / 7
N = 64
RAWSAFE = 'S1A_IW_RAW__0SDH_20240116T204634_20240116T204707_052137_064D52_F263'
RF = ('https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/'
      's1a-iw-raw-s-hh-20240116t204634-20240116t204707-052137-064d52.zarr/burst_3/')
CMR = 'https://cmr.earthdata.nasa.gov/search/granules.json?concept_id=G2837299425-ASF'
GRD = ('https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2024/1/16/IW/DH/'
       'S1A_IW_GRDH_1SDH_20240116T204638_20240116T204703_052137_064D52_2CB0/')
ORBIT = ('https://s1-orbits.s3.us-west-2.amazonaws.com/AUX_POEORB/'
         'S1A_OPER_AUX_POEORB_OPOD_20240205T070750_V20240115T225942_20240117T005942.EOF')
PILOT = ('https://www.gronlandskehavnelods.dk/Havnelodsen/harbours/'
         '8d1570a0-6622-4ac5-b591-65871ad333d6.html')
PLAN = 'https://www.gronlandskehavnelods.dk/Planer/jpg_200/G065KAP1.jpg'
PLAN_SHA = '4cbbd8aaba0c4d6668648539b6d16ff35b68e6a468a01005cf15d03809933996'
INS = ('S1A_AUX_INS_V20190228T092500_G20211103T111906', '2828035c-792f-4ded-be74-a4caecb63169',
       'd778165287291801e242ab0f04abd923', 's1a-aux-ins.xml', 222_773)
CAL = ('S1A_AUX_CAL_V20190228T092500_G20210104T141310', '55282da1-679d-4ecf-aeef-d06b024451cf',
       'a6d9649370820c4852602fa58147e846', 's1a-aux-cal.xml', 625_768)
CHART_POINTS = {'fisheries_quay_near_water': (605, 659), 'northern_approach': (745, 257),
                'east_bay_anchor_symbol': (1260, 750)}
EPOCH = datetime(1980, 1, 6, tzinfo=timezone.utc)


def fetch(url, limit, span=None):
    headers = {'Accept-Encoding': 'identity'}
    if span:
        headers['Range'] = f'bytes={span[0]}-{span[1]}'
    with requests.get(url, headers=headers, auth=lambda req: req,
                      timeout=(8, 19), stream=True) as r:
        body = r.raw.read(limit + 1, decode_content=True)
        r.raise_for_status()
        response_range = r.headers.get('Content-Range')
        if len(body) > limit or (not span and r.status_code != 200):
            raise ValueError(f'Bound exceeded for {url}')
        if span and (r.status_code != 206 or not response_range.startswith(f'bytes {span[0]}-{span[1]}/')
                     or len(body) != span[1] - span[0] + 1):
            raise ValueError(f'Unverified range for {url}')
    return body, {'url': url, 'http_status': r.status_code, 'content_range': response_range,
                  'bytes': len(body), 'sha256': sha256(body).hexdigest()}


def xml(content):
    root = ET.fromstring(content)
    for node in root.iter():
        node.tag = node.tag.rsplit('}', 1)[-1]
    return root


def auxiliary(record):
    name, ident, digest, member, size = record
    body, proof = fetch(f'https://sar-mpc.eu/download/{ident}/', size)
    assert len(body) == size and digest == md5(body).hexdigest()
    with ZipFile(BytesIO(body)) as archive:
        item = archive.getinfo(f'{name}.SAFE/data/{member}')
        assert item.file_size < 6_000_000
        return xml(archive.read(item)), proof


def civil_chart(body, plan):
    assert sha256(plan).hexdigest() == PLAN_SHA
    assert '64°26,124' in body.decode('utf-8') and b'possible to anchor in 26 m' in body
    # Chart 1311 WGS84 ticks at x=1023 / 830, y=472 / 700. Public schematic point precision is limited.
    def ground(x, y):
        return (-50 - 16 / 60 + (x - 1023) * 12 / (193 * 3600),
                64 + (26 + 12 / 60) / 60 - (y - 472) * 6 / (228 * 3600))
    return {k: [ground(x, y), *(ground(x+dx, y+dy) for dx in (-24, 24) for dy in (-24, 24))]
            for k, (x, y) in CHART_POINTS.items()}


def headers(body):
    text = body.decode('ascii')
    for match in re.finditer(r'\{\s*"packet_version_number"', text):
        try:
            packet, _ = json.JSONDecoder().raw_decode(text, match.start())
        except json.JSONDecodeError:
            continue
        yield packet


def stamp(packet):
    return EPOCH + timedelta(seconds=packet['coarse_time'] - 18, microseconds=packet['fine_time'] * 1e6)


def ecef(points, height):
    lon, lat = np.deg2rad(points.T)
    ecc = .00669437999014
    n = 6378137. / np.sqrt(1 - ecc * np.sin(lat) ** 2)
    return np.column_stack(((n+height)*np.cos(lat)*np.cos(lon), (n+height)*np.cos(lat)*np.sin(lon),
                            (n*(1-ecc)+height)*np.sin(lat)))


def orbit(block, first_clock):
    nodes = [ET.fromstring(b) for b in re.findall(rb'<OSV>.*?</OSV>', block, re.S)]
    t = np.array([(datetime.fromisoformat(v.findtext('UTC')[4:]).replace(tzinfo=timezone.utc)
                   - first_clock).total_seconds() for v in nodes])
    assert t[0] < -20 and t[-1] > 20 and np.allclose(np.diff(t), 10, rtol=0, atol=1e-10)
    xyz = np.array([[float(v.findtext(axis)) for axis in ('X', 'Y', 'Z')] for v in nodes])
    speed = np.array([[float(v.findtext(axis)) for axis in ('VX', 'VY', 'VZ')] for v in nodes])
    return CubicHermiteSpline(t, xyz, speed), len(t)


def echo_blocks(start, edges, shape, num_samples, pulse):
    cy, cx = shape
    lo, hi = edges
    rows = list(range(start // cy, (start + N - 1) // cy + 1))
    cols = list(range(lo // cx, hi // cx + 1))
    if len(rows) * len(cols) > 6 or hi >= num_samples or lo < 0:
        raise ValueError('Geometry does not fit bounded positive echo selection')

    def chunk(pair):
        row, col = pair
        body, proof = fetch(RF + f'echo/c/{row}/{col}', 500_000)
        size = cy * cx * 8
        assert zstandard.frame_content_size(body) == size
        samples = zstandard.ZstdDecompressor().decompress(body, max_output_size=size)
        return pair, np.frombuffer(samples, '<c8').reshape(cy, cx), proof

    with ThreadPoolExecutor() as pool:
        blocks = list(pool.map(chunk, [(r, c) for r in rows for c in cols]))
    pieces = {key: data for key, data, _ in blocks}
    samples = np.block([[pieces[r, c] for c in cols] for r in rows])
    i, j = start - rows[0] * cy, lo - cols[0] * cx
    iq = samples[i:i+N, j:j+hi-lo+1].astype(np.complex128)
    assert np.isfinite(iq).all() and np.all(np.any(iq != 0, axis=1))
    time = np.arange(round(pulse['tx_pulse_length'] * FS)) / FS
    ref = np.exp(2j*np.pi*(pulse['tx_pulse_start_freq'] * time + .5*pulse['tx_ramp_rate'] * time**2)) / np.sqrt(len(time))
    compressed = fftconvolve(iq, ref[None, ::-1].conj(), axes=1, mode='valid')
    windowed = compressed * np.hanning(N)[:, None]
    rd = np.fft.fft(windowed, axis=0, norm='ortho')
    errors = [abs(np.vdot(ref, iq[r, c:c+len(time)])-compressed[r, c])
              for r, c in ((0, 0), (N//2, rd.shape[1]//2), (N-1, rd.shape[1]-1))]
    direct_error = float(max(errors) / abs(compressed).max())
    parseval = float(abs(np.sum(abs(rd)**2)/np.sum(abs(windowed)**2)-1))
    assert max(direct_error, parseval) < 1e-10
    return {'raw_echo_receipts': [proof for _, _, proof in blocks], 'complex_samples': iq.size,
            'nonzero_complex_samples': int(np.count_nonzero(iq)), 'iq_sha256': sha256(iq.astype('<c8').tobytes()).hexdigest(),
            'rd_shape': list(rd.shape), 'range_scalar_relative_error': direct_error, 'parseval_relative_error': parseval}


def run():
    jobs = {'cmr': (CMR, 16_384), 'manifest': (GRD + 'manifest.safe', 28_000),
            'annotation': (GRD + 'annotation/iw-hh.xml', 1_800_000), 'pilot': (PILOT, 30_000),
            'chart': (PLAN, 320_000), 'array': (RF + 'echo/zarr.json', 1024),
            'first_packet': (RF + 'zarr.json?f263_initial=1', 8192, (0, 8191)),
            'orbit_header': (ORBIT + '?f263_header=1', 8192, (0, 8191)),
            'orbit': (ORBIT + '?f263_orbit=2', 13001, (3896000, 3909000))}
    with ThreadPoolExecutor(max_workers=11) as pool:
        metadata = {key: pool.submit(fetch, *arg) for key, arg in jobs.items()}
        ins_job = pool.submit(auxiliary, INS)
        cal_job = pool.submit(auxiliary, CAL)
        resources = {key: job.result() for key, job in metadata.items()}
        ins, ip = ins_job.result()
        cal, cp = cal_job.result()
    body = {k: pair[0] for k, pair in resources.items()}
    assert b'<Mission>Sentinel-1A</Mission>' in body['orbit_header'] and b'<File_Type>AUX_POEORB</File_Type>' in body['orbit_header']
    item, = json.loads(body['cmr'])['feed']['entry']
    assert item['title'] == 'S1_191550_IW1_20240116T204636_HH_34BA-BURST'
    assert any('_052137_064D52_34BA' in link['href'] for link in item['links'])
    cmr_semantic = {key: item[key] for key in ('id', 'title', 'time_start', 'time_end', 'polygons',
                                             'orbit_calculated_spatial_domains', 'links')}
    outline = Polygon(np.fromstring(item['polygons'][0][0], sep=' ').reshape(-1, 2)[:, ::-1])
    lineage = {d.get('role'): d.get('name').rsplit('/', 1)[-1] for d in xml(body['manifest']).findall('.//resource')}
    assert (lineage['Level-0 Product'], lineage['AUX_CAL'], lineage['AUX_INS']) == tuple(x + '.SAFE' for x in (RAWSAFE, CAL[0], INS[0]))
    grd = xml(body['annotation'])
    assert [grd.findtext(f'adsHeader/{k}') for k in ('missionId', 'absoluteOrbitNumber', 'missionDataTakeId', 'polarisation')] == ['S1A', '52137', '413010', 'HH']
    replica, = [x.find('referenceReplica') for x in grd.findall('.//replicaInformation') if x.findtext('swath') == 'IW1']
    down, = [x.find('downlinkValues') for x in grd.findall('.//downlinkInformation') if x.findtext('swath') == 'IW1']
    assert replica.findtext('chirpSource') == 'Nominal'
    assert abs(float(down.findtext('rangeDecimation/samplingFrequencyAfterDecimation')) - FS) < 1e-5
    timing, = [x for x in ins.iter('internalCalibrationParams') if x.findtext('swath') == 'IW1' and x.findtext('polarisation') == 'HH']
    swath, = [x for x in ins.iter('swathParams') if x.findtext('swath') == 'IW1']
    table, = [x.find('azimuthAntennaPattern') for x in cal.iter('calibrationParams') if x.findtext('swath') == 'IW1' and x.findtext('polarisation') == 'HH']
    gain = np.fromstring(table.findtext('values'), sep=' ')
    assert len(gain) == int(table.find('values').get('count'))
    angle_grid = (np.arange(len(gain)) - len(gain)//2) * float(table.findtext('azimuthAngleIncrement'))
    gain -= gain.max()
    delay = float(ins.findtext('.//deltaTSuppr')) - float(replica.findtext('timeDelay')) - float(timing.findtext('swstBias'))
    tx_latch = float(ins.findtext('.//deltaTXLatch'))
    sweep = float(swath.findtext('radarParams/azimuthSteeringRate'))
    sites = civil_chart(body['pilot'], body['chart'])
    assert outline.is_valid and all(outline.covers(Point(p)) for points in sites.values() for p in points)
    first = next(headers(body['first_packet']))
    clk = stamp(first)
    start_cmr = datetime.fromisoformat(item['time_start'].replace('Z', '+00:00'))
    assert (first['swath_number'], first['range_decimation'], first['signal_type_name']) == (10, 8, 'echo')
    assert abs((clk-start_cmr).total_seconds()) < .002 and abs(float(down.findtext('pri'))-first['pri']) < 1e-12
    data = json.loads(body['array'])
    nrows, ncols = data['shape']
    assert data['data_type'] == 'complex64' and ncols == first['samples_per_line']
    spline, orbit_vectors = orbit(body['orbit'], clk)
    t = np.arange(nrows) * first['pri']
    dt = first['rank']*first['pri'] + first['swst']
    # Evaluate both the transmit and receive-centred clocks, plus chart and sea-height sensitivity.
    clocks = np.stack((t - first['rank']*first['pri'] - tx_latch, t - dt - tx_latch))
    sat = spline(clocks)
    speed = spline(clocks, 1)
    xyz = np.vstack([ecef(np.array(points), h) for points in sites.values() for h in (0, -40, 40)])
    direct = xyz[:, None, None, :] - sat
    ranges = np.linalg.norm(direct, axis=-1)
    los = np.einsum('aktd,ktd->akt', direct, speed)
    squint = np.rad2deg(np.arcsin(los / (ranges * np.linalg.norm(speed, axis=-1))))
    steer = sweep * (t - t[-1] / 2)
    pointing = np.array((-.05, 0.0, .05))
    values = np.interp(squint[..., None] - steer[None, None, :, None] - pointing,
                       angle_grid, gain, left=-200, right=-200)
    worst = values.min(axis=(0, 1, 3))
    quality = np.lib.stride_tricks.sliding_window_view(worst, N).min(axis=1)
    start = int(np.argmax(quality[first['rank']:])) + first['rank']
    selected = slice(start, start+N)
    ray = ranges[..., selected]
    spacing = C / (2*FS)
    indexes = (ray - C*(dt+delay)/2) / spacing
    margin = int(np.ceil(75 / spacing))
    edges = int(np.floor(indexes.min()))-margin, int(np.ceil(indexes.max()))+margin+round(first['tx_pulse_length']*FS)-1
    assert start + N < 740, 'Geometry moved past predeclared raw metadata range'
    packet_body, packet_proof = fetch(RF + 'zarr.json?f263_pulse_prefix=1', 1_300_000, (0, 1_299_999))
    exact = list(headers(packet_body))[selected]
    keys = ('rank', 'pri', 'swst', 'signal_type_name', 'swath_number', 'samples_per_line', 'rx_channel_id',
            'range_decimation', 'tx_ramp_rate', 'tx_pulse_length', 'tx_pulse_start_freq')
    assert len(exact) == N and all(all(p[key] == first[key] for key in keys) and not p['error_flag']
                                   and p['sync_marker_valid'] and p['pri_count'] == first['pri_count'] + start + i
                                   for i, p in enumerate(exact))
    packet_error = max(abs((stamp(p)-clk).total_seconds()-t[start+i]) for i, p in enumerate(exact))
    assert packet_error < 20e-6
    decoded = echo_blocks(start, edges, data['chunk_grid']['configuration']['chunk_shape'], ncols, first)
    output_sites = {}
    for i, name in enumerate(sites):
        point = xyz[i*15]

        def radial(s):
            return (point-spline(s)) @ spline(s, 1)

        root = brentq(radial, -10, 10)
        select = values[i*15:(i+1)*15, :, selected]
        output_sites[name] = {'inside_asf_footprint': True, 'zero_doppler_seconds_relative_to_first_packet': round(root, 6),
                              'minimum_model_gain_db_by_bias': np.round(select.min(axis=(0, 1, 2)), 5).tolist(),
                              'maximum_model_gain_db_by_bias': np.round(select.max(axis=(0, 1, 2)), 5).tolist()}
    receipts = {k: p for k, (_, p) in resources.items()}
    # CMR changes its feed issuance time on each request. Hash the scientific record separately.
    receipts['cmr']['scientific_fields_sha256'] = sha256(json.dumps(cmr_semantic, sort_keys=True).encode()).hexdigest()
    return {'public_metadata_receipts': receipts | {'aux_ins': ip, 'aux_cal': cp, 'exact_pulses': packet_proof},
            'asf_burst': item['title'], 'asf_id': item['id'], 'asf_nominal_utc': [item['time_start'], item['time_end']],
            'source_raw_product': RAWSAFE, 'rfinject_group': 3, 'raw_first_packet_utc': clk.isoformat(),
            'raw_array_shape': data['shape'], 'orbit_osvs': orbit_vectors, 'sampling_spacing_m': spacing,
            'instrument_delay_adjustment_s': delay, 'steering_deg_per_s': sweep,
            'selected_pulse_start': start, 'pulse_count': N, 'max_packet_clock_discrepancy_s': packet_error,
            'selected_packet_utc': [stamp(exact[0]).isoformat(), stamp(exact[-1]).isoformat()],
            'modeled_height_offsets_m': [0, -40, 40], 'modeled_azimuth_pointing_offsets_deg': pointing.tolist(),
            'best_common_window_minimum_model_gain_db': round(float(quality[start]), 6),
            'common_3db_64_pulse_support': bool(quality[start] >= -3),
            'echo_range_window_inclusive': list(edges), 'chart_figure_wgs84_locations': output_sites,
            'signal': decoded, 'independent_contemporaneous_vessels': 0, 'scorable_water_km2': 0}


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = run()
    with args.output.open('x', encoding='utf-8') as writer:
        writer.write(json.dumps(result, indent=2, allow_nan=False) + '\n')
