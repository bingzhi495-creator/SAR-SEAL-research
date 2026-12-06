"""Replay the public Long Beach lock and test independent fixed chart references."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import runpy
from urllib.parse import urlsplit

import fitz
import numpy as np
from pyproj import Geod
import requests
from scipy.spatial.distance import cdist
import shapely

from gec import from_stac


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
RADII = (15, 24, 50, 120, 200)
SHAMS = {'east': (120, 0), 'west': (-120, 0), 'north': (0, 120), 'south': (0, -120)}
PORT_SLUG = '/getmedia/3c02dc3f-01d1-4944-8d4d-40aaedf973a5/Port-of-Los-Angeles-Container-Vessel-Activity-Summary-2025'
PORT_PDF = 'https://kentico.portoflosangeles.org' + PORT_SLUG


def match_rows(positions, refs, assign):
    distance = cdist(positions, refs)
    return {'alarms': len(positions), 'references': len(refs),
            'matches_by_radius_m': {str(r): assign(distance, r) for r in RADII}}


def references(chart, stac, old, new):
    geod = Geod(ellps='WGS84')
    bounds = ','.join(map(str, stac.buffer(.00025).bounds))
    chart_layers = (1, 3, 11, 26, 56)
    with ThreadPoolExecutor(max_workers=len(chart_layers)) as thread:
        tasks = [thread.submit(chart['chart_layer'], layer, bounds) for layer in chart_layers]
        replies = [task.result() for task in tasks]
    official = [p for chunk, _ in replies for p in chunk if p[3] <= '20250202']
    found = []
    for key, (x, y, role, name, _) in new.items():
        if role != 'fixed_structure' or key not in old or not stac.covers(shapely.Point(x, y)):
            continue
        a, b, previous_role, previous_name, _ = old[key]
        if previous_role != role or name.casefold() != previous_name.casefold():
            continue
        if geod.inv(x, y, a, b)[2] > 15:
            continue
        if any(geod.inv(x, y, a, b)[2] <= 15 for a, b, _, _ in official):
            found.append((x, y))
    return np.asarray(found).reshape(-1, 2), [source for _, source in replies]


def port_document():
    attempts = []
    for domain in ('kentico.portoflosangeles.org', 'portoflosangeles.org'):
        url = 'https://' + domain + PORT_SLUG
        for suffix in ('', '.pdf'):
            path = url + suffix
            for proxy in (True, False):
                with requests.Session() as ses:
                    ses.trust_env = proxy
                    ses.auth = lambda request: request
                    try:
                        with ses.get(path, stream=True, timeout=(4, 6)) as response:
                            code = response.status_code
                            entry = {'url': path, 'standard_network': proxy, 'status': code,
                                     'reported_bytes': response.headers.get('Content-Length')}
                            attempts.append(entry)
                            if code != 200:
                                continue
                            head = response.raw.read(5)
                            if head != b'%PDF-':
                                entry['checked_PDF_signature'] = False
                                continue
                            body = head + response.raw.read((3 << 20) - 4)
                            if len(body) > (3 << 20):
                                entry['exceeds_cap'] = True
                                continue
                            with fitz.open(stream=body, filetype='pdf') as document:
                                days = ('1/31/2025', '2/2/2025', '2/3/2025', '8/15/2025')
                                calendar = dict.fromkeys(days, 0)
                                for page in document:
                                    content = page.get_text()
                                    for day in days:
                                        short = day.removesuffix('20' + day[-2:]) + day[-2:]
                                        calendar[day] += sum(line.strip() in (day, short)
                                                             for line in content.splitlines())
                                return {'attempts': attempts, 'pdf_bytes': len(body), 'sha256': sha256(body).hexdigest(),
                                        'pages': len(document), 'exact_date_lines': calendar,
                                        'event_reference_rows_accepted': 0}
                    except requests.RequestException as error:
                        attempts.append({'url': path, 'standard_network': proxy, 'error_type': type(error).__name__})
    return {'attempts': attempts, 'pdf_bytes': 0, 'event_reference_rows_accepted': 0}


def main():
    replay_path = PUBLIC / 'long_beach_feb02_static_rd_blind_replay'
    replay = runpy.run_path(str(replay_path / 'study.py'))
    chart = runpy.run_path(str(PUBLIC / 'long_beach_independent_chart_scope/probe.py'))
    ref = replay['reference']
    config = ref.read(ref.PRIOR_MASK)
    with ThreadPoolExecutor(max_workers=4) as thread:
        work = thread.submit(replay['measurement'], config)
        lists = [thread.submit(chart['light_list'], year) for year in (2024, 2025)]
        port = thread.submit(port_document)
        report, domain, ranks, stac, wgs = work.result()
        old, current = [item.result() for item in lists]
        public_ll, enc = references(chart, stac, old[0], current[0])
        port_result = port.result()
    original = json.loads((replay_path / 'lock.json').read_text(encoding='utf-8-sig'))
    for key in ('anonymous_content_lock', 'actual_common_area_km2', 'actual_common_cells', 'waveform_bytes',
                'times', 'etag', 'candidates'):
        if original[key] != report[key]:
            raise ValueError(f'Historical public replay changed: {key}')
    full_refs = np.column_stack(wgs.transform(*public_ll.T))
    core_refs = full_refs[shapely.covers(domain, shapely.points(full_refs))]
    if len(full_refs) != 3 or len(core_refs) != 2:
        raise ValueError('Historical eligible reference count changed')
    focused = from_stac(config['stac'], ranks, wgs)
    results = {}
    for arm, values in ranks.items():
        positions = values[values[:, 0] >= 4, 1:3]
        shifts = {}
        for tag, delta in SHAMS.items():
            moved = positions + delta
            in_domain = shapely.covers(domain, shapely.points(moved))
            shifts[tag] = match_rows(moved[in_domain], core_refs, replay['match'])
        results[arm] = {'actual_observed': match_rows(positions, core_refs, replay['match']),
                        'across_boundary_nominal': match_rows(positions, full_refs, replay['match']),
                        'in_mask_sham_120m': shifts}
    amount = report['candidates']['true']['z4']
    output = {'protocol_sha256': sha256((HERE / 'PROTOCOL_ZH.md').read_bytes()).hexdigest(),
              'replay': {key: report[key] for key in ('anonymous_content_lock', 'times', 'etag',
                          'actual_common_area_km2', 'actual_common_cells', 'waveform_bytes', 'candidates')},
              'chart_sources': {'2024': old[1], '2025': current[1], 'dated_NOAA_ENC': enc}, 'matches': results,
              'port_of_los_angeles_aggregate_availability': port_result, 'same_capture_GEC': focused, 'decoded_reference_rows_written': 0,
              'new_assessable_ship_rows': 0, 'formal_scored_km2': 0,
              'unknown_primary_alarms': amount, 'confirmed_nonship_lower': 0,
              'primary_false_alarm_numerical_upper': amount,
              'local_unknown_as_all_false_upper_per_1000_km2': amount * 1000 / report['actual_common_area_km2']}
    print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
