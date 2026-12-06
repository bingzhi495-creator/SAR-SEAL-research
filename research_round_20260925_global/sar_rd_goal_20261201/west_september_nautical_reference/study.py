"""Join official 2020 Lagos water zones to the exact anonymous September alarm cohort."""

from argparse import ArgumentParser
from collections import Counter
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlencode
import json
import runpy
import subprocess

import numpy as np
from pyproj import Transformer
from shapely.geometry import Point, Polygon
from shapely.prepared import prep

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DAY = '20200910'
ROLES = ('tp', 'explicit_nonship', 'unmatched', 'duplicate', 'ignored')
ROLE_COUNTS = dict(zip(ROLES, [97, 5, 156, 0, 6]))
CELL_METERS = 20
SHIFTS = dict(native=(0, 0), east=(0, 300), west=(0, -300), north=(-300, 0), south=(300, 0))
NPA = 'https://nigerianports.gov.ng/'
NPA_UPLOAD = NPA + 'wp-content/uploads/'
IMO = ('https://wwwcdn.imo.org/localresources/en/OurWork/Security/Documents/'
       'Piracy%20monthly%20report%20September%202020.pdf')
CMR = 'https://cmr.earthdata.nasa.gov/search/granules.json?concept_id=G1939428191-ASF&page_size=1'
PDFS = dict(npa_01=NPA_UPLOAD + '2020/01/LAGOS-PILOTAGE-DISTRICT-NOTICE-01-OF-2020.pdf',
            npa_02=NPA_UPLOAD + '2020/02/Scanned-Documents.pdf',
            npa_03=NPA_UPLOAD + '2020/02/NOTICE-03-OF-2020.pdf',
            npa_07=NPA_UPLOAD + '2020/06/Notice-07-of-2020.pdf', imo_month=IMO)


def dms(d, m, s):
    return d + m / 60 + s / 3600


def coordinate(north, east):
    return dms(*east), dms(*north)


def sources():
    """Read only official archive receipts. No downloaded body is saved."""
    media = NPA + 'wp-json/wp/v2/media?' + urlencode({
        'after': '2020-09-01T00:00:00', 'before': '2020-09-30T23:59:59', 'per_page': 100,
        'media_type': 'application', '_fields': 'date,source_url,title',
    })
    records = {}
    native = None
    for name, url in dict(**PDFS, official_media=media, cmr=CMR).items():
        command = ['curl.exe', '-fsSL', '--max-time', '20', '--max-filesize', '1500000', url]
        raw = subprocess.run(command, check=True, capture_output=True).stdout
        if not 0 < len(raw) <= 1_500_000:
            raise ValueError('Unexpected public response size')
        rec = dict(url=url, body_bytes=len(raw), sha256=sha256(raw).hexdigest())
        if name in PDFS and not raw.startswith(b'%PDF'):
            raise ValueError('Expected an official PDF')
        if name == 'official_media':
            media_rows = json.loads(raw)
            rec['document_count'] = len(media_rows)
            rec['dated_ship_position_or_log_titles'] = sum(
                any(q in rec['title']['rendered'].lower() for q in
                    ('shipping position', 'ship movement', 'vessel schedule', 'ship journal', 'port call'))
                for rec in media_rows)
        if name == 'cmr':
            native, = json.loads(raw)['feed']['entry']
        records[name] = rec
    return records, native


def charts(projection):
    def point(north, east):
        return Point(projection.transform(*coordinate(north, east)))

    corners = [((6, 23, 15), (3, 15, 0)), ((6, 23, 15), (3, 21, 12)),
               ((6, 20, 0), (3, 19, 54)), ((6, 20, 0), (3, 15, 0))]
    return dict(active_2020_anchorage=Polygon([point(*corner) for corner in corners]),
                cancelled_old_anchorage=point((6, 17, 30), (3, 12, 0)).buffer(2.5 * 1852),
                meridian_turn=point((6, 26, 5.87), (3, 23, 55.81)).buffer(814 / 2),
                apapa_turn=point((6, 25, 50.19), (3, 21, 59.31)).buffer(510 / 2),
                tincan_turn=point((6, 25, 49.52), (3, 20, 4.39)).buffer(390 / 2))


def relative_cells(polygon, support):
    west, south, east, north = polygon.bounds
    first, last = support.cells(np.array([[west, north], [east, south]]))
    rows, columns = np.mgrid[first[0]:last[0]+1, first[1]:last[1]+1]
    grid = np.column_stack((rows.ravel(), columns.ravel()))
    centers = support.origin + CELL_METERS * (grid[:, ::-1] + .5) * [1., -1.]
    prepared = prep(polygon)
    return grid[np.array([prepared.covers(Point(center)) for center in centers])]


def by_role(cells, labels):
    totals = Counter(labels[tuple(x)] for x in cells if tuple(x) in labels)
    return dict(zip(ROLES, (totals[item] for item in ROLES)))


def compare(cells, support, labels):
    places = {name: cells + displacement for name, displacement in SHIFTS.items()}
    available = {name: support.contains(values, 'full') for name, values in places.items()}
    result = dict(nominal_geometric_cells=len(cells), per_arm={}, paired_common_support={})
    for name, points in places.items():
        active = available[name]
        result['per_arm'][name] = dict(observed_cells=int(active.sum()), roles=by_role(points[active], labels))
        if name == 'native':
            continue
        paired = active & available['native']
        result['paired_common_support'][name] = dict(cells=int(paired.sum()),
                                                    native=by_role(cells[paired], labels),
                                                    shifted=by_role(points[paired], labels))
    common = np.logical_and.reduce(list(available.values()))
    result['five_arm_shared'] = dict(cells=int(common.sum()),
                                    roles={name: by_role(row[common], labels) for name, row in places.items()})
    return result


def event(scene, support, forward, labels):
    """The incident itself is dated September 8 in the IMO table, including UTC."""
    position = coordinate((5, 53, 0), (3, 17, 0))
    location = np.asarray(forward.transform(*position))
    footprint = np.asarray([float(x) for x in scene['polygons'][0][0].split()]).reshape(-1, 2)
    window = [datetime.fromisoformat(scene[field].replace('Z', '+00:00')) for field in ('time_start', 'time_end')]
    time = datetime.fromisoformat('2020-09-08T05:30:00+00:00')
    distance = max((window[0]-time).total_seconds(), (time-window[-1]).total_seconds(), 0.)
    disk = Point(location).buffer(200)
    cells = relative_cells(disk, support)
    observed = support.contains(cells, 'full')
    return dict(official_overpass_utc=[t.isoformat() for t in window],
                incident_lead_seconds=distance, inside_nominal_cmr=Polygon(footprint[:, ::-1]).covers(Point(position)),
                valid_200m_cells=int(observed.sum()), nominal_200m_cells=len(cells),
                nearby_alarm_roles=by_role(cells[observed], labels), passed_time_requirement=distance <= 300)


def run(project, data):
    network, scene = sources()
    assert scene['id'] == 'G1939428191-ASF'
    exact = runpy.run_path(str(PUBLIC / 'west_mixed_exact_cross_track_replay/study.py'))
    phases, all_frames, _ = exact['replay'](project, data, HERE / 'absent_cross_track_scratch')
    historical = phases['historical']
    frame = all_frames['historical'][DAY]
    labels = dict(zip(map(tuple, frame['calls'][:, 1:]), frame['role']))
    assert len(labels) == 264 and dict(Counter(labels.values())) == {k: v for k, v in ROLE_COUNTS.items() if v}
    support_type = runpy.run_path(str(PUBLIC / 'west_facility_conditional/catalog.py'))['Support']
    support = support_type(data, DAY, frame['origin'])
    assert support.contains(np.asarray(list(labels), dtype=int), 'full').all()
    projection = Transformer.from_crs(4326, 32600 + frame['zone'], always_xy=True)
    output = {key: compare(relative_cells(polygon, support), support, labels)
              for key, polygon in charts(projection).items()}
    return dict(baseline=historical['baseline'], official_source_receipts=network, cohort=ROLE_COUNTS,
                ordinary_coherence_public_bytes=historical['coherence_public_bytes'], chart_zones=output,
                dated_imo_incident=event(scene, support, projection, labels), positions_persisted=False,
                newly_confirmed_identities=0, new_radar_waveform_bytes=0, formal_scored_area_km2=0)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    parser.add_argument('data', type=Path)
    args = parser.parse_args()
    receipt = run(args.project.resolve(), args.data.resolve())
    (HERE / 'results.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n', encoding='utf8')
