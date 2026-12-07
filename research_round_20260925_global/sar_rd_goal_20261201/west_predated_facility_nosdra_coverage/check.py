"""Check the pre-overpass NOSDRA snapshot against actual West 20 m geometry only."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
import requests
from shapely.geometry import Point, Polygon


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / 'west_dated_fixed_catalog'))
from catalog_audit import mask_query, ordinary, origin, read
from audit import utm

LAYER = ('https://services6.arcgis.com/C0HVLQJI37vYnazu/arcgis/rest/services/'
         'NOSDRA_Oil_Spill_Monitor_data_from_1994_to_march_2019/FeatureServer/0')
ITEM = 'https://www.arcgis.com/sharing/rest/content/items/671d55d9eed14b42b9f639f48ec5d1a7'
CMR = 'https://cmr.earthdata.nasa.gov/search/granules.json'
SCENES = {'20200824': 'G1931455982-ASF', '20200910': 'G1939428191-ASF'}
WHERE = ("Status IN ('confirmed','reviewed') AND (UPPER(Site_Locat) LIKE '%OFFSHORE%' "
         "OR UPPER(Site_Locat) LIKE '%PLATFORM%' OR UPPER(Site_Locat) LIKE '%JACKET%')")
EXPLICIT_PLATFORM = re.compile(r'\bplatform\b', re.I)
PLAUSIBLE_POINT_TYPE = {'mf', 'Floating or Production or Storage TankoRigae  or Offloading PipelineaTank Farmorms'}
RADII = (50, 120, 200)
MAX_BYTES = 80_000


def request(url, **args):
    with requests.get(url, params=args, timeout=(7, 20), stream=True) as result:
        result.raise_for_status()
        body = result.raw.read(MAX_BYTES + 1, decode_content=True)
        if len(body) > MAX_BYTES:
            raise ValueError('Public metadata exceeded the response budget')
        provenance = dict(url=url, params=args, http=result.status_code, bytes=len(body),
                          sha256=sha256(body).hexdigest(), http_last_modified=result.headers.get('Last-Modified'))
    payload = json.loads(body)
    if payload.get('error') or payload.get('exceededTransferLimit'):
        raise ValueError('Expected a complete ArcGIS response')
    return payload, provenance


def utc(value):
    return datetime.fromtimestamp(value / 1000, timezone.utc).isoformat()


def footprint(concept_id):
    response, source = request(CMR, concept_id=concept_id)
    (entry,) = response['feed']['entry']
    assert entry['id'] == concept_id
    coordinates = [float(value) for value in entry['polygons'][0][0].split()]
    return Polygon(zip(coordinates[1::2], coordinates[::2])), source, entry['time_start']


def radii_counts(xy, grid_origin, mask):
    col, row = np.floor((xy - grid_origin) / [20, -20]).astype(int)
    indices = np.arange(-11, 12)
    columns, rows = np.meshgrid(col + indices, row + indices)
    locations = grid_origin + 20 * np.column_stack((columns.ravel() + .5, -rows.ravel() - .5))
    distances = np.linalg.norm(locations - xy, axis=1)
    valid = mask(locations)
    disks = []
    for radius in RADII:
        inside = distances <= radius
        size = int(inside.sum())
        support = int((valid & inside).sum())
        assert size > 0
        disks.append((support, size))
    return disks


def aggregate(rows, support, indices):
    stats = [support[i] for i in indices]
    return dict(records=len(indices),
                reports_with_dated_joint_investigation=sum(rows[i]['attributes']['JIV_Date'] is not None for i in indices),
                geometry_centres_inside_measured=sum(mark for mark, _ in stats),
                source_facility_types_at_measured_centres=dict(Counter(
                    str(rows[i]['attributes']['Type_of_Fa']).strip() or 'blank'
                    for i in indices if support[i][0])),
                disks={str(radius): dict(any_measured=sum(geo[j][0] > 0 for _, geo in stats),
                                         centre_and_at_least_90percent_measured=sum(
                                             mark and 10 * geo[j][0] >= 9 * geo[j][1] for mark, geo in stats))
                       for j, radius in enumerate(RADII)})


def run(data):
    item, item_source = request(ITEM, f='json')
    layer, layer_source = request(LAYER, f='json')
    assert item['access'] == 'public' and layer['serviceItemId'] == item['id']
    assert max(utc(item['modified']), utc(layer['editingInfo']['dataLastEditDate'])) < '2020-07-19'
    scenes = {day: footprint(concept_id) for day, concept_id in SCENES.items()}
    limits = [result[0].bounds for result in scenes.values()]
    search = [min(row[0] for row in limits), min(row[1] for row in limits),
              max(row[2] for row in limits), max(row[3] for row in limits)]
    tree, source = request(LAYER + '/query', f='json', where=WHERE,
                           geometry=','.join(map(str, search)), geometryType='esriGeometryEnvelope',
                           inSR=4326, outSR=4326,
                           outFields='FID,Status,Incident_D,Report_Dat,Type_of_Fa,Site_Locat,JIV_Date',
                           orderByFields='FID', resultRecordCount=1000, returnGeometry='true')
    rows = tree['features']
    assert len({row['attributes']['FID'] for row in rows}) == len(rows)
    coords = [(row['geometry']['x'], row['geometry']['y']) for row in rows]
    positions = np.column_stack(utm(*np.array(coords).T))
    # A named platform with a dated investigation is a candidate point only.
    # Its spill geometry still does not locate a verified structural centre.
    candidates = [i for i, row in enumerate(rows) if (
        row['attributes']['Type_of_Fa'] in PLAUSIBLE_POINT_TYPE
        and EXPLICIT_PLATFORM.search(row['attributes']['Site_Locat'])
        and row['attributes']['JIV_Date'] is not None
        and utc(row['attributes']['JIV_Date']) < '2020-07-19')]
    results = {}
    for day, (outline, cmr_source, acquisition) in scenes.items():
        with np.load(ordinary(data / 'paired_dense_teacher' / f'{day}_calls.npz'), allow_pickle=False) as archive:
            grid_origin = origin(data, day, archive['ordinary'])
        mask = mask_query(data, day, grid_origin)
        centres = mask(positions)
        support = [(bool(mark), radii_counts(xy, grid_origin, mask)) for xy, mark in zip(positions, centres)]
        nominal = [i for i, ll in enumerate(coords) if outline.covers(Point(*ll))]
        qualifying_nominal = [i for i in candidates if i in nominal]
        results[day] = {
            'cmr': cmr_source, 'utc_from': acquisition,
            'source_actual_search_cells': read(data / 'dense_later_replay' / day / 'grid.json')['cells'],
            'all_snapshot_records': aggregate(rows, support, range(len(rows))),
            'inside_official_nominal_polygon': aggregate(rows, support, nominal),
            'named_platform_with_point_like_type_and_joint_investigation_nominal':
                aggregate(rows, support, qualifying_nominal),
        }
    return dict(item=item_source, feature_layer=layer_source, incident_query=source,
                item_public_flag=True, item_created_utc=utc(item['created']),
                item_modified_utc=utc(item['modified']), data_last_edited_utc=utc(layer['editingInfo']['dataLastEditDate']),
                selected_regional_records=len(rows), named_platform_point_candidates=len(candidates),
                by_date=results, documented_2020_operating_or_in_place_interval=0,
                independent_structure_truth_promoted=0, new_independently_attributed_alarms=0,
                exact_current_alarm_list_read=False, legacy_candidate_array_read_for_grid_origin=True,
                waveform_bytes_read=0, formal_confirmation_scored=False)


def substantive(output):
    return {key: ({day: {k: v for k, v in row.items() if k != 'cmr'} for day, row in value.items()}
                  if key == 'by_date' else value)
            for key, value in output.items() if key not in ('item', 'feature_layer', 'incident_query')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=PUBLIC.parent)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    result = run(args.data)
    path = HERE / 'receipt.json'
    if args.verify:
        original = json.loads(path.read_text(encoding='utf-8'))
        assert substantive(result) == substantive(original)
        assert result['incident_query']['sha256'] == original['incident_query']['sha256']
    else:
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
