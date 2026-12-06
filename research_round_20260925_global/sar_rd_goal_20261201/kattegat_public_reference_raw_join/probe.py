from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from io import StringIO
import json
from pathlib import Path
import runpy


REVISION = '5ed4f36d7d0c5636f98e80324232f99c917d6b9c'
ARCHIVE = f'https://raw.githubusercontent.com/esamoun/dark-vessel-detection/{REVISION}/'
COMMON = Path(__file__).resolve().parents[1] / 'sarfish_holdout_honduras_reference/probe.py'


def main():
    parser = ArgumentParser()
    parser.add_argument('ordinary_catalogue', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    api = runpy.run_path(COMMON)
    files = {'detections': ('docs/map/detections.geojson', 120_000),
             'fixed_structure_table': ('data/reference/fixed-structures.csv', 8_000),
             'external_reference_table': ('data/reference/anholt-structures.csv', 12_000),
             'structure_checks': ('docs/runs/structures-archive.json', 3_000)}
    with ThreadPoolExecutor(max_workers=len(files)) as executor:
        downloads = {key: executor.submit(api['public'], ARCHIVE + path, cap)
                     for key, (path, cap) in files.items()}
        raw = api['registry'](args.ordinary_catalogue)
        data = {key: future.result() for key, future in downloads.items()}
    detections = [item['properties'] for item in json.loads(data['detections'][0])['features']]
    dates = sorted({item['acquired_at'] for item in detections})
    scenes = {item['scene'] for item in detections}
    checks = json.loads(data['structure_checks'][0])['verification']['anholt']
    tables = {key: list(csv.DictReader(StringIO(data[key][0].decode('utf-8-sig'))))
              for key in ('fixed_structure_table', 'external_reference_table')}
    report = {'revision': REVISION,
              'download_receipts': {key: result[1] for key, result in data.items()},
              'detections': len(detections), 'author_status': dict(Counter(x['status'] for x in detections)),
              'scenes_with_detections': len(scenes), 'first_acquired_at': dates[0], 'last_acquired_at': dates[-1],
              'raw_registry_count': len(raw),
              'earliest_raw_start': min(api['parse'](name)[1] for name in raw),
              'latest_raw_stop': max(api['parse'](name)[2] for name in raw),
              'same_acquisition': api['compare_products'](scenes, raw),
              'structure_table_rows': {key: len(rows) for key, rows in tables.items()},
              'author_anholt_structure_checks': {key: checks[key] for key in ('published', 'registered', 'found', 'median_m', 'approximate')},
              'qualifying_native_rd_scoring_area_km2': 0, 'new_native_rd_reference_vessels': 0}
    with args.output.open('x', encoding='utf-8') as file:
        file.write(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
