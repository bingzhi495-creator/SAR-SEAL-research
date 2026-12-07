"""Complete the registered E642 historic fixed-facility cohort with bounded public reads."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import requests
import numpy as np
import shapely

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / 'adriatic_static_geometry'
import sys
sys.path.insert(0, str(ORIGINAL))
import measure
import partial_static_rd

BUDGET = {'echo': 12_000_000, 'focused': 12_000_000, 'metadata': 24_000_000}
ORIGINAL_FILES = {'annotation_vh.xml', 'manifest.safe'}


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return sha256(data).hexdigest()


def check_static_assets(old, metadata, auxiliary):
    for row in metadata:
        for filename, field in (('annotation_vh.xml', 'annotation'), ('manifest.safe', 'manifest')):
            assert filename in ORIGINAL_FILES
            data = (old / row['product'] / filename).read_bytes()
            assert digest(data) == row[field]['sha256']
            assert len(data) == row[field]['official_size']
    bare, = {row['aux_instrument'] for row in metadata}
    ins = old / (bare + '_instrument.xml')
    assert digest(ins.read_bytes()) == auxiliary['instrument']['member_sha256']
    assert digest((old / auxiliary['precise_orbit']['file']).read_bytes()) == auxiliary['precise_orbit']['sha256']
    return ElementTree.parse(ins)


class PublicReader:
    def __init__(self, old, scratch):
        self.old = old
        self.scratch = scratch
        self.items = {}
        self.count = Counter()

    def local(self, path):
        root = self.scratch if path.is_relative_to(self.scratch) else self.old
        relative = path.relative_to(root)
        local = self.old / relative
        if local.resolve().is_relative_to(self.old.resolve()) and local.is_file():
            return local
        return None

    def __call__(self, url, path, br=None, size=None):
        if (url, br) in self.items:
            return self.items[url, br]
        category = 'metadata'
        if '/echo/c/' in url and path.suffix == '.zst':
            category = 'echo'
        if path.name.startswith('tile_'):
            category = 'focused'
        local = self.local(path)
        if local is not None:
            data = local.read_bytes()
            self.count[category + '_ordinary_cache_bytes'] += len(data)
        else:
            key = category + '_public_response_bytes'
            maximum = BUDGET[category] - self.count[key]
            cap = min(size if size is not None else 120000, maximum)
            if cap < 1 or (size is not None and size > cap):
                raise RuntimeError(f'{category} exceeds its fixed budget')
            headers = {'Accept-Encoding': 'identity'}
            if br:
                headers['Range'] = f'bytes={br[0]}-{br[1]}'
            with requests.get(url, headers=headers, timeout=(10, 22), stream=True,
                              auth=lambda req: req) as response:
                response.raise_for_status()
                if br and (response.status_code != 206 or
                           not response.headers.get('Content-Range', '').startswith(f'bytes {br[0]}-{br[1]}/')):
                    raise ValueError('HTTP byte range differs from the fixed scene request')
                data = response.raw.read(cap + 1, decode_content=True)
            if len(data) > cap:
                raise ValueError('HTTP response exceeds fixed request bounds')
            self.count[key] += len(data)
        if size is not None and len(data) != size:
            raise ValueError('Read byte count differs from the object plan')
        self.count[category + '_objects'] += 1
        self.items[url, br] = data
        return data


def geometry(metadata):
    _, _, pairs, domains, _ = measure.load_scopes()
    records = measure.registry(domains['burst_water'])
    grids = [measure.Grid(row) for row in metadata]
    sites = {}
    for i, (point, role) in enumerate(records):
        if not role:
            continue
        alternatives = [(grid, rc) for grid in grids if (rc := grid.center(point)) is not None]
        if not alternatives:
            continue
        g, rc = max(alternatives, key=lambda row: row[0].margin(row[1]))
        overview, llh, xyz = g.window(rc)
        sites[i] = {'grid': g, 'overview': overview, 'llh': llh, 'xyz': xyz}
    return pairs, domains, records, sites


def cohorts(pairs, domains, records, sites, orb, aux):
    choices = {}
    for header, annotation, _ in pairs:
        if header['shape'][0] < 1024 or header['ch'][0] < measure.N:
            continue
        middle = (header['first'] - measure.DAY).total_seconds() + (header['shape'][0] - 1) * header['packet']['pri'] / 2
        entries = {}
        for i, site in sites.items():
            if not annotation[6].covers(records[i][0]):
                continue
            dt, fs, origin, fc, _ = measure.physical(site['grid'], header['packet'], header['swath'], aux)
            cols, _ = measure.coordinates(site['xyz'], middle, orb, dt, fs, origin, fc)
            n = round(fs * header['packet']['tx_pulse_length'])
            if not ((cols >= 0) & (np.floor(cols) + 1 < header['shape'][1] - n + 1)).all():
                continue
            llh = site['llh']
            water = (
                shapely.intersects_xy(domains['burst_water'], llh[..., 0], llh[..., 1]) &
                shapely.intersects_xy(annotation[6], llh[..., 0], llh[..., 1])
            )
            if not water[7, 7] or np.sum(water & measure.RING) < 12:
                continue
            entries[i] = site | {'water': water}
        if entries:
            choices[header['i']] = (header, entries)
    return choices


def select(choices, orb, aux):
    used = set()
    plans = []
    while choices:
        group = min(choices, key=lambda i: (-len(set(choices[i][1]) - used), i))
        header, members = choices.pop(group)
        new = sorted(set(members) - used)
        if not new:
            break
        used.update(new)
        plan = measure.echo_plan(header, [members[i] for i in new], orb, aux)
        plan['selected'] = len(new)
        plans.append(plan)
    return plans, used


def audit(plan, reader):
    sizes = [plan['sizes'][i] for i in plan['files']]
    return {
        'echo_group': plan['h']['i'], 'swath': plan['h']['swath'], 'array_shape': plan['h']['shape'],
        'geometry_selected': plan['selected'], 'exact_packet_complete_windows': len(plan['sites']),
        'echo_blocks': len(sizes), 'echo_bytes': sum(sizes), 'aperture_seconds': plan['elapsed_s'],
        'median_geometry_steering_gap_hz': plan['discrepancy'],
    }


def stats(rows):
    arms = ('focused', 'signed', 'opposite', 'frequency_mean')
    matched = Counter()
    for row in rows:
        matched['both_positive' if row['signed'][0] > 0 and row['opposite'][0] > 0 else
                'signed_only' if row['signed'][0] > 0 else 'opposite_only' if row['opposite'][0] > 0 else
                'neither_positive'] += 1
    return {
        'same_support_windows': len(rows),
        'local_contrast': {
            arm: {'center': measure.point_stats([r[arm][0] for r in rows]),
                  'central_3x3_max': measure.point_stats([r[arm][1] for r in rows])}
            for arm in arms
        },
        'signed_center_above_opposite': sum(bool(r['signed'][0] > r['opposite'][0]) for r in rows),
        'signed_opposite_center_positivity': dict(matched),
    }


def lock(plans, used, reader):
    summary = [audit(p, reader) for p in plans]
    published = read(ORIGINAL / 'coverage.json')['registered_geometry_only_plans']
    assert len(used) == 22
    for old, new in zip(published, summary[:2]):
        assert old['selected_new'] == new['geometry_selected']
        assert old['actual_packet_range_windows'] == new['exact_packet_complete_windows']
        assert old['compressed_bytes'] == new['echo_bytes']
        assert old['shape'] == new['array_shape']
        assert old['swath'] == new['swath']
        assert np.isclose(old['median_geometry_steering_gap_hz'], new['median_geometry_steering_gap_hz'])
    assert sum(p['geometry_selected'] for p in summary[2:]) == 5
    return summary


def measure_all(plans):
    arms = {'original': [], 'extension': []}
    errors = []
    for k, plan in enumerate(plans):
        current, qa = measure.measure(plan)
        arms['original' if k < 2 else 'extension'].extend(current)
        errors.extend(qa)
    return arms, errors


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path)
    cli.add_argument('--preflight-only', action='store_true')
    args = cli.parse_args()
    meta = read(ORIGINAL / 'metadata.json')
    aux_reference = read(ORIGINAL / 'auxiliary.json')
    old = measure.PRIVATE
    aux = check_static_assets(old, meta, aux_reference)
    orb = measure.orbit()
    inputs = geometry(meta)
    pool = cohorts(*inputs, orb, aux)
    with TemporaryDirectory(prefix='e642-fixed-negative-') as temp:
        directory = Path(temp)
        reader = PublicReader(old, directory)
        measure.PRIVATE = directory
        measure.get = partial_static_rd.get = reader
        plans, used = select(pool, orb, aux)
        summary = lock(plans, used, reader)
        result = {'priority_scope': len(used), 'metadata_qualified_choices': len(summary),
                  'new_echo_byte_hard_cap': BUDGET['echo'], 'plans': summary,
                  'new_formal_full_sea_area_km2': 0, 'confirmed_nonship_scattering_points': None}
        assert sum(p['echo_bytes'] for p in summary[2:]) <= BUDGET['echo']
        args.output.write_text(json.dumps(result | {'status': 'preflight', 'reads': dict(reader.count)},
                                          indent=2, allow_nan=False) + '\n', encoding='utf-8')
        if args.preflight_only:
            return
        arms, errors = measure_all(plans)
        original_expected = read(ORIGINAL / 'signals.json')
        original_stats = stats(arms['original'])
        assert original_stats['same_support_windows'] == original_expected['windows_with_actual_same_site_signals']
        for name, arm in original_stats['local_contrast'].items():
            for stat, val in arm.items():
                assert val['above'] == original_expected['local_contrast'][name][stat]['above']
                assert np.isclose(val['median_db'], original_expected['local_contrast'][name][stat]['median_db'])
        result.update({
            'status': 'measured', 'reads': dict(reader.count), 'original_reproduced': original_stats,
            'extension': stats(arms['extension']), 'all_prioritized': stats(arms['original'] + arms['extension']),
            'max_direct_range_dot_and_parseval_relative_error': np.max(errors, axis=0).tolist(),
        })
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        print(result['extension'])


if __name__ == '__main__':
    main()

