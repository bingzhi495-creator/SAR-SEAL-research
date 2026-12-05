"""Cross-burst IW2 header geometry and DOI/official AIS anonymous admission."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import shapely
from shapely.geometry import Polygon, Point
from shapely.ops import transform, unary_union


GROUPS = tuple(range(3, 34, 3))
ANCHOR = 33
BASE = ('https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/'
        's1a-iw-raw-s-vh-20240403t052434-20240403t052507-053265-0674b9.zarr')
CATALOG = dict(collection_concept_id='C2709161906-ASF',
               temporal='2024-04-03T05:24:29Z,2024-04-03T05:25:12Z',
               bounding_box='8,52,18,60', page_size=200)
HEADER_SIZE = 1_550_000
SCALES = (500, 250)


def roster(src):
    raw, receipt = src.read(src.CMR, 1_800_000, params=CATALOG)
    entries = json.loads(raw)['feed']['entry']
    found = {}
    for item in entries:
        name = item['title'].split('_')
        if name[2] != 'IW2' or name[4] != 'VH' or not any('_053265_0674B9_' in row['href'] for row in item['links']):
            continue
        number = 3 * (int(name[1]) - 359436)
        if number not in GROUPS:
            continue
        if number in found:
            raise ValueError(f'Duplicate exact IW2 CMR match: {number}')
        polygons = [Polygon(np.fromstring(s, sep=' ').reshape(-1, 2)[:, ::-1])
                    for part in item['polygons'] for s in part]
        polygon = unary_union(polygons)
        if not polygon.is_valid:
            raise ValueError('Invalid exact CMR geometry')
        found[number] = (item['id'], item['title'], src.sec(item['time_start']), polygon)
    if set(found) != set(GROUPS) or found[ANCHOR][0] != 'G2918401293-ASF':
        raise ValueError('Changed exact IW2 CMR inventory or sequence anchor')
    return found, receipt


def array_window(src, geo, group, catalog_start, calibration):
    folder = f'{BASE}/burst_{group}/'
    raw, shape_proof = src.read(folder + 'echo/zarr.json', 4200)
    meta = json.loads(raw)
    h, w = meta['shape']
    cy, cx = meta['chunk_grid']['configuration']['chunk_shape']
    if h < 1500 or cy < 64 or meta['data_type'] != 'complex64' or meta['zarr_format'] != 3:
        raise ValueError('Unexpected complete IW2 array layout')
    row = (h // 2) // cy
    first_row = row * cy + (cy - 64) // 2
    end_row = first_row + 64
    blob, packet_proof = src.read(folder + 'zarr.json', HEADER_SIZE, prefix=HEADER_SIZE)
    headers = src.packets(blob, end_row)
    selected = headers[first_row:end_row]
    q = selected[0]
    terms = ('range_decimation', 'tx_pulse_length', 'tx_pulse_start_freq', 'tx_ramp_rate',
             'swst', 'pri', 'rank', 'swath_number', 'samples_per_line')
    if (q['swath_number'], q['range_decimation'], q['samples_per_line']) != (11, 11, w):
        raise ValueError('Wrong published native IW2 packet triplet')
    if any(any(k[t] != q[t] for t in terms) or k['pri_count'] != q['pri_count'] + i
           or not k['sync_marker_valid'] or k['error_flag'] or k['signal_type_name'] != 'echo'
           for i, k in enumerate(selected)):
        raise ValueError('Non-contiguous or unstable chosen 64 IW2 pulse fields')
    first = headers[0]['coarse_time'] - src.GPS_AT_EPOCH + headers[0]['fine_time']
    times = np.array([x['coarse_time'] - src.GPS_AT_EPOCH + x['fine_time'] for x in selected])
    if abs(first - catalog_start) > .002 or np.max(abs(np.diff(times) - q['pri'])) > 1/65536:
        raise ValueError('RAW/CMR burst start or sample clocks failed agreement')
    fs = calibration['fs']
    dr = geo.C / (2 * fs)
    bins = w - round(q['tx_pulse_length'] * fs) + 1
    delta = calibration['suppression_s'] - calibration['source_replica_s'] - calibration['swst_bias_s']
    origin = q['rank'] * q['pri'] + q['swst']
    result = dict(time=times, tx_time=times-q['rank']*q['pri'], alternate_tx_time=times-origin,
                  nominal_r0=geo.C*(origin+delta)/2, r0=geo.C*origin/2,
                  range_axis=(dr, (bins-2)*dr), center_timing=first+(h-1)*q['pri']/2)
    details = dict(array_shape=[h,w], chunk_shape=[cy,cx], rows=[first_row,end_row],
                   fast_time_objects_if_read_entire_window=(w+cx-1)//cx, first_utc=src.iso(first),
                   first_last_window_utc=[src.iso(times[0]),src.iso(times[-1])],
                   cmr_raw_first_delta_ms=1000*(first-catalog_start), range_bins=bins,
                   public_metadata=[shape_proof, packet_proof])
    return result, details


def rank_cover(whole, scale):
    cells = set(whole[ANCHOR][scale])
    remaining = set(GROUPS) - {ANCHOR}
    curve = []
    while remaining:
        n = min(remaining, key=lambda i: (-len(whole[i][scale]-cells), i))
        gain = len(whole[n][scale] - cells)
        cells.update(whole[n][scale])
        remaining.remove(n)
        curve.append(dict(group=n, new_km2=gain*scale*scale/1e6, total_km2=len(cells)*scale*scale/1e6))
    return curve


def xy_in_cells(e, n, scale, cells):
    return (int(np.floor(e/scale)), int(np.floor(n/scale))) in cells


def ocean_cells(poly, ocean, geo):
    footprint = transform(geo.equal_area, shapely.segmentize(poly, .01))
    if footprint.intersection(ocean).is_empty:
        return {s:set() for s in SCALES}
    return {s:{tuple(x) for x in geo.grid(poly,ocean,s)} for s in SCALES}


def associate(align, tracks, times, polies, nominal_water, conditional, geo, sides, timing_shift):
    sets = {}
    for group in GROUPS:
        values = {name:set() for name in ('nominal_burst', 'nominal_water500', 'nominal_water250')}
        values.update({f'beam6_{s}':set() for s in conditional.get(group,{})})
        for key, track in tracks.items():
            position, _ = align.track_position(track, times[group] + timing_shift, sides)
            if position is None or not polies[group].covers(Point(position)):
                continue
            values['nominal_burst'].add(key)
            e, n = geo.equal_area(*position)
            for scale in SCALES:
                if xy_in_cells(e, n, scale, nominal_water[group][scale]):
                    values[f'nominal_water{scale}'].add(key)
                if scale in conditional.get(group,{}) and xy_in_cells(e, n, scale, conditional[group][scale]):
                    values[f'beam6_{scale}'].add(key)
        sets[group] = values
    counts = {k: {name:len(v) for name,v in obs.items()} for k,obs in sets.items()}
    union = {}
    for key in ('nominal_burst','nominal_water500','nominal_water250','beam6_500','beam6_250'):
        others = set.union(set(), *(obs.get(key, set()) for k,obs in sets.items() if k != ANCHOR))
        anchor = sets[ANCHOR].get(key, set())
        union[key] = dict(others_unique=len(others), anchor_unique=len(anchor), total_unique=len(others|anchor),
                          additional_vs_anchor=len(others-anchor), shared_with_anchor=len(others&anchor))
    return dict(counts=counts, union=union)


def run(project, archive, output, ocean_cache, grid30):
    for folder in ('denmark_april_iw2_geometry','denmark_measured_center_ais'):
        sys.path.insert(0,str(project/folder))
    import measure_iw2 as iw2
    import align_ais as align

    src, geo = iw2.src, iw2.geo
    old = json.loads((project/'denmark_april_iw2_geometry/geometry.json').read_bytes())
    calibration = old['production']
    angle = {int(k):v for k,v in calibration['antenna_db_angle_degrees'].items()}
    mapped, catalogue_receipt = roster(src)
    polies = {k:row[3] for k,row in mapped.items()}
    bounds = unary_union(list(polies.values())).bounds
    ocean, ocean_receipt = geo.load_ocean(ocean_cache, bounds)
    nominal = {k:ocean_cells(poly,ocean,geo) for k,poly in polies.items()}
    ranking = {s:rank_cover(nominal,s) for s in SCALES}

    windows, metadata, failures = {}, {}, {}
    with ThreadPoolExecutor(6) as pool:
        futures = {k:pool.submit(array_window,src,geo,k,mapped[k][2],calibration) for k in GROUPS if k != ANCHOR}
        orbit_job = pool.submit(src.orbit)
        for group, future in futures.items():
            try:
                windows[group], metadata[group] = future.result()
            except Exception as err:
                failures[group] = f'{type(err).__name__}: {err}'[:240]
        try:
            orbit, orbit_receipt = orbit_job.result()
        except Exception as err:
            orbit, orbit_receipt = None, {"read_failed": type(err).__name__}

    anchor_grid = dict()
    reference = json.loads((project/'denmark_april_iw2_focused_reference/grid500_common_minus6.json').read_bytes())
    anchor_grid[500] = {(int(e//500),int(n//500)) for e,n in reference['centers_6933']}
    conditional = {ANCHOR:anchor_grid}
    conditional_area = {ANCHOR:{500:4.5,250:None}}
    if orbit is not None:
        config = dict(orbit=orbit,sweep=calibration['sweep_deg_s'])
        for group, window in windows.items():
            conditional[group], conditional_area[group] = {}, {}
            for scale in SCALES:
                geometry, metrics = geo.support(np.asarray(sorted(nominal[group][scale]),dtype=int).reshape(-1,2),
                                                scale,window,config,angle)
                conditional[group][scale] = geometry['beam6_all_offsets']
                conditional_area[group][scale] = metrics['area_km2']['beam6_all_offsets']

    epoch = src.EPOCH.timestamp()
    anchor_window = [datetime.fromisoformat(x).timestamp() for x in old['window']['first_last_utc']]
    times = {ANCHOR:sum(anchor_window)/2}
    span = 1.065705
    for group in GROUPS[:-1]:
        w = windows.get(group)
        times[group] = epoch + (float(np.mean(w['time'][[0,-1]])) if w else mapped[group][2] + span/2)

    official = json.loads((project/'denmark_april_iw2_focused_reference/official_reference.json').read_bytes())['archive']
    if archive.is_symlink() or archive.name != 'aisdk-2024-04-03.zip' or archive.stat().st_size != official['sum_bytes_official_archive']:
        raise ValueError('Not the previously verified standalone official AIS daily ZIP')

    def local_source(remote, member, receipt):
        if f'{member.CRC:08x}' != official['crc32_of_public_csv']:
            raise ValueError('Public maritime day archive index changed')
        receipt['used_matching_local_zip'] = True
        yield from align.local_chunks(archive, member, remote.length)

    ais_no_proxy = ','.join(filter(None, (os.environ.get('NO_PROXY'), 's3.eu-central-1.amazonaws.com')))
    with patch.dict(os.environ, NO_PROXY=ais_no_proxy), patch.object(align,'remote_chunks',local_source):
        tracks, ais = align.census('20240403',times,bounds,None)
    cohort = {s:associate(align,tracks,times,polies,nominal,conditional,geo,s,0) for s in (30,60)}
    alternatives = {shift:associate(align,tracks,times,polies,nominal,conditional,geo,30,shift)
                    for shift in (-.5,.5)}
    for s in cohort:
        if cohort[s]['counts'][ANCHOR]['beam6_500'] != 1:
            raise ValueError('The independently verified one-reference anchor did not reproduce')
    measured_others = sorted(set(conditional) - {ANCHOR})
    for counts in (cohort, alternatives):
        for result in counts.values():
            # No same-definition 250 m grid was persisted for the anchor.
            result['union']['beam6_250'] = {
                'others_unique':result['union']['beam6_250']['others_unique'] if measured_others else None,
                'anchor_or_increment_not_measured':True,
            }
            if not measured_others:
                result['union']['beam6_500'] = dict(others_unique=None,
                    anchor_unique=result['union']['beam6_500']['anchor_unique'],
                    total_unique=None, additional_vs_anchor=None, shared_with_anchor=None)
    area_union = {s:len(set.union(set(), *(conditional[k][s] for k in measured_others)))*s*s/1e6
                  if measured_others else None for s in SCALES}
    combined_500 = len(set.union(anchor_grid[500], *(conditional[k][500] for k in measured_others)))*.25
    nested_500_count = None
    if 30 in conditional:
        fine = conditional[30][250]
        nested_500_count = sum(all((2*x+i,2*y+j) in fine for i in (0,1) for j in (0,1))
                               for x,y in conditional[30][500])
    if grid30 is not None:
        if 30 not in conditional:
            raise ValueError('Cannot export public projected cells without verified group 30 packet support')
        centers = [[500*int(x)+250,500*int(y)+250] for x,y in sorted(conditional[30][500])]
        grid_data = dict(epsg=6933,cell_size_m=500,group=30,condition='beam6_all_offsets',
                         official_cmr_id=mapped[30][0],cell_count=len(centers),centers_6933=centers)
        grid30.write_text(json.dumps(grid_data,indent=2)+'\n',encoding='utf8')
    result = dict(protocol_sha256=sha256((Path(__file__).parent/'PROTOCOL_ZH.md').read_bytes()).hexdigest(),
                  retained_waveform_bytes=0, actual_waveform_bytes=0, source_metadata=[catalogue_receipt,ocean_receipt,orbit_receipt],
                  exact_cmr={n:row[0] for n,row in mapped.items()},
                  timing_kind={k:'selected_actual_packet_midpoint' if k in windows or k==ANCHOR else 'cmr_first_plus_modelled_half_span' for k in GROUPS},
                  measurement_metadata=metadata, missing_metadata=failures,
                  nominal_water_areas_km2={n:{s:len(nominal[n][s])*s*s/1e6 for s in SCALES} for n in GROUPS},
                  nominal_order_after_33=ranking, header_conditioned_beam_areas_km2=conditional_area,
                  other_groups_header_conditioned_beam_union_km2=area_union,
                  other_groups_with_header_conditioned_beam=measured_others,
                  combined_with_anchor_header_conditioned_beam_union_500m_km2=combined_500,
                  group30_coarse_cells_with_four_fine_children=nested_500_count,
                  ais_same_window=cohort, ais_clock_perturbation_30s=alternatives, official_ais_receipt=ais,
                  formal_independent_detector_scored=False, point_or_id_data_saved=False)
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project',type=Path)
    parser.add_argument('archive',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--ocean-cache',type=Path)
    parser.add_argument('--grid30',type=Path)
    args=parser.parse_args()
    run(args.project,args.archive,args.output,args.ocean_cache,args.grid30)
