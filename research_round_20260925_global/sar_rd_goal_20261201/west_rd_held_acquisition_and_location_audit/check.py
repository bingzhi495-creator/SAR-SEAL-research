"""Check geographic reuse and evaluation denominators using ordinary public receipts."""

import argparse
from hashlib import sha256
import json
from math import ceil, floor, log, radians
from pathlib import Path

import numpy as np
import requests
from scipy.stats import beta, binomtest
from shapely.geometry import shape
from shapely.ops import transform, unary_union


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
ASF = 'https://api.daac.asf.alaska.edu/services/search/param'
BRANCH = 'west_branch_specific_native_apertures/results.json'
EARLY = 'west_adaptive_two_flank_transfer/early_results.json'
FITTING = 'rd_disjoint_spectral_rank/lock.json'
OBJECTS = 'opensar_test_frozen_spectral_readout/results.json'
HELD = 'opensar_test_frozen_spectral_readout/verification.json'
BALTIC_AIS = 'baltic_44a7_two_group_native_location/results.json'
BALTIC_AREA = 'baltic_engineering_exposure_update/exact_danish_union.json'
BALTIC_CLOCK = 'baltic_44a7_focused_blind_corpus/time_scope.json'
REVIEW = 'baltic_44a7_professional_adjudication_dry_run/aggregate.json'
BROAD = 'scandinavia_candidate_union/results_20241026.json'
WEST_LATE = {'EA99', '1F7A'}


def read(path, inputs):
    data = (PUBLIC / path).read_bytes()
    inputs[path] = sha256(data).hexdigest()
    return json.loads(data)


def footprints(names):
    query = {'granule_list': ','.join(names), 'output': 'geojson'}
    limit = 80_000
    with requests.get(ASF, params=query, timeout=(10, 25), stream=True) as response:
        response.raise_for_status()
        payload = response.raw.read(limit + 1, decode_content=True)
        if len(payload) > limit:
            raise ValueError('Public catalogue response exceeds budget')
        receipt = dict(endpoint=ASF, params=query, bytes=len(payload), http=response.status_code,
                       sha256=sha256(payload).hexdigest())
    matches = {}
    for row in json.loads(payload)['features']:
        fields = row['properties']
        asset = fields['fileID']
        if asset.endswith('-SLC'):
            product = asset[:-4]
            assert product not in matches and fields['beamModeType'] == 'IW'
            matches[product] = (shape(row['geometry']), int(fields['pathNumber']), int(fields['frameNumber']))
    assert set(matches) == set(names)
    return receipt, matches


def equal_area(longitude, latitude):
    """Local spherical Lambert azimuthal equal-area transform, in kilometres."""
    lon0, lat0 = radians(longitude), radians(latitude)

    def project(lon, lat, unused_z=None):
        lam, phi = np.deg2rad(lon) - lon0, np.deg2rad(lat)
        sl, cl = np.sin(phi), np.cos(phi)
        scale = 6371.0088 * np.sqrt(2 / (1 + np.sin(lat0) * sl + np.cos(lat0) * cl * np.cos(lam)))
        return scale * cl * np.sin(lam), scale * (np.cos(lat0) * sl - np.sin(lat0) * cl * np.cos(lam))

    return project


def minimum_all_success(p, alpha=.05):
    result = ceil(log(alpha) / log(p))
    assert alpha ** (1 / result) >= p and alpha ** (1 / (result - 1)) < p
    return result


def summarize():
    inputs = {}
    west = read(BRANCH, inputs)
    early = read(EARLY, inputs)
    held = read(HELD, inputs)
    assert not west['formal_confirmation_scored'] and not early['formal_confirmation_scored']
    fit = read(FITTING, inputs)['model']['zero']['train_out_of_fold']
    parents = fit['by_parent']
    test = read(OBJECTS, inputs)
    test_name = test['testing_product']
    assert test_name not in parents and test['fitting_acquisitions'] == len(parents)
    assert held['independent_exact_product_and_platform_orbit_datatake_train_test_intersection'] == 0
    source, sources = footprints([test_name, *sorted(parents)])
    test_shape, path, frame = sources[test_name]
    test_centre = test_shape.centroid
    project = equal_area(test_centre.x, test_centre.y)
    test_poly = transform(project, test_shape)
    by_parent, common_site_train = {}, []
    for name, fields in parents.items():
        raw_shape, train_path, train_frame = sources[name]
        count = fields['operating_point']
        overlap = transform(project, raw_shape).intersection(test_poly)
        if overlap.area:
            common_site_train.append(overlap)
        by_parent[name[-4:]] = dict(product=name, track=train_path, frame=train_frame,
                                    nominal_test_footprint_overlap_fraction=round(overlap.area / test_poly.area, 9),
                                    training_ships=count['ships'], training_nonships=count['nonships'])
    for role in ('ships', 'nonships'):
        assert sum(row[f'training_{role}'] for row in by_parent.values()) == fit['locked'][role]
    reused = dict(mother_count=len(WEST_LATE),
                  ships=sum(by_parent[k]['training_ships'] for k in WEST_LATE),
                  nonships=sum(by_parent[k]['training_nonships'] for k in WEST_LATE))
    current = west['additional']['scores']['pooled64_ridge_longest']['point']
    assert current['tp'] == 136 and current['fp'] == 427
    def ship_trials(scored):
        return [scored[str(i)]['zero']['score']['ships'] for i in (0, 1)]
    scored = test['scored']
    assert ship_trials(scored['first_22_arrays']) == ship_trials(scored['all_45_arrays']) == [11, 11]
    assert ship_trials(scored['objects_only_in_arrays_23_to_45']) == [0, 0]
    gained = scored['all_45_arrays']['0']['zero']['fixed_threshold_vs_brightness']['1']
    assert gained == scored['all_45_arrays']['1']['zero']['fixed_threshold_vs_brightness']['1']
    classified = scored['all_45_arrays']['0']['zero']['score']
    nordic = read(BALTIC_AIS, inputs)['joint']['all_arms']['matched_gate']['all']
    match = nordic['radii']['200']['native_rectangle_midpoint']
    assert match['matched'] == nordic['qualified_unique'] == 6
    alarms = match['matched'] + match['unresolved_alarms']
    assert alarms == 101
    scope = read(BALTIC_AREA, inputs)
    assert scope['groups_same_mother_acquisition'] and not scope['formal_confirmation_scored']
    n_areas = read(REVIEW, inputs)['actual_review_status']
    assert n_areas['verified_professional_completed_exports'] == 0
    clock = read(BALTIC_CLOCK, inputs)['line_time_by_slice']
    same_take_pixel_support = clock['103D']['4']['inside_numbered_group_packet_span']
    earlier_take_pixel_support = sum(clock['E717'][group]['inside_numbered_group_packet_span'] for group in ('1', '4'))
    # The two receive intervals are disjoint, and the source images do not overlap.
    pixels = same_take_pixel_support + earlier_take_pixel_support
    pixel_area = (.0125 ** 2)
    area = scope['surveyed_union_km2']
    broad = read(BROAD, inputs)
    count = broad['reference_count']
    needed = ceil(.8 * count)
    achievable = {r: broad['scores']['union_after'][r]['simultaneously_feasible_with_240m_suppression']
                  for r in ('120', '200', '240')}
    return dict(
        ordinary_input_sha256=inputs, official_catalogue=source,
        opensar=dict(test_parent=test_name, test_track=path, test_frame=frame,
                     nominal_mother_footprint_km2=round(test_poly.area, 4),
                     training_parents=by_parent, tested_parent_seen_during_fit=False,
                     test_fraction_covered_by_training_parent_footprint_union=round(
                         unary_union(common_site_train).area / test_poly.area, 9),
                     western_late_dates_used_by_this_fit=reused,
                     independent_test_acquisitions=1, unique_ships_all_45=classified['ships'],
                     new_unique_ships_in_23_more_arrays=0,
                     ship_gained_vs_brightness=gained, descriptive_paired_two_sided_p=binomtest(
                         gained['gained'], gained['gained'] + gained['lost']).pvalue,
                     descriptive_independent_object_recall_lower95=float(beta.ppf(
                        .05, classified['tp'], classified['ships'] - classified['tp'] + 1))),
        baltic_44a7_subsurvey=dict(native_mother_acquisitions=1, conditional_search_km2=area,
                                  separate_alarms=alarms, known_ais_associations=match['matched'],
                                  unknown_alarm_identities=match['unresolved_alarms'],
                                  formally_scored_area_km2=0., professional_readers=n_areas['verified_professional_readers'],
                                  source_overlap_annotation_time_proxy_km2=round(pixels * pixel_area, 8),
                                  same_raw_source_annotation_time_proxy_km2=round(same_take_pixel_support * pixel_area, 8),
                                  adjacent_raw_source_annotation_time_proxy_km2=round(earlier_take_pixel_support * pixel_area, 8),
                                  false_alarm_point_budget_if_all_search_water_qualified=floor(area / 1000),
                                  minimum_true_if_all_101_alarms_kept_and_precision_90=ceil(.9 * alarms),
                                  minimum_extra_confirmations_if_all_101_kept_and_both_alarm_goals=(
                                      alarms - floor(area / 1000) - match['matched']),
                                  illustrative_zero_false_poisson_upper95_per_1000_km2=-log(.05) * 1000 / area,
                                  descriptive_independent_ais_recall_lower95_all_6_matched=.05 ** (1 / 6)),
        baltic_44a7_wider_same_acquisition=dict(acquisition_utc_date=broad['date'],
                                               qualified_ais=count, conditional_search_km2=broad['area_km2'],
                                               known_ais_needed_for_80_percent=needed,
                                               existing_candidate_geometry_capacity=achievable,
                                               needed_additional_reachable_ais_before_any_rescoring={
                                                   radius: needed - value for radius, value in achievable.items()}),
        ideal_independent_bernoulli_perfect_counts_for_one_sided_95=dict(
            recall_at_least_80=minimum_all_success(.8), precision_at_least_90=minimum_all_success(.9)),
        waveform_bytes_read=0, no_new_formally_scored_acquisition=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    options = parser.parse_args()
    path = HERE / 'receipt.json'
    value = summarize()
    if options.verify:
        assert value == json.loads(path.read_text(encoding='utf-8'))
    else:
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
