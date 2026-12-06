"""Check a fixed 64-pulse power guard on the exact West 0.25-logit reserve."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
CAPACITY = PUBLIC / 'west_mixed_canonical_recall_capacity'
BANDWIDTH = PUBLIC / 'native_rd_equal_object_bandwidth'
FROZEN_RULE = 'dense_3/64'
FROZEN_CUT = 3.6466211452215958
DAYS = ('20200824', '20200910')
COLLECTION = 'passed_gates_and_local_128x33_vh_reader'
WIDTH = .25
STAGES = ('tp', 'explicit_nonship', 'unmatched', 'duplicate', 'ignored')
BASERUN = runpy.run_path(str(BANDWIDTH / 'study.py'))


def load(path):
    return json.loads(path.read_bytes())


def power_readout(signal):
    if signal.shape != (64, 33) or not np.iscomplexobj(signal) or not np.isfinite(signal).all():
        return np.nan
    nonzero = signal != 0
    if not nonzero.any(axis=0).all() or not nonzero.any(axis=1).all():
        return np.nan
    power = BASERUN['packed_power'](signal)
    cap = max(float(power.mean())*1e-12, np.finfo(float).tiny)
    background = max(float(np.quantile(power[:, np.r_[0:11, 22:33]], .75)), cap)
    core = sliding_window_view(power[:, 13:20], 3, axis=1).mean(axis=-1)
    peak = BASERUN['spectral_average'](core, 3).max()
    return float(10*np.log10(max(float(peak), cap)/background))


def score_order(calls, indices, limit):
    if not 0 <= limit <= len(indices):
        raise ValueError('Invalid equal-count control')
    score, row, col = calls[indices].T
    order = np.lexsort((col, row, -score))
    return indices[order[:limit]]


def measure(reader, radar, project, data, day, sites):
    """Reuse exact ordinary 128 support and selected source while reading raw 64 pulse data."""
    observe = reader['observe']
    env = observe.__globals__
    processed = env['rd_window']
    outputs = {}

    def read_window(crop):
        full = np.isfinite(crop).all(axis=(1, 2)) & np.any(crop[:, 1:-1, :] != 0, axis=(1, 2))
        raw = crop[full, 32:96]
        # Compact in-memory scores; inherited geometry uses only the supplied valid flags.
        summaries = np.full(crop.shape, np.nan, dtype=np.float32)
        # Return source index via the usual replacement, using an exact float64 table for the score.
        for index, wave in zip(np.flatnonzero(full), raw, strict=True):
            val = power_readout(wave)
            pointer = len(outputs)
            outputs[pointer] = val
            summaries[index, 0, 0] = pointer
        return summaries, full

    env['rd_window'] = read_window
    try:
        measured = observe(radar, project, data, day, sites, 128, 33, True)
    finally:
        env['rd_window'] = processed
    pointer = measured[:, 0, 0]
    ready = np.isfinite(pointer)
    score = np.full(len(pointer), np.nan)
    score[ready] = [outputs[int(i)] for i in pointer[ready]]
    return ready, score


def evaluate(capacity, radar, frames, metadata, branches, cut, n, area):
    scenarios = {}
    review = {}
    for day in DAYS:
        frame = frames[day]
        calls = frame['all_sorted_candidates']
        candidates = branches[day]
        scenarios[day] = (frame['graph'], np.concatenate((frame['calls'], calls[candidates])))
        review[day] = capacity['capacity_for'](frame, candidates)
    out, marked = capacity['fixed_counts'](scenarios, cut-WIDTH, n, area,
                                         radar.engine.earlier_score, radar.engine.rank_inputs)
    for day in DAYS:
        old = metadata['baseline']['days'][day]
        base_ids = {m[2] for m in frames[day]['marks'] if m[1] == 'tp'}
        new_ids = {m[2] for m in marked[day] if m[1] == 'tp'}
        if not base_ids <= new_ids:
            raise ValueError('A lower-scored reserve may not remove original ship identities')
        added = {k: out['days'][day].get(k, 0) - old.get(k, 0) for k in STAGES}
        if sum(added.values()) != len(branches[day]):
            raise ValueError('Appended alarm roles do not close')
        review[day].update(gained_ship_identities=len(new_ids-base_ids), lost_ship_identities=0,
                           by_added_role=added)
    return dict(point=out, by_day=review)


def run(project, data):
    cutoff_file = BANDWIDTH / 'lock.json'
    cutoff = load(cutoff_file)['rules'][FROZEN_RULE]['threshold']
    if cutoff != FROZEN_CUT:
        raise ValueError('The inherited early fitting threshold differs from the protocol')
    capacity = runpy.run_path(str(CAPACITY / 'study.py'))
    prior = load(CAPACITY/'results.json')['detailed']['0.25'][COLLECTION]
    metadata, frames = capacity['capture'](project, data)
    radar, cut, n, area = frames['scoring']
    vh = runpy.run_path(str(PUBLIC / 'west_short_cnn_scene/vh_reader.py'))
    measured = {name: {} for name in ('full_310', 'common_waveform', 'fixed_guard', 'equal_count_original_scores')}
    updates = {}
    for day in DAYS:
        frame = frames[day]
        frame['locked_cut'] = cut
        calls = frame['all_sorted_candidates']
        queue = np.flatnonzero((calls[:, 0] >= cut-WIDTH) & (calls[:, 0] < cut) & frame['before_coherence'])
        available, scores = measure(vh, radar, project, data, day, calls[queue, 1:])
        rejoined = queue[available]
        if len(rejoined) != prior['by_day'][day]['added_alarms']:
            raise ValueError('The prior exact narrow reserve did not reproduce')
        selected = queue[scores >= cutoff]
        supported = queue[np.isfinite(scores)]
        measured['full_310'][day] = rejoined
        measured['common_waveform'][day] = supported
        measured['fixed_guard'][day] = selected
        measured['equal_count_original_scores'][day] = score_order(calls, supported, len(selected))
        updates[day] = dict(initial_queue=len(queue), rejoined_128x33=len(rejoined), real_64x33_full=len(supported),
                            guard_passes=len(selected), fixed_score_db_q05_q50_q95=np.quantile(scores[np.isfinite(scores)], [.05,.5,.95]).tolist())
        print(day, updates[day], flush=True)
    fronts = {m: evaluate(capacity, radar, frames, metadata, inputs, cut, n, area) for m, inputs in measured.items()}
    if fronts['full_310']['point'] != prior['standard_score_order']:
        raise ValueError('Existing results for exactly the same 310 candidates did not reproduce')
    return dict(provenance=dict(protocol_sha256=sha256((HERE/'PROTOCOL_ZH.md').read_bytes()).hexdigest(),
                                earlier_object_window_threshold_source_sha256=sha256(cutoff_file.read_bytes()).hexdigest()),
                baseline=metadata['baseline'], arms=fronts, support=updates,
                fixed_guard_cutoff_db=cutoff, physical_pooling_cycles_per_pulse=3/128,
                cutoff_is_early_known_object_diagnostic=True, no_training=True, historical_only=True,
                formal_confirmation_scored=False, novel_image_or_waveform_download_bytes=0,
                previously_verified_coherence_response_bytes=metadata['coherence_public_bytes'])


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    parser.add_argument('data', type=Path)
    args = parser.parse_args()
    result = run(args.project.resolve(), args.data.resolve())
    (HERE/'results.json').write_bytes((json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+'\n').encode())
