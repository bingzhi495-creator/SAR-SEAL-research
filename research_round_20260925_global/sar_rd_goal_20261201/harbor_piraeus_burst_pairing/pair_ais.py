"""Run the bounded public December AIS stream for the paired VH-burst catalog masks."""

from datetime import datetime
import json

from shapely.prepared import prep

from study import HERE, request, SEARCH, study, time_utc
import stream


def burst_targets(catalogue, masks):
    targets = {}
    for date, case in catalogue['cases'].items():
        for kind, burst in case['bursts'].items():
            concept = burst['polarization_concept_ids']['VH']
            _, cd = request(SEARCH + 'concepts/' + concept + '.umm_json')
            start, stop = (time_utc(v).timestamp() for v in burst['utc'])
            targets[concept] = {
                'start': start, 'stop': stop, 'mid': (start + stop) / 2,
                'geometry': prep(masks[date][kind]), 'product': burst['slc_parent'],
                'cmr_bytes': cd['bytes'], 'cmr_sha256': cd['sha256'],
            }
    return targets


def run():
    catalogue, masks = study()
    targets = burst_targets(catalogue, masks)

    # In this dedicated process, substitute the target loader; the existing streaming,
    # CRC, report counting, and in-memory-only identity handling remain identical.
    original_scenes = stream.scenes
    stream.scenes = lambda: targets
    try:
        output = stream.study()
    finally:
        stream.scenes = original_scenes
    output['local_windows'] = {
        burst['polarization_concept_ids']['VH']: {
            'day': date,
            'burst': key,
            'selected_main': key == case['selected_burst'],
            'paired_raw': case['selected_raw'],
            'mid_utc': datetime.fromtimestamp(targets[burst['polarization_concept_ids']['VH']]['mid'],
                                             tz=time_utc(burst['utc'][0]).tzinfo).isoformat(),
        }
        for date, case in catalogue['cases'].items()
        for key, burst in case['bursts'].items()
    }
    output['interpretation'] = ('Count of reported AIS keys with a position inside the public port, RAW, '
                                'and burst geometry intersection. Bracket windows are around the burst catalog '
                                'midpoint. Overlapping burst totals are not additive. This is not completeness '
                                'or a ship detection result.')
    return output


if __name__ == '__main__':
    result = run()
    (HERE / 'local_ais.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n', encoding='utf-8')
