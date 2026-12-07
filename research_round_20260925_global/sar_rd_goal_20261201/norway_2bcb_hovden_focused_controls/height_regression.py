"""Compare the legacy focused-site evaluation with the isolated height fix."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import ast
import json
import runpy
import xml.etree.ElementTree as ET

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'norway_2bcb_survey_geometry' / 'measure.py'
FIX = (
    ('def focused(point, height, doc):', 'def focused(point, ellipsoid_height, doc):'),
    ('height,width = page.shape', '_,width = page.shape'),
    ('result, ref = focused_grid(doc,point,height)', 'result, ref = focused_grid(doc,point,ellipsoid_height)'),
)


def source_module():
    return runpy.run_path(str(SOURCE))


def compare():
    data = SOURCE.read_bytes()
    starts_with_bom = data.startswith(b'\xef\xbb\xbf')
    source = data.decode('utf-8-sig').replace('\r\n', '\n')
    if all(source.count(before) == 1 for before, _ in FIX):
        original, patched = source, source
        for before, after in FIX:
            patched = patched.replace(before, after)
    elif all(source.count(after) == 1 for _, after in FIX):
        original, patched = source, source
        for before, after in reversed(FIX):
            original = original.replace(after, before)
    else:
        raise ValueError('Public source does not match a complete original or corrected focused implementation')
    old = source_module()
    loaded = old['focused'].__globals__
    environments = {}
    for arm, text in (('before', original), ('after', patched)):
        fn = next(node for node in ast.parse(text).body if isinstance(node, ast.FunctionDef) and node.name == 'focused')
        environments[arm] = loaded.copy()
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(SOURCE), 'exec'), environments[arm])
    encoding = 'utf-8-sig' if starts_with_bom else 'utf-8'
    hashes = {key: sha256(text.encode(encoding)).hexdigest() for key, text in (('before', original), ('after', patched))}
    with ThreadPoolExecutor(max_workers=2) as pool:
        reference = pool.submit(old['survey_site'])
        annotation = pool.submit(old['BASE']['read'], old['GRD'] + 'annotation/iw-vh.xml', 1_800_000)
        point, raw_meta, survey_meta = reference.result()
        ellipsoid, hmeta = old['site_height'](point)
        source_xml, annotation_source = annotation.result()
    doc = ET.fromstring(source_xml)
    captures = {}
    original_project = old['focused_grid']
    original_range = old['exact_range']
    range_cache = {}

    def cached(url, start, length):
        key = (url, start, length)
        if key not in range_cache:
            range_cache[key] = original_range(url, start, length)
        return range_cache[key]

    def detector(arm, function, module):
        def project(d, p, h):
            center, statistics = original_project(d, p, h)
            captures[arm] = {'passed_ellipsoid_height_m': h, 'projected_range_azimuth_pixel': center.tolist()}
            return center, statistics
        module['exact_range'] = cached
        module['focused_grid'] = project
        return function(point, ellipsoid, doc)

    before = detector('before', environments['before']['focused'], environments['before'])
    after = detector('after', environments['after']['focused'], environments['after'])
    assert before['site_neighborhood_scored'] and after['site_neighborhood_scored']
    assert captures['after']['passed_ellipsoid_height_m'] == ellipsoid
    assert captures['before']['passed_ellipsoid_height_m'] > 10000
    return {'old_number_reproduced_db': before['central_150_and_300m_peak_vs_300_to_450m_median_db'],
            'corrected_db': after['central_150_and_300m_peak_vs_300_to_450m_median_db'],
            'height_argument_in_original_and_fixed': captures,
            'shift_pixels_original_to_fixed': float(np.linalg.norm(
                np.asarray(captures['before']['projected_range_azimuth_pixel']) -
                np.asarray(captures['after']['projected_range_azimuth_pixel']))),
            'focus_bytes_unique': sum(r['bytes'] for _b, r in range_cache.values()),
            'original_measure_py_sha256_normalized_lf': hashes['before'],
            'corrected_measure_py_sha256_normalized_lf': hashes['after'],
            'raw_meta': raw_meta, 'annotation_source': annotation_source, 'height_source': hmeta,
            'survey_meta': survey_meta, 'correct_focused': after, 'old_focused': before,
            'new_native_rd_reads': 0, 'formal_scored_area_km2': 0}


if __name__ == '__main__':
    (HERE / 'height_regression.json').write_text(json.dumps(compare(), indent=2, sort_keys=True) + '\n', encoding='utf-8')
