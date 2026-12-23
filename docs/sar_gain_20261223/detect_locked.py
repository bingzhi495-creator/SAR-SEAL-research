"""Run the pinned ScaleNet detectors on image-only historical inputs.

--plan is a JSON file. --pin is its lowercase SHA256 over the original bytes.
test_detectors is the exact ordered list of tags supplied in --names.
weights maps a tag to the SHA256 of NIGHT/tag/ema.pt. sources maps POSIX
paths relative to docs/ to their SHA256. Additional entries for later stages
are allowed. Optional deep8201 must come last, is read from --bank/deep8201,
and additionally requires the scale101.py source pin. No selection or scoring.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import tempfile
import time

DOCS = Path(__file__).resolve().parents[1]
NIGHT = DOCS / 'sar_night_20261223'
OLD = DOCS / 'sar_design_20261222'
COMMON = DOCS / 'rfdetr_prompt_20261222'
SOURCES = [Path(__file__).resolve(), NIGHT/'det_experiment.py', NIGHT/'semantic.py',
           OLD/'scale_net.py', OLD/'det_cnn.py', OLD/'det_cnn_predict.py',
           OLD/'det_cnn_data.py', OLD/'phase.py', OLD/'crops.py', COMMON/'data.py']
SIZES = (800, 1024, 1280, 640)
ROTATIONS = 4
VIEWS = [(s, k) for s in SIZES for k in range(ROTATIONS)]
COUNT = 1962
TAG = re.compile(r'd_(base|detail|local|high)_([1-9][0-9]*)')
DEEP = re.compile(r'deep([1-9][0-9]*)')
SHA = re.compile(r'[0-9a-f]{64}')


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def unique(items):
    result = dict(items)
    require(len(result) == len(items), 'Duplicate JSON key')
    return result


def read(path, pin=None):
    raw = path.read_bytes()
    if pin is not None:
        require(hashlib.sha256(raw).hexdigest() == pin, 'File differs from pin: ' + path.name)
    return json.loads(raw, object_pairs_hook=unique)


def check_plan(a):
    require(SHA.fullmatch(a.pin), 'Expected a lowercase SHA256')
    require(a.names and len(set(a.names)) == len(a.names)
            and all(TAG.fullmatch(t) for t in a.names[:-1]), 'Invalid or repeated detector tag')
    sources = SOURCES
    if DEEP.fullmatch(a.names[-1]):
        require(a.bank is not None, 'A deep detector requires --bank')
        sources = SOURCES + [Path(__file__).resolve().with_name('scale101.py')]
    else:
        require(TAG.fullmatch(a.names[-1]), 'Invalid detector tag')
    plan = read(a.plan, a.pin)
    require(plan['test_detectors'] == a.names, 'Detector list differs from plan')
    for name in a.names:
        require(SHA.fullmatch(plan['weights'][name]), 'Expected a weight digest for ' + name)
    for path in sources:
        key = path.relative_to(DOCS).as_posix()
        require(plan['sources'][key] == digest(path), 'Source differs from plan: ' + key)
    return plan


def import_models():
    # Check pinned source bytes before importing any project modules.
    sys.path.insert(0, str(NIGHT))
    import det_experiment
    import semantic
    import data
    for path in SOURCES[1:]:
        require(Path(sys.modules[path.stem].__file__).resolve() == path,
                'Unexpected module path: ' + path.name)
    for module in (det_experiment, semantic):
        require(module.SIZES == SIZES and module.inference.MIN_SCORE == .005
                and module.Archive is data.Archive, 'Changed detector conventions')
    return data, dict(base=det_experiment, detail=det_experiment, local=semantic, high=semantic,
                      deep=det_experiment)


def model_info(a, tag):
    deep = DEEP.fullmatch(tag)
    if deep:
        return 'deep', int(deep.group(1)), a.bank / tag
    variant, seed = TAG.fullmatch(tag).groups()
    return variant, int(seed), a.night / tag


def deep_factory(module):
    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    import scale101
    require(Path(scale101.__file__).resolve() == here / 'scale101.py'
            and scale101.recipe is module, 'Unexpected deep factory')
    return scale101


def load_model(a, tag, module):
    variant, _, folder = model_info(a, tag)
    if variant != 'deep':
        return module.load(folder)
    # The R101 validation recipe temporarily replaces three module attributes.
    # Restore them even when a strict checkpoint load fails.
    factory = deep_factory(module)
    original = module.RESNET, module.build, module.source_hashes
    try:
        factory.configure()
        return module.load(folder)
    finally:
        module.RESNET, module.build, module.source_hashes = original


def image_roster(a, data):
    # Use the same sorted rs_test.txt order as the preceding evaluation.
    require(digest(a.manifest) == data.IMAGES, 'Image manifest mismatch')
    files = data.roster(a.root, a.work, 'test', a.manifest)
    require(len(files) == COUNT and list(files.values()) == sorted(files.values())
            and all(type(i) is int and Path(f).name == f and f.endswith('.jpg')
                    for i, f in files.items()), 'Unexpected image IDs or filenames')
    return files


def identity(a, tag, plan, data, module):
    variant, seed, folder = model_info(a, tag)
    meta = folder / 'train.json'
    receipt = digest(meta)
    info = read(meta, receipt)
    expected = plan['weights'][tag]
    require(info['sha256'] == expected == digest(folder / 'ema.pt'), 'Changed EMA: ' + tag)
    require((info['variant'], info['seed'], info['steps'], info['batch'], info['side'])
            == (variant, seed, 10500, 8, 384), 'Unexpected training setup: ' + tag)
    if variant == 'deep':
        factory = deep_factory(module)
        resnet, sources = factory.PIN, factory.sources()
    else:
        resnet, sources = module.RESNET, module.source_hashes()
    require(info['init'] == resnet and info['train_names'] == data.NAMES['train']
            and info['sources'] == sources
            and info['source'] == info['sources'][Path(module.__file__).name],
            'Changed training source or inputs: ' + tag)
    return dict(tag=tag, pin=a.pin, driver_sha256=digest(Path(__file__)),
                weights=expected, source=info['source'], train_sha256=receipt,
                split='test', roster=data.NAMES['test'], manifest_sha256=data.IMAGES,
                images=COUNT, grid='mask', coordinates='continuous raster box edges',
                sizes=list(SIZES), rotations=ROTATIONS, views=len(VIEWS),
                variant=variant, seed=seed, min_score=.005)


def check_candidates(boxes):
    require(isinstance(boxes, list) and len(boxes) <= 100, 'Invalid proposal count')
    previous = 1.
    for row in boxes:
        require(isinstance(row, list) and len(row) == 5 and
                all(type(t) in (float, int) and math.isfinite(t) for t in row),
                'Expected a finite xyxy and score')
        x1, y1, x2, y2, score = row
        require(0 <= x1 < x2 <= 800 and 0 <= y1 < y2 <= 800 and .005 <= score <= previous,
                'Invalid proposal bounds or descending score order')
        previous = score


def verify_export(folder, expected, files):
    # A partial export never qualifies for reuse.
    info = read(folder / 'infer.json')
    require(all(info[k] == value for k, value in expected.items()),
            'Completed detector export belongs to a different run')
    multi = info['results']['multi']
    rows = read(folder / 'multi.json', multi['sha256'])
    require(list(rows) == list(map(str, files)) and len(rows) == COUNT,
            'Missing image or different order')
    for boxes in rows.values():
        check_candidates(boxes)
    require(sum(map(len, rows.values())) == multi['boxes'], 'Changed proposal count')
    return multi


def generate(a, tag, module, files, data, expected, plan):
    # Preserve the original per-image operations, autocast settings, view stack
    # and NMS order, using the exact validation loader and fusion functions.
    import torch
    if DEEP.fullmatch(tag):
        torch.cuda.empty_cache()
        torch.cuda.set_per_process_memory_fraction(.38)
    net = load_model(a, tag, module).to(device='cuda', memory_format=torch.channels_last)
    archive = data.Archive(a.root)
    rows = {}
    start = time.perf_counter()
    try:
        for step, (iid, filename) in enumerate(files.items(), 1):
            views = module.inference.detect_views(net, archive.image(filename), module.SIZES, ROTATIONS)
            require(list(views) == VIEWS, 'View order changed')
            proposals = module.inference.fuse(list(views.values()))
            check_candidates(proposals)
            rows[str(iid)] = proposals
            if step % 100 == 0:
                print(tag, step, round(time.perf_counter() - start, 2), flush=True)
    finally:
        archive.close()
    elapsed = time.perf_counter() - start
    require(check_plan(a) == plan and identity(a, tag, plan, data, module) == expected
            and image_roster(a, data) == files, 'Inputs changed during detector inference')
    # Publish both verified files together. Never rewrite an existing tag. Leave
    # incomplete staging directories for inspection after a failed write.
    temp = Path(tempfile.mkdtemp(prefix='.' + tag + '.partial-', dir=a.out))
    dest = temp / 'multi.json'
    data.save(dest, rows)
    require(read(dest) == rows, 'Proposal array did not round-trip')
    result = dict(sha256=digest(dest), boxes=sum(map(len, rows.values())))
    data.save(temp / 'infer.json', dict(expected, results=dict(multi=result),
              elapsed=elapsed, fps=len(rows)/elapsed,
              peak_mib=torch.cuda.max_memory_reserved()//2**20))
    verify_export(temp, expected, files)
    final = a.out / tag
    require(not final.exists(), 'Another process created the detector output')
    temp.rename(final)
    print(tag, 'verified', result, flush=True)


def main(a):
    if not __debug__:
        raise RuntimeError('Roster and detector checks require assertions')
    for path in (a.manifest, a.plan):
        require(not path.resolve().is_relative_to((a.root / 'annotations').resolve()),
                'An image manifest and locked plan must be separate from annotations')
    for path in (a.root, a.night, a.work):
        require(not a.out.resolve().is_relative_to(path.resolve()), 'Inputs are read-only')
    plan = check_plan(a)
    if DEEP.fullmatch(a.names[-1]):
        require(not a.out.resolve().is_relative_to(a.bank.resolve()), 'The bank is read-only')
    data, modules = import_models()
    files = image_roster(a, data)
    inputs = {}
    pending = []
    for tag in a.names:
        variant, _, _ = model_info(a, tag)
        module = modules[variant]
        inputs[tag] = identity(a, tag, plan, data, module)
        folder = a.out / tag
        if folder.exists():
            result = verify_export(folder, inputs[tag], files)
            print(tag, 'reused verified export', result, flush=True)
        else:
            pending.append((tag, module))
    if pending:
        import torch
        torch.set_num_threads(1)
        torch.cuda.set_per_process_memory_fraction(.202)
        a.out.mkdir(parents=True, exist_ok=True)
        for tag, module in pending:
            generate(a, tag, module, files, data, inputs[tag], plan)
    require(check_plan(a) == plan and image_roster(a, data) == files, 'Inputs changed')
    for tag in a.names:
        verify_export(a.out / tag, inputs[tag], files)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ('root', 'work', 'night', 'out', 'manifest', 'plan'):
        cli.add_argument('--'+field, type=Path, required=True)
    cli.add_argument('--bank', type=Path)
    cli.add_argument('--pin', required=True)
    cli.add_argument('--names', nargs='+', required=True)
    main(cli.parse_args())
