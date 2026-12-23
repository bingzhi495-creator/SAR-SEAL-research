"""Tile-only ScaleNet detector for HRSID. No whole-image predictions are read.

Use --model with a completed det_experiment.py base or detail run. Pass
multi.json to proposals.py as a separate mask-grid input. The default profile
uses overlapping 336 and 480 pixel crops, resampled to 576. The fine and
context profiles isolate each level. Select and freeze all settings on val
before applying to a new split. The test branch uses an image-only manifest.
"""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import sys
import time

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'sar_night_20261223'))
import det_experiment as model
from det_cnn_predict import MIN_SCORE, _candidate_lattice, _invert, fuse
from data import Archive, IMAGES, NAMES, digest, read, roster, save
import numpy as np
import torch
from torch.nn import functional as F
from torchvision.ops import nms

IMAGE, SIDE, ROTATIONS, CAP = 800, 576, 4, 100
LEVELS = {'fine': (336, (0, 232, 464)), 'context': (480, (0, 320))}
PROFILES = {'both': ('fine', 'context'), 'fine': ('fine',), 'context': ('context',)}
BORDER, HALO, SEAM_IOU = 4, 8, .52
require = model.require


def image_index(a):
    if not __debug__:
        raise RuntimeError('Roster validation requires assertions')
    if a.split == 'val':
        require(a.manifest is None, 'Unexpected validation manifest')
        files = roster(a.root, a.work, 'val')
        require(len(files) == 552, 'Wrong validation population')
        return files
    require(a.split == 'test' and a.manifest is not None, 'Need the image-only manifest')
    require(digest(a.manifest) == IMAGES, 'Image-only manifest changed')
    entries = read(a.manifest)
    pairs = sorted((Path(row['file_name']).stem + '.jpg', row['image_id']) for row in entries)
    files = {i: filename for filename, i in pairs}
    names = list(files.values())
    require(len(entries) == len(files) == len(set(names)) == 1962
            and all(type(i) is int for i in files)
            and sha256('\n'.join(names).encode()).hexdigest() == NAMES['test']
            and digest(a.manifest) == IMAGES, 'Unexpected image-only roster')
    return files


def layout(profile):
    """Each row/column owns centers to the midpoint of its overlap plus a halo."""
    result = []
    for level in PROFILES[profile]:
        side, starts = LEVELS[level]
        overlap = side - (starts[1] - starts[0])
        require(starts[0] == 0 and starts[-1] + side == IMAGE
                and all(b-a == side-overlap for a,b in zip(starts, starts[1:]))
                and overlap > 2 * (BORDER + HALO), 'Invalid tile grid')
        result.append(dict(level=level, side=side, starts=list(starts),
                           overlap=overlap, core_inset=overlap / 2 - HALO))
    return result


def restore(raw, turn, x, y, spec):
    """Invert in continuous edge coordinates. Preserve genuine image edges."""
    # The original decoder maps a network input to nominal 800-pixel extent.
    # Scale this result to the actual crop before translating to global xyxy.
    rows = _invert(raw, turn, SIDE)
    if not len(rows):
        return rows
    side, inset = spec['side'], spec['core_inset']
    rows[:, :4] *= side / IMAGE
    xy = rows[:, :4]
    np.clip(xy, 0, side, out=xy)
    centers = (xy[:, :2] + xy[:, 2:]) * .5
    keep = np.ones(len(rows), dtype=bool)
    for axis, start in enumerate((x, y)):
        if start > 0:
            keep &= (xy[:, axis] > BORDER) & (centers[:, axis] >= inset)
        if start + side < IMAGE:
            keep &= (xy[:, axis+2] < side - BORDER) & (centers[:, axis] <= side-inset)
    kept = rows[keep]
    kept[:, :4] += np.array([x, y, x, y], dtype=rows.dtype)
    return kept[(kept[:, 2:4] > kept[:, :2]).all(1)]


def stitch(tiles):
    """Merge duplicate centers before voting, one source per level and rotation."""
    rows = np.concatenate(tiles, axis=0)
    if not len(rows):
        return rows
    t = torch.from_numpy(rows)
    keep = nms(t[:, :4].contiguous(), t[:, 4].contiguous(), SEAM_IOU).numpy()
    return rows[keep[:CAP]]


@torch.inference_mode()
def predict(net, gray, profile='both'):
    require(gray.dtype == np.uint8 and gray.shape == (IMAGE, IMAGE), 'Unexpected SAR image')
    require(not net.training, 'Need evaluation weights')
    device = next(net.parameters()).device
    source = torch.from_numpy(np.ascontiguousarray(gray)).to(device).float()[None, None] / 255.
    views = []
    for spec in layout(profile):
        side = spec['side']
        parts = [[] for _ in range(ROTATIONS)]
        for y in spec['starts']:
            for x in spec['starts']:
                patch = source[:, :, y:y+side, x:x+side]
                large = F.interpolate(patch, size=(SIDE, SIDE), mode='bilinear', align_corners=False)
                batch = torch.cat([large.rot90(k, (-2, -1)) for k in range(ROTATIONS)])
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                    cls, reg, _ = net(batch)
                raw = _candidate_lattice(cls, reg)
                require(np.isfinite(raw).all(), 'Non-finite detector response')
                for k in range(ROTATIONS):
                    parts[k].append(restore(raw[k], k, x, y, spec))
        views.extend(stitch(group) for group in parts)
    # The regular ScaleNet scores use the same confidence and agreement rule.
    # Overlapping crops never supply multiple confidence votes for one view.
    rows = fuse(views)
    require(len(rows) <= CAP and all(0 <= x < r <= IMAGE and 0 <= y < b <= IMAGE
                                     and MIN_SCORE <= score <= 1 for x,y,r,b,score in rows)
            and all(p[4] >= q[4] for p,q in zip(rows, rows[1:])), 'Invalid proposal list')
    return rows


def run(a):
    script = digest(Path(__file__))
    if a.source_pin is not None:
        require(script == a.source_pin, 'Unexpected tile program')
    files = image_index(a)
    train = a.model / 'train.json'
    train_pin = digest(train)
    info = read(train)
    require(info['variant'] in ('base', 'detail') and info['side'] == 384,
            'Expected a completed 384-pixel ScaleNet training branch')
    net = model.load(a.model).to(device=a.device, memory_format=torch.channels_last)
    require(model.params(net) == info['parameters'], 'Unexpected parameter count')
    spec = layout(a.profile)
    a.out.mkdir(parents=True, exist_ok=False)
    archive = Archive(a.root)
    rows = {}
    start = time.perf_counter()
    try:
        for num, (ident, filename) in enumerate(files.items(), 1):
            rows[str(ident)] = predict(net, archive.image(filename), a.profile)
            if num % 50 == 0:
                print(a.split, a.profile, num, round(time.perf_counter()-start, 2), flush=True)
    finally:
        archive.close()
    elapsed = time.perf_counter() - start
    require(len(rows) == len(files) and digest(train) == train_pin
            and info['sha256'] == digest(a.model / 'ema.pt')
            and info['sources'] == model.source_hashes() and digest(Path(__file__)) == script,
            'Inputs changed during inference')
    path = a.out / 'multi.json'
    save(path, rows)
    require(read(path) == rows, 'Output readback error')
    result = dict(sha256=digest(path), boxes=sum(map(len, rows.values())))
    count = sum(len(s['starts'])**2 for s in spec) * ROTATIONS
    report = dict(images=len(rows), split=a.split, roster=NAMES[a.split], oracle=False,
                  results=dict(multi=result), weights=info['sha256'], train_sha256=train_pin,
                  source=script, model_sources=info['sources'], variant=info['variant'],
                  seed=info['seed'], profile=a.profile, layout=spec, sizes=[SIDE],
                  rotations=ROTATIONS, views=count, confidence_views=len(spec)*ROTATIONS,
                  pixels_per_image=count*SIDE**2, artificial_border=BORDER, center_halo=HALO,
                  nms_per_level_rotation=SEAM_IOU, grid='mask', min_score=MIN_SCORE,
                  coordinates='continuous raster box edges', max_boxes=CAP,
                  device=a.device, precision='BF16 autocast' if a.device == 'cuda' else 'FP32',
                  elapsed=elapsed, fps=len(rows)/elapsed,
                  peak_mib=torch.cuda.max_memory_reserved()//2**20 if a.device=='cuda' else None)
    if a.split == 'test':
        report['manifest_sha256'] = IMAGES
    save(a.out / 'infer.json', report)
    print('Verified tile-only export', a.split, len(rows), result, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('work', 'root', 'model', 'out'):
        cli.add_argument('--' + key, type=Path, required=True)
    cli.add_argument('--split', choices=('val', 'test'), default='val')
    cli.add_argument('--manifest', type=Path)
    cli.add_argument('--source-pin')
    cli.add_argument('--profile', choices=tuple(PROFILES), default='both')
    cli.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(.202)
    run(args)
