"""Fine-tune the HRSID dual-grid mask network on one domain's training polygons.

--check exercises the full train-only reader and one CPU update without writing
files. A regular run creates a new directory containing ema.pt and train.json.
"""
import argparse
import copy
import hashlib
import math
import sys
import time
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'sar_night_20261223'))
import ship_head
from ship_head import phase, digest, read, save
from phase import crops

INIT = 'm_iso_8113'
INITIAL = '1cbb0fae01afe1defdba43597281f5e2bb2363d1997e0f4169ea64bcdc0f23df'


def table(folder, seed, device):
    """Match crops.prepare's area/vertex phase and hard negatives on native grids."""
    file = folder / 'train.json'
    train = read(file)
    images = train['images']
    names = [r['file_name'] for r in images]
    image_ids = {r['id'] for r in images}
    assert images and len(images) == len(image_ids) == len(set(names))
    annotations = defaultdict(list)
    for row in train['annotations']:
        assert row['image_id'] in image_ids and row['category_id'] == 1
        assert not row.get('iscrowd', 0) and isinstance(row['segmentation'], list)
        annotations[row['image_id']].append(row)
    rng = np.random.default_rng(seed)
    jpghash = hashlib.sha256()
    chips, labels = [], []
    blank = np.zeros((crops.SIZE, crops.SIZE), np.uint8)
    skipped = 0
    for info in images:
        name = info['file_name']
        assert Path(name).name == name and name not in ('.', '..')
        content = (folder / 'images' / name).read_bytes()
        jpghash.update(hashlib.sha256(content).digest())
        gray = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_GRAYSCALE)
        assert gray is not None and gray.shape == (info['height'], info['width'])
        h, w = gray.shape
        records = annotations[info['id']]
        boxes = np.array([a['bbox'] for a in records], dtype=np.float32).reshape(-1, 4)
        assert np.isfinite(boxes).all() and (boxes[:, 2:] > 0).all()
        for row, box in zip(records, boxes):
            polygons = row['segmentation']
            assert polygons and all(len(p) >= 6 and len(p) % 2 == 0 for p in polygons)
            area = mask.decode(mask.merge(mask.frPyObjects(polygons, h, w))) * 255
            vertices = np.zeros_like(gray)
            for p in polygons:
                xy = np.asarray(p).reshape(-1, 2)
                assert np.isfinite(xy).all()
                cv2.fillPoly(vertices, [xy.round().astype(np.int32)], 255)
            geo = crops.rect(box)
            cell = crops.extract(area, geo, coco=True)
            fill = crops.extract(vertices, geo)
            if not cell.any() or not fill.any():
                skipped += 1
                continue
            chips.append(np.stack((crops.extract(gray, geo), cell, fill)))
            labels.append([*box[2:], geo[2], 1.])
        # One random bright background prompt per image. Keep its box at least
        # three pixels away from every annotated bounding box on at least one axis.
        pts = rng.uniform([0, 0], [w, h], (32, 2))
        wh = np.exp(rng.uniform(np.log(7), np.log(58), (32, 2)))
        margin = np.abs(pts[:, None] - boxes[:, :2] - .5 * boxes[:, 2:])
        margin -= .5 * (wh[:, None] + boxes[:, 2:]) + 3.
        valid = (margin.max(2) > 0).all(1)
        pts, wh = pts[valid], wh[valid]
        if len(pts):
            j = gray[pts[:, 1].astype(int), pts[:, 0].astype(int)].argmax()
            geo = crops.rect(np.r_[pts[j] - wh[j] * .5, wh[j]])
            chips.append(np.stack((crops.extract(gray, geo), blank, blank)))
            labels.append([*wh[j], geo[2], 0.])
    x = torch.from_numpy(np.stack(chips)).to(device)
    lab = torch.tensor(np.asarray(labels, dtype=np.float32), device=device)
    pos, neg = [torch.where(lab[:, 3] == value)[0] for value in (1, 0)]
    assert len(pos) and len(neg) and len(pos) + skipped == len(train['annotations'])
    meta = dict(images=len(images), instances=len(train['annotations']), positive=len(pos),
                negative=len(neg), skipped_empty=skipped, sha256=digest(file),
                jpg=jpghash.hexdigest(), chip_size=crops.SIZE)
    return (x, lab, pos, neg), meta


def batch(cache, k, n, step):
    """Device-independent phase.batch for both CPU smoke tests and GPU fitting."""
    pix, labels, pos, neg = cache
    device = pix.device
    nb = max(1, k // 10)
    idx = torch.cat([ids[torch.randint(len(ids), (count,), device=device)]
                     for ids, count in ((pos, k-nb), (neg, nb))])
    lab = labels[idx]
    wh, side, occ = lab[:, :2], lab[:, 2], lab[:, 3]
    amp = torch.rand((k, 1), device=device) * 1.05 + .25
    err = torch.randn_like(wh) * (.06 * wh + .45) * amp
    prompt = wh * torch.exp((torch.randn_like(wh) * .14 * amp).clamp(-.45, .45))
    delta = (torch.rand_like(wh) - .5) * side[:, None] * .16
    fraction = .81 + .19 * torch.rand_like(side)
    axis = 2 * (torch.arange(n, device=device) + .5) / n - 1
    xy = (axis * fraction[:, None])[:, None, :] + 2 * delta[:, :, None] / side[:, None, None]
    grid = torch.stack([xy[:, 0, None, :].expand(-1, n, -1),
                        xy[:, 1, :, None].expand(-1, -1, n)], -1)
    sampled = F.grid_sample(pix[idx].float(), grid, align_corners=False, padding_mode='zeros') / 255.
    gain = .84 + .32 * torch.rand((k, 1, 1, 1), device=device)
    image = phase.features((sampled[:, :1] * gain).clamp_max(1), err-delta, prompt, side*fraction, n)
    target = sampled[:, 1:]
    if step & 1:
        image, target = image.flip(3), target.flip(3)
    if step & 2:
        image, target = image.flip(2), target.flip(2)
    if step & 4:
        image = image.transpose(2, 3)[:, [0, 1, 3, 2, 4]]
        target = target.transpose(2, 3)
    return image, target, occ


def fit(a):
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    if a.steps < 1 or a.batch < 2 or not (0 < a.encoder_lr < 1 and 0 < a.head_lr < 1):
        raise ValueError('Expected steps >= 1, batch >= 2 and learning rates in (0, 1)')
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    device = 'cpu' if a.check else 'cuda'
    if a.check:
        a.steps, a.batch = 1, 2
        torch.random.default_generator.manual_seed(a.seed)
    else:
        if not a.out or not torch.cuda.is_available():
            raise ValueError('A fresh --out and CUDA are required to fit')
        torch.cuda.set_per_process_memory_fraction(.56)
        torch.manual_seed(a.seed)
    sources = {p.name: digest(p) for p in map(Path, (
        __file__, ship_head.__file__, phase.__file__, crops.__file__, sys.modules['data'].__file__))}
    assert digest(a.night / INIT / 'ema.pt') == INITIAL
    net = ship_head.load(a, INIT).train().requires_grad_(True)
    net.to(device=device, memory_format=torch.channels_last)
    cache, samples = table(a.dataset, a.seed, device)
    print('TRAIN_INPUT', samples, flush=True)
    if not a.check:
        a.out.mkdir(parents=True, exist_ok=False)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    params = list(net.parameters())
    targets = list(ema.parameters())
    buffers = list(zip(ema.buffers(), net.buffers()))
    trunk = list(net.enc.parameters())
    heads = [p for name, p in net.named_parameters() if not name.startswith('enc.')]
    assert len(params) == len(trunk) + len(heads) and all(p.requires_grad for p in params)
    opt = torch.optim.AdamW([{'params': trunk}, {'params': heads}],
                            lr=a.head_lr, weight_decay=.012, fused=not a.check)
    warm = min(90, max(1, a.steps // 10))
    stats = torch.zeros(2, device=device)
    trace = []
    start = time.perf_counter()
    for step in range(1, a.steps + 1):
        scale = step / warm if step <= warm else .035 + .965 * math.cos(
            .5 * math.pi * (step-warm) / (a.steps-warm))**2
        for g, rate in zip(opt.param_groups, [a.encoder_lr, a.head_lr]):
            g['lr'] = rate * scale
        x, t, occ = batch(cache, a.batch, 160, step)
        opt.zero_grad(set_to_none=True)
        with nullcontext() if a.check else torch.autocast('cuda', dtype=torch.bfloat16):
            logits, q = net(x)
        loss, iou = phase.loss(logits, q, t, occ)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 2., error_if_nonfinite=True)
        if a.check:
            assert logits.shape == t.shape == (2, 2, 160, 160) and q.shape == (2, 11)
            assert t[0, 0].any() and t[0, 1].any() and not t[1].any()
            for layer in (net.enc.conv1, net.vertex, net.cell[-1], net.mask[-1], net.quality[-1]):
                assert layer.weight.grad is not None and layer.weight.grad.abs().max() > 0
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(targets, params, max(.008, 3 / (step+2)))
            for dest, src in buffers:
                dest.copy_(src)
            stats += torch.stack((loss.detach(), iou))
        if step in (1, 10, a.steps) or step % 100 == 0:
            count = step - (trace[-1]['step'] if trace else 0)
            avg, quality = (stats / count).tolist()
            assert math.isfinite(avg) and math.isfinite(quality)
            row = dict(step=step, loss=avg, train_iou=quality, grad=float(norm),
                       seconds=round(time.perf_counter()-start, 3))
            trace.append(row)
            stats.zero_()
            print(row, flush=True)
    init_net = ship_head.Support('iso')
    init_net.load_state_dict(ema.cpu().state_dict(), strict=True)
    if a.check:
        print('CHECK_OK', samples['images'], samples['instances'], 'CPU', flush=True)
        return
    weights = a.out / 'ema.pt'
    with weights.open('xb') as f:
        torch.save(ema.state_dict(), f)
    check = torch.load(weights, weights_only=True, map_location='cpu')
    init_net.load_state_dict(check, strict=True)
    assert all(torch.equal(check[k], v) for k, v in ema.state_dict().items())
    record = dict(seed=a.seed, steps=a.steps, size=160, batch=a.batch, samples=samples,
                  encoder_lr=a.encoder_lr, head_lr=a.head_lr, warmup=warm,
                  optimizer='AdamW', weight_decay=.012, schedule='cosine, floor .035',
                  trainable='all', variant='iso', init=INITIAL, checkpoint=INIT, trace=trace,
                  params=sum(p.numel() for p in params), encoder_params=sum(p.numel() for p in trunk),
                  peak_mib=torch.cuda.max_memory_reserved()/2**20, torch=str(torch.__version__),
                  device=torch.cuda.get_device_name(), weights=digest(weights),
                  source=sources['train_mask.py'], sources=sources)
    save(a.out / 'train.json', record)
    print('VERIFIED', record['weights'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('dataset', 'night', 'out'):
        parser.add_argument('--'+key, type=Path, required=key != 'out')
    parser.add_argument('--seed', type=int, default=9513)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--steps', type=int, default=600)
    parser.add_argument('--encoder-lr', type=float, default=2e-5)
    parser.add_argument('--head-lr', type=float, default=1.2e-4)
    parser.add_argument('--check', action='store_true')
    fit(parser.parse_args())
