"""PSeg-SSDD training, validation and image-only predictions for the public LFG-Net R50."""
import argparse
from contextlib import redirect_stdout
import hashlib
import importlib.util
from io import StringIO
import json
import logging
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from pycocotools import mask
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parents[1] / 'sar_domain_train_20261223/results/split_ssdd.json'
REV = '8c6344b23a5c2a72ae7bb6a95f954645db154533'
CFG = 'configs/lfgnet/LFG-Net_r50_1x_coco.py'
INIT = '0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a'
DCT = '233bc5275e1ee0424c777dee5467065a9f1200f6ad2286ad220d170df38ebe7a'
NAMES = ('lfg', 'lfg4')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    with path.open('x', encoding='utf8', newline='\n') as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=2)


def checkpoint(path, obj):
    # Reserve two slots for the best model. An interrupted update cannot
    # invalidate the best model referenced by the previous epoch's state.
    tmp = path.with_suffix('.partial')
    torch.save(obj, tmp)
    os.replace(tmp, path)


def training_state(model, opt, info, train, val, history, best):
    # PyTorch 1.13 weights_only cannot decode BINFLOAT in a pickled SGD state.
    # Keep tensors and integer keys native, encode scalar metadata as JSON.
    raw = opt.state_dict()
    meta = dict(info=info, train=train, val=val, history=history, best=best, groups=raw['param_groups'])
    return dict(state_dict=model.state_dict(), momentum=raw['state'], meta=json.dumps(meta, allow_nan=False))


def restore(path, model, opt, info, train, val):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    meta = json.loads(saved['meta'])
    assert meta['info'] == info and meta['train'] == train and meta['val'] == val
    best = meta['best']
    assert best['file'] in ['best_a.pt', 'best_b.pt'] and sha(path.parent/best['file']) == best['weights']
    model.load_state_dict(saved['state_dict'], strict=True)
    opt.load_state_dict(dict(param_groups=meta['groups'], state=saved['momentum']))
    return meta['history'], best


def check_serialization(model, opt, info, train, val):
    with TemporaryDirectory(prefix='lfg_roundtrip_') as folder:
        folder = Path(folder)
        path = folder/'state.pt'
        w = folder/'best_a.pt'
        checkpoint(w, model.state_dict())
        best = dict(file=w.name, weights=sha(w))
        history = [dict(lr=opt.param_groups[0]['lr'])]
        checkpoint(path, training_state(model, opt, info, train, val, history, best))
        p = model.roi_head.mask_head.predictor_fc3.weight
        param, momentum = p.detach().clone(), opt.state[p]['momentum_buffer'].clone()
        opt.state[p]['momentum_buffer'].zero_()
        p.detach().zero_()
        assert restore(path, model, opt, info, train, val) == (history, best)
        assert torch.equal(p, param) and torch.equal(opt.state[p]['momentum_buffer'], momentum)
        model.load_state_dict(torch.load(w, map_location='cpu', weights_only=True), strict=True)
        assert torch.equal(p, param)
        print('ROUNDTRIP weights, optimizer, metadata OK', flush=True)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def prepare(a, split):
    pins = read(REFERENCE)['splits'][split]
    f = a.data / (split + '_images.json')
    assert sha(f) == pins['roster']
    items = read(f)
    assert len({r['id'] for r in items}) == len(items) == pins['images']
    h = hashlib.sha256()
    for r in items:
        assert all(k not in r for k in ['segmentation', 'annotations'])
        assert Path(r['file_name']).name == r['file_name']
        h.update(hashlib.sha256((a.data / 'images' / r['file_name']).read_bytes()).digest())
    assert h.hexdigest() == pins['jpg']
    if split != 'test':
        f = a.data / (split + '.json')
        assert sha(f) == pins['sha256'] and read(f)['images'] == items
    return items, pins


def cpu_carafe(layer, x, kernels):
    """CPU preflight only. MMCV 1.7.2 has no CPU CARAFE op on this host."""
    b, c, h, w = x.shape
    k, s = layer.up_kernel, layer.scale_factor
    assert layer.up_group == 1 and x.device.type == 'cpu'
    patches = torch.nn.functional.unfold(x, k, padding=k//2).view(b, c, k*k, h, w)
    reassembled = torch.einsum('bckhw,bkhxwy->bchxwy', patches, kernels.view(b, k*k, h, s, w, s))
    return reassembled.reshape(b, c, h*s, w*s)


def setup(a):
    def git(*args):
        return subprocess.check_output(['git', '-C', str(a.repo), *args], text=True).strip()
    assert git('rev-parse', 'HEAD') == REV
    assert not git('status', '--porcelain', '--', 'mmdet', 'configs')
    assert sha(a.deps / 'torch_dct/_dct.py') == DCT and sha(a.init) == INIT
    sys.path[:0] = [str(a.repo.resolve()), str(a.deps.resolve())]
    import mmcv
    import mmcv.ops
    assert torch.__version__.split('+')[0] == '1.13.1' and mmcv.__version__ == '1.7.2'
    assert torch.version.cuda == mmcv.ops.get_compiling_cuda_version() == '11.7'
    cv2.setNumThreads(0)
    seed_all(a.seed)
    if a.action == 'cpu':
        mmcv.ops.CARAFEPack.feature_reassemble = cpu_carafe
    else:
        assert torch.cuda.is_available()
    # Load the upstream package with the explicitly checked local MMCV port.
    # Do not write to its tree or to the environment's site-packages.
    entry = a.repo / 'mmdet/__init__.py'
    module = importlib.util.module_from_spec(importlib.util.spec_from_file_location('mmdet', str(entry)))
    sys.modules['mmdet'] = module
    src = entry.read_text(encoding='utf8')
    token = "mmcv_maximum_version = '1.5.0'"
    assert src.count(token) == 1
    exec(compile(src.replace(token, "mmcv_maximum_version = '1.7.2'"), str(entry), 'exec'), module.__dict__)
    from mmdet.models import build_detector
    from mmdet.datasets.pipelines import Compose
    import mmdet.models.roi_heads.hrf_interaction_roi_head as hrf
    original = hrf.ConvModule

    def hrf_conv(*args, dcn=None, **kwargs):
        if dcn is not None:
            assert dcn == dict(type='DCNv2', deform_groups=4, fallback_on_stride=False)
            kwargs['conv_cfg'] = dict(type='DCNv2', deform_groups=4)
        return original(*args, **kwargs)

    hrf.ConvModule = hrf_conv
    cfg = mmcv.Config.fromfile(str(a.repo/CFG))
    assert cfg.runner.max_epochs == 12 and cfg.data.samples_per_gpu == 2
    assert cfg.lr_config.step == [8, 11] and cfg.lr_config.warmup_iters == 500
    assert cfg.model.backbone.init_cfg.checkpoint == 'torchvision://resnet50'
    cfg.model.backbone.init_cfg.checkpoint = str(a.init)
    assert cfg.data.train.pipeline[2].img_scale == cfg.data.test.pipeline[1].img_scale == (800, 800)
    if a.action == 'cpu':
        cfg.data.train.pipeline[2].img_scale = cfg.data.test.pipeline[1].img_scale = (160, 160)
    cfg.data.train.update(ann_file=str(a.data/'train.json'), img_prefix=str(a.data/'images'))
    pipe = Compose([dict(type='LoadImageFromWebcam')] + cfg.data.test.pipeline[1:])
    model = build_detector(cfg.model)
    assert all(isinstance(c.conv, mmcv.ops.ModulatedDeformConv2dPack)
               for c in model.roi_head.fil_convs) and len(model.roi_head.fil_convs) == 4
    assert type(model.neck).__name__ == 'LFCP'
    assert type(model.roi_head.mask_head).__name__ == 'CRSB'
    assert model.roi_head.mask_head.dct_vector_dim == 700
    npar = sum(p.numel() for p in model.parameters())
    assert npar == 115927912
    if a.action != 'test':
        logging.disable(logging.INFO)
        model.init_weights()
        logging.disable(logging.NOTSET)
        resnet = torch.load(a.init, map_location='cpu', weights_only=True)
        for k, w in model.backbone.state_dict().items():
            if k not in resnet:
                assert k.endswith('.num_batches_tracked') and w.item() == 0
            else:
                assert torch.equal(w, resnet[k]), k
        del resnet
    model.to(a.device)
    info = dict(model='lfg', seed=a.seed, revision=REV, config=CFG, init=INIT, parameters=npar,
                mmdet=module.__version__, mmcv=mmcv.__version__, torch=str(torch.__version__),
                cuda=torch.version.cuda, torch_dct=DCT, source=sha(Path(__file__)),
                device='cpu' if a.device == 'cpu' else torch.cuda.get_device_name())
    print('LOADED', info, flush=True)
    return cfg, model, pipe, info


def train_batches(dataset, seed):
    # One pass without aspect-group padding. Pair any two remaining images.
    rng = np.random.default_rng(seed)
    pairs, tail = [], []
    for flag in np.unique(dataset.flag):
        ids = rng.permutation(np.flatnonzero(dataset.flag == flag)).tolist()
        if len(ids) % 2:
            tail.append(ids.pop())
        pairs.extend(zip(ids[::2], ids[1::2]))
    pairs.extend(zip(tail[::2], tail[1::2]))
    rng.shuffle(pairs)
    assert sorted(x for p in pairs for x in p) == list(range(len(dataset)))
    return pairs


def step(a, model, dataset, pair, optimizer, lr, check_grad=False):
    from mmcv.parallel import collate
    for pg in optimizer.param_groups:
        pg['lr'] = lr
    optimizer.zero_grad(set_to_none=True)
    examples = [dataset[i] for i in pair]
    batch = {k: v.data[0] for k, v in collate(examples, samples_per_gpu=2).items()}
    assert [r['ori_filename'] for r in batch['img_metas']] == [dataset.data_infos[i]['file_name'] for i in pair]
    batch['img'] = batch['img'].to(a.device)
    for key in ('gt_bboxes', 'gt_labels'):
        batch[key] = [v.to(a.device) for v in batch[key]]
    loss, values = model._parse_losses(model(**batch))
    assert np.isfinite(list(values.values())).all(), values
    loss.backward()
    if check_grad:
        for p in (model.roi_head.mask_head.predictor_fc3.weight, model.neck.upsample_modules[0].content_encoder.weight,
                  model.roi_head.fil_convs[0].conv.conv_offset.weight):
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm().item() > 0
    optimizer.step()
    return values


def nms(rows):
    keep = []
    for r in sorted(rows, key=lambda t: -t['score']):
        if keep and mask.iou([r['segmentation']], [s['segmentation'] for s in keep], [0]*len(keep)).max() > .60:
            continue
        keep.append(r)
        if len(keep) == 100:
            break
    return keep


@torch.no_grad()
def infer(a, model, pipe, image, iid, count):
    assert count in (1, 4)
    if a.device == 'cuda':
        torch.cuda.synchronize()
    start = perf_counter()
    rows = []
    for k in range(count):
        data = pipe(dict(img=np.ascontiguousarray(np.rot90(image, k))))
        meta = data['img_metas'][0].data
        assert not meta['flip']
        tensor = data['img'][0].unsqueeze(0).to(a.device)
        boxes, masks = model.simple_test(tensor, [meta], rescale=True)[0]
        assert len(boxes) == len(masks) == 1 and len(boxes[0]) == len(masks[0]) <= 100
        for box, pred in zip(boxes[0], masks[0]):
            arr = np.rot90(pred, -k)
            assert arr.shape == image.shape[:2] and 0 <= box[4] <= 1
            if arr.any():
                rle = mask.encode(np.asfortranarray(arr, dtype='u1'))
                rle['counts'] = rle['counts'].decode('ascii')
                rows.append(dict(image_id=iid, category_id=1, score=float(box[4]), segmentation=rle))
        if k == 0:
            first = sorted(rows, key=lambda r: -r['score'])
            if a.device == 'cuda':
                torch.cuda.synchronize()
            prefix = perf_counter()-start
    fused = nms(rows) if count == 4 else []
    if a.device == 'cuda':
        torch.cuda.synchronize()
    return (first, fused), (prefix, perf_counter()-start)


def decode(a, item):
    image = cv2.imread(str(a.data/'images'/item['file_name']), cv2.IMREAD_COLOR)
    assert image.shape[:2] == (item['height'], item['width'])
    return image


def validate(a, val, model, pipe):
    model.eval()
    rows = []
    for item in val:
        (first, _), _ = infer(a, model, pipe, decode(a, item), item['id'], 1)
        rows.extend(first)
    if not rows:
        return dict(AP=0., AP50=0., AP75=0., nonempty=False)
    with redirect_stdout(StringIO()):
        gt = COCO(str(a.data/'val.json'))
        gt.dataset['info'] = {}
        ev = COCOeval(gt, gt.loadRes(rows), 'segm')
        ev.params.catIds = [1]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return dict(AP=float(ev.stats[0]*100), AP50=float(ev.stats[1]*100),
                AP75=float(ev.stats[2]*100), nonempty=True)


def fit(a, cfg, model, pipe, info):
    from mmdet.datasets import build_dataset
    items, train_ref = prepare(a, 'train')
    val, val_ref = prepare(a, 'val')
    train = build_dataset(cfg.data.train)
    assert [r['id'] for r in train.data_infos] == [r['id'] for r in items]
    assert len(train) == 742 and len(val) == 160 and train.cat_ids == [1]
    assert cfg.optimizer == dict(type='SGD', lr=0.0025, momentum=.9, weight_decay=.0001)
    opt = torch.optim.SGD(model.parameters(), lr=.0025, momentum=.9, weight_decay=.0001)
    if a.action in ['cpu', 'smoke']:
        model.train()
        loss = step(a, model, train, (0, 1), opt, .0025*.001, True)
        print('REVERSE', loss, flush=True)
        if a.action == 'cpu':
            check_serialization(model, opt, info, train_ref, val_ref)
        model.eval()
        preds, duration = infer(a, model, pipe, decode(a, val[0]), val[0]['id'], 4)
        print('SMOKE', a.device, list(map(len, preds)), duration, flush=True)
        return
    history, best = [], None
    state = a.out/'state.pt'
    if a.resume:
        assert not (a.out/'train.json').exists()
        history, best = restore(state, model, opt, info, train_ref, val_ref)
        print('RESUMED', len(history), flush=True)
    else:
        a.out.mkdir(parents=True, exist_ok=False)
    for epoch in range(len(history)+1, 13):
        # Reseeding every epoch makes resumption independent of prior validation calls.
        seed_all(a.seed+epoch-1)
        pairs = train_batches(train, a.seed+epoch-1)
        model.train()
        torch.cuda.synchronize()
        start = perf_counter()
        losses = []
        base = .0025*(.1**int(epoch > 8))*(.1**int(epoch > 11))
        for j, pair in enumerate(pairs, 1):
            it = (epoch-1)*len(pairs)+j-1
            lr = base*(.001+.999*min(1., it/500))
            values = step(a, model, train, pair, opt, lr, it == 0)
            losses.append(values['loss'])
            if j == 1 or j % 50 == 0 or j == len(pairs):
                print('STEP', epoch, j, round(perf_counter()-start, 2), lr, values, flush=True)
        torch.cuda.synchronize()
        seconds = perf_counter()-start
        opt.zero_grad(set_to_none=True)
        start = perf_counter()
        metric = validate(a, val, model, pipe)
        history.append(dict(epoch=epoch, metrics=metric, training_seconds=seconds,
                            validation_seconds=perf_counter()-start, lr_final=lr, loss=float(np.mean(losses)),
                            permutation=hashlib.sha256(np.array(pairs, '<i8').tobytes()).hexdigest()))
        if best is None or metric['AP'] > best['AP']:
            slot = 'best_a.pt' if best is None or best['file'] != 'best_a.pt' else 'best_b.pt'
            checkpoint(a.out/slot, model.state_dict())
            best = dict(epoch=epoch, AP=metric['AP'], file=slot, weights=sha(a.out/slot))
        checkpoint(state, training_state(model, opt, info, train_ref, val_ref, history, best))
        print('EPOCH', history[-1], 'BEST', best, flush=True)
    assert len(history) == 12 and sha(a.out/best['file']) == best['weights']
    assert best['epoch'] == max(history, key=lambda r: r['metrics']['AP'])['epoch']
    assert prepare(a, 'train')[1] == train_ref and prepare(a, 'val')[1] == val_ref
    save(a.out/'train.json', dict(**info, history=history, best=best, train=train_ref, val=val_ref,
                                batch=2, side=800, samples=742*12, steps=371*12, epochs=12,
                                optimizer='SGD', momentum=.9, weight_decay=.0001, lr=.0025,
                                warmup_steps=500, step_after=[8, 11], precision='FP32',
                                seconds=sum(r['training_seconds'] for r in history),
                                peak_allocated=torch.cuda.max_memory_allocated()))
    print('DONE', best, flush=True)


def test(a, model, pipe, info):
    assert a.fit
    record = a.fit/'train.json'
    trained = read(record)
    assert all(trained[k] == v for k, v in info.items())
    assert trained['epochs'] == len(trained['history']) == 12
    best = trained['best']
    assert best['epoch'] == max(trained['history'], key=lambda r: r['metrics']['AP'])['epoch']
    assert best['file'] in ['best_a.pt', 'best_b.pt']
    w = a.fit/best['file']
    assert sha(w) == best['weights']
    model.load_state_dict(torch.load(w, map_location='cpu', weights_only=True), strict=True)
    model.eval()
    items, pins = prepare(a, 'test')
    a.out.mkdir(parents=True, exist_ok=False)
    for _ in range(4):
        infer(a, model, pipe, decode(a, items[0]), items[0]['id'], 4)
    timings = {k: [] for k in NAMES}
    files = [a.out/(k+'.jsonl') for k in NAMES]
    with files[0].open('x', encoding='utf8', newline='\n') as one, files[1].open('x', encoding='utf8', newline='\n') as four:
        for idx, item in enumerate(items, 1):
            results, durations = infer(a, model, pipe, decode(a, item), item['id'], 4)
            for k, result, duration, f in zip(NAMES, results, durations, (one, four)):
                timings[k].append(duration)
                f.write(json.dumps(dict(image_id=item['id'], coco=result), allow_nan=False, separators=(',', ':'))+'\n')
            if idx % 50 == 0:
                print('TEST', idx, round(sum(timings['lfg4']), 2), flush=True)
    assert prepare(a, 'test')[1] == pins
    report = dict(**info, domain='ssdd', split='test', images=len(items), roster=pins['roster'],
                  jpg=pins['jpg'], fit=sha(record), weights=best['weights'], epoch=best['epoch'],
                  size=800, native_pixels=False, max_dets=100, batch=1, warmup=4,
                  outputs={k: sha(f) for k, f in zip(NAMES, files)},
                  fps={k: len(v)/sum(v) for k, v in timings.items()})
    save(a.out/'receipt.json', report)
    print('TEST COMPLETE', report, flush=True)


def main():
    if not __debug__:
        raise RuntimeError('Use a Python interpreter with assertions enabled')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['cpu', 'smoke', 'train', 'test'])
    for field in ['repo', 'deps', 'init', 'data', 'fit', 'out']:
        parser.add_argument('--'+field, type=Path, required=field not in ['fit', 'out'])
    parser.add_argument('--seed', type=int, default=9201)
    parser.add_argument('--resume', action='store_true')
    a = parser.parse_args()
    assert a.action in ['cpu', 'smoke'] or a.out
    a.device = 'cpu' if a.action == 'cpu' else 'cuda'
    cfg, model, pipe, info = setup(a)
    if a.action == 'test':
        test(a, model, pipe, info)
    else:
        fit(a, cfg, model, pipe, info)


if __name__ == '__main__':
    main()
