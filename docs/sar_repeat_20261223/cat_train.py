"""Supervised native-pixel transfer of the released CAT and archived MMDet baselines.

Use the reviewed HRSID environment. Run --check for a CPU-only optimizer step
without writing any files. Production runs reserve a fresh output directory.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
COMPARE = HERE.parent / 'sar_compare_20261223'
sys.path.insert(0, str(COMPARE))
if not __debug__:
    raise RuntimeError('Use Python with assertions enabled')
if '--check' in sys.argv:
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import cat_replay as cat
from cat_replay import cv2, digest, mask, np, save
import torch

PINS = dict(ssdd='0636a5dc8483eede7a8bd3fd165b89dfd776b6631022af97ddd0e76bd646112c',
            rsdd='a8ebb2a11a19220b940249d3a9e0b52dd32e8e938836655902fe06e9c8fef77a',
            scene='5bbc74bdcbaae0fa412fdcbdedc5c52ac8ba64681866050847ca9c3c685e3dc6')
REPLAY = '21b66baed799e8c8003361e45efbcccddfad35d303ea18aa55fcff16d6bca2d7'
STANDARD = dict(config='90073786f5734f5d22cba369b9bf4b5b1774b6f83ac7915538a8c244160d0c3b',
                init='c23f3261448b4650a6e172c9c5b590c16772c40432fcfb999485766b36cc4af7')


def common():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('repo', 'weights', 'mm', 'local', 'out'):
        p.add_argument('--'+k, type=Path, required=k == 'local')
    p.add_argument('--domain', choices=list(PINS), required=True)
    p.add_argument('--model', choices=('cat', 'maskrcnn'), default='cat')
    p.add_argument('--check', action='store_true', help='one CPU smoke test, no files written')
    return p


def setup(a):
    torch.set_num_threads(4 if a.check else 1)
    cv2.setNumThreads(1)
    import mmdet, mmcv, mmengine
    from mmcv.ops import get_compiling_cuda_version
    ver = dict(torch=str(torch.__version__), mmdet=mmdet.__version__, mmcv=mmcv.__version__,
               mmengine=mmengine.__version__, mmcv_cuda=get_compiling_cuda_version(),
               torch_cuda=torch.version.cuda)
    assert ver['torch_cuda'] == ver['mmcv_cuda'] == '11.8'
    if a.model == 'cat':
        assert a.repo and a.weights and digest(COMPARE/'cat_replay.py') == REPLAY
        net, cfg = cat.setup(a)
        assert cfg['parameters'] == 54614130
        cat.load(a, net, 'cat')
        origin = dict(init=cat.WEIGHTS['cat'][1], replay=REPLAY, config=cat.SOURCES,
                      name='CAT Mask R-CNN R50 aug 6x HRSID', classes=1,
                      url='https://github.com/yeliudev/CATNet/tree/'+cat.REV)
    else:
        from mmengine.config import Config
        from mmdet.apis import init_detector
        folder = a.mm/'SAR_maskrcnn'
        config = folder/'mask-rcnn_r50_fpn_1x_coco.py'
        weight = folder/'epoch_50.pth'
        assert digest(config) == STANDARD['config'] and digest(weight) == STANDARD['init']
        cfg = Config.fromfile(str(config))
        cfg.test_dataloader.dataset.type = 'CocoDataset'
        cfg.test_dataloader.dataset.metainfo = dict(classes=('ship',))
        net = init_detector(cfg, checkpoint=None, device='cpu')
        # This is the exact local training archive audited by sar_compare/replay.py.
        # Its MMEngine metadata is not a weights-only pickle in torch 2.0.
        checkpoint = torch.load(weight, map_location='cpu', weights_only=False)
        assert tuple(checkpoint['meta']['dataset_meta']['classes']) == ('ship',)
        assert checkpoint['meta']['epoch'] == 50
        net.load_state_dict(checkpoint['state_dict'], strict=True)
        net.dataset_meta = checkpoint['meta']['dataset_meta']
        del checkpoint
        assert sum(x.numel() for x in net.parameters()) == 44396336
        origin = dict(STANDARD, name='Local HRSID Mask R-CNN R50 FPN epoch 50', classes=80)
    assert net.roi_head.bbox_head.num_classes == net.roi_head.mask_head.num_classes == origin['classes']
    assert net.backbone.frozen_stages == 1
    origin.update(versions=ver, parameters=sum(x.numel() for x in net.parameters()),
                  rcnn=dict(net.test_cfg.rcnn), pad_divisor=net.data_preprocessor.pad_size_divisor)
    return net, origin


def image_bytes(folder, r):
    name = r['file_name']
    assert Path(name).name == name and name.lower().endswith('.jpg')
    return (folder/'images'/name).read_bytes()


def decode(raw, r):
    im = cv2.imdecode(np.frombuffer(raw, 'u1'), cv2.IMREAD_GRAYSCALE)
    assert im.shape == (r['height'], r['width']) and max(im.shape) <= 800
    return im


def canvas(im):
    h, w = im.shape
    y, x = (800-h)//2, (800-w)//2
    out = np.zeros((800, 800), 'u1')
    out[y:y+h, x:x+w] = im
    return out, (y, x, h, w)


class Train:
    def __init__(self, folder, domain, seed):
        from mmdet.structures.mask import BitmapMasks
        from mmdet.structures import DetDataSample
        from mmengine.structures import InstanceData
        self.types = (BitmapMasks, DetDataSample, InstanceData)
        ann = folder/'train.json'
        assert digest(ann) == PINS[domain]
        db = json.loads(ann.read_bytes())
        self.items = db['images']
        self.annotations = defaultdict(list)
        for r in db['annotations']:
            assert r['category_id'] == 1 and not r.get('iscrowd', 0)
            self.annotations[r['image_id']].append(r)
        assert len(self.items) == len(self.annotations)
        assert {r['id'] for r in self.items} == self.annotations.keys()
        self.raw = []
        chain = hashlib.sha256()
        for r in self.items:
            raw = image_bytes(folder, r)
            self.raw.append(raw)
            chain.update(hashlib.sha256(raw).digest())
        self.meta = dict(train=PINS[domain], images=len(self.items), instances=len(db['annotations']),
                         jpg=chain.hexdigest())
        self.rng = np.random.default_rng(seed)
        self.order = []
        self.trace = hashlib.sha256()

    def sample(self):
        BitmapMasks, DetDataSample, InstanceData = self.types
        if not self.order:
            self.order = self.rng.permutation(len(self.items)).tolist()
        j = self.order.pop()
        row = self.items[j]
        i = row['id']
        im, (y, x, h, w) = canvas(decode(self.raw[j], row))
        ann = self.annotations[i]
        boxes = np.array([r['bbox'] for r in ann], dtype='f')
        boxes[:, 2:] += boxes[:, :2]
        boxes += [x, y, x, y]
        masks = np.zeros((len(ann), 800, 800), 'u1')
        for k, r in enumerate(ann):
            m = mask.merge(mask.frPyObjects(r['segmentation'], h, w))
            masks[k, y:y+h, x:x+w] = mask.decode(m)
        # CAT aug 6x samples each of identity, H, V and both flips with p=.25.
        flip = int(self.rng.integers(4))
        self.trace.update(np.array([i, flip], '<i8').tobytes())
        if flip & 1:
            boxes[:, [0, 2]] = 800 - boxes[:, [2, 0]]
            im, masks = im[:, ::-1], masks[:, :, ::-1]
        if flip & 2:
            boxes[:, [1, 3]] = 800 - boxes[:, [3, 1]]
            im, masks = im[::-1], masks[:, ::-1]
        assert np.all(boxes[:, 2:] > boxes[:, :2]) and np.all(masks.any(axis=(1, 2)))
        sample = DetDataSample(metainfo=dict(img_id=i, img_shape=(800, 800), ori_shape=(800, 800),
                                             scale_factor=(1., 1.), flip=bool(flip),
                                             flip_direction=(None, 'horizontal', 'vertical', 'diagonal')[flip]))
        sample.gt_instances = InstanceData(bboxes=torch.from_numpy(boxes),
            labels=torch.zeros(len(ann), dtype=torch.long),
            masks=BitmapMasks(np.ascontiguousarray(masks), 800, 800))
        sample.ignored_instances = InstanceData(bboxes=torch.empty(0, 4), labels=torch.empty(0, dtype=torch.long))
        return torch.from_numpy(np.ascontiguousarray(im)).expand(3, -1, -1), sample

    def batch(self, n):
        images, samples = zip(*(self.sample() for _ in range(n)))
        return dict(inputs=list(images), data_samples=list(samples))


def gain(p):
    if p < .05:
        return .001 + .999*p/.05
    return .01 + .495*(1 + math.cos(math.pi*(min(1., p)-.05)/.95))


def equivalent(n, t, first):
    return (t-first)*n/(n-1) if n >= 2 else 0.


def train(a):
    assert a.batch >= 1 and a.seed >= 0
    assert a.check or (a.out and (a.steps or a.max_seconds or a.replay_schedule))
    assert a.steps is None or a.steps > 0
    assert a.max_seconds is None or (math.isfinite(a.max_seconds) and a.max_seconds > 0)
    assert not (a.max_seconds and a.steps == 1)
    lr = a.lr if a.lr is not None else .01*a.batch/8
    assert math.isfinite(lr) and lr > 0
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = 'cpu' if a.check else 'cuda'
    if not a.check:
        assert torch.cuda.is_available()
        torch.cuda.reset_peak_memory_stats()
        a.out.mkdir(parents=True)
    start = perf_counter()
    net, origin = setup(a)
    data = Train(a.local/a.domain, a.domain, a.seed)
    net.to(device).train()
    params = [v for v in net.parameters() if v.requires_grad]
    frozen = [k for k, v in net.named_parameters() if not v.requires_grad]
    assert frozen and all(k.startswith(('backbone.conv1.', 'backbone.bn1.', 'backbone.layer1.')) for k in frozen)
    opt = torch.optim.SGD(params, lr=lr, momentum=.9, weight_decay=.0001)
    replay = None
    if a.replay_schedule:
        assert not a.check and not a.steps and not a.max_seconds
        replay = json.loads(a.replay_schedule.read_bytes())
        assert (a.domain, a.model, a.batch, a.seed, lr, origin['init'], data.meta['jpg']) == (
            replay['domain'], replay['model'], replay['batch'], replay['seed'], replay['lr'],
            replay['init'], replay['jpg'])
    steps = 1 if a.check else (replay['steps'] if replay else a.steps)
    cap = None if a.check else a.max_seconds
    print('READY', a.model, a.domain, device, data.meta, 'LR', lr, 'batch', a.batch, flush=True)
    if not a.check:
        torch.cuda.synchronize()
    setup_s = perf_counter()-start
    trace, rates, durations, losses = [], [], [], []
    stop = 'steps'
    first = 0.
    while steps is None or len(rates) < steps:
        step_start = perf_counter()
        j = len(rates)
        if cap is not None:
            # The first completed update establishes the time origin. Neither
            # preparation nor the duration of that update enters the budget.
            progress = equivalent(j, step_start, first)/cap
            if j >= 2:
                reserve = max(.25, 1.30*max(durations[1:][-20:]))
                if equivalent(j+1, step_start+reserve, first) >= cap:
                    stop = 'max_seconds'
                    break
        else:
            progress = j/max(1, steps-1)
        rate = replay['rates'][j] if replay else lr*gain(progress)
        opt.param_groups[0]['lr'] = rate
        opt.zero_grad(set_to_none=True)
        batch = net.data_preprocessor(data.batch(a.batch), training=True)
        terms = net(**batch, mode='loss')
        loss, logs = net.parse_losses(terms)
        assert 'loss_mask' in logs and 'loss_rpn_cls' in logs and 'loss_bbox' in logs
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 35., error_if_nonfinite=True)
        opt.step()
        value = float(loss.detach())
        if not math.isfinite(value):
            raise FloatingPointError('Nonfinite training loss')
        if not a.check:
            torch.cuda.synchronize()
        last = perf_counter()
        if not j:
            first = last
        rates.append(rate)
        durations.append(last-step_start)
        losses.append(value)
        if j < 3 or (j+1)%50 == 0:
            record = dict(step=j+1, seconds=last-start, equivalent_seconds=equivalent(j+1, last, first),
                          lr=rate, norm=float(norm),
                          losses={k: float(v) for k, v in logs.items()})
            trace.append(record)
            print('STEP', record, flush=True)
        del terms, logs, batch, loss, norm
    if not rates:
        raise RuntimeError('Time cap exhausted before first step')
    elapsed = last-start
    measured = equivalent(len(rates), last, first) if len(rates) > 1 else None
    if a.check:
        print('CPU CHECK', a.model, a.domain, 'params', origin['parameters'],
              'trainable', sum(p.numel() for p in params), 'sec', elapsed, flush=True)
        return
    if replay:
        assert data.trace.hexdigest() == replay['sampling']
    if cap is not None and measured > cap:
        raise RuntimeError(f'Equivalent time {measured:.3f} exceeded {cap}. No qualified weights exported.')
    p = a.out/'model.pt'
    with p.open('xb') as f:
        torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, f)
    report = dict(domain=a.domain, model=a.model, source=digest(Path(__file__)), **origin, **data.meta,
        seed=a.seed, elapsed=elapsed, seconds=elapsed, setup_seconds=setup_s, first_seconds=first-start,
        optimization_seconds=elapsed-setup_s, equivalent_seconds=measured,
        budget_formula='(elapsed-first_seconds)*steps/(steps-1); first completed update is time origin',
        steps=len(rates), steps_cap=a.steps, max_seconds=cap, reason=stop, batch=a.batch,
        samples=len(rates)*a.batch, sampling=data.trace.hexdigest(), weights=digest(p),
        optimizer='SGD', momentum=.9, weight_decay=.0001, grad_clip=35., lr=lr,
        schedule='5% linear warmup from 0.001 then cosine to 0.01 of LR', rates=rates,
        replay_schedule=digest(a.replay_schedule) if replay else None, trace=trace,
        mean_loss=float(np.mean(losses)), last_loss=losses[-1], last50_loss=float(np.mean(losses[-50:])),
        trainable=sum(p.numel() for p in params), frozen_stages=1, norm_eval=net.backbone.norm_eval,
        augmentation='uniform identity/H/V/HV', native_pixels=True, size=800, precision='FP32',
        peak_allocated=torch.cuda.max_memory_allocated(), device=torch.cuda.get_device_name())
    save(a.out/'train.json', report)
    print('DONE', a.model, a.domain, len(rates), elapsed, report['weights'], flush=True)


if __name__ == '__main__':
    parser = common()
    parser.add_argument('--seed', type=int, default=9201)
    parser.add_argument('--batch', type=int, default=2)
    parser.add_argument('--lr', type=float, help='default 0.01*batch/8, pass 0.01 for unscaled CAT LR')
    parser.add_argument('--steps', type=int)
    parser.add_argument('--max-seconds', type=float)
    parser.add_argument('--replay-schedule', type=Path)
    try:
        train(parser.parse_args())
    except torch.cuda.OutOfMemoryError:
        print('GPU OOM. Run again from the original initialization with --batch 1 and a fresh --out.', flush=True)
        raise
