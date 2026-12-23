"""Single-GPU DACF-Net for the project's independent PSeg-SSDD split.

check: exercise training and validation on CPU, without exporting a model.
train: use the entire official optimisation schedule, save peak validation AP.
test: predict from a completed training receipt, then open the labels for scoring.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import cv2
import numpy as np
import torch
from pycocotools import mask

HERE = Path(__file__).resolve().parent
DOCS = HERE.parents[1]
sys.path.insert(0, str(DOCS / 'sar_transfer_20261223'))
import assess

UPSTREAM = '23e3015ee26a4a1e885528dcceb08b216809d3e9'
WEIGHTS = {
    50: ('resnet50-0676ba61.pth', '0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a',
         '944cda33a95bc1b60b7bf870ae32686804fdf9c7fa6a5ec65231d31c04d6d6b5'),
    101: ('resnet101-63fe2227.pth', '63fe2227b86e8f1f2063f43a75c84d195911b6a0eace650907dd3dc62dd49a0a',
          'fc4e75b5206eb26f541723a1fc67485f777a6e3c0f85ffde44dfdd84bf48d7aa'),
}
SPLITS = DOCS / 'sar_domain_train_20261223' / 'results' / 'split_ssdd.json'


def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()


def manifest(root, split, labels):
    ref = assess.read(SPLITS)['splits'][split]
    roster = root / (split + '_images.json')
    assert digest(roster) == ref['roster']
    items = assess.read(roster)
    assert len(items) == len({r['id'] for r in items}) == ref['images']
    h = hashlib.sha256()
    for r in items:
        assert Path(r['file_name']).name == r['file_name'] and 'segmentation' not in r
        h.update(bytes.fromhex(digest(root / 'images' / r['file_name'])))
    assert h.hexdigest() == ref['jpg']
    if labels:
        p = root / (split + '.json')
        assert digest(p) == ref['sha256']
        db = assess.read(p)
        assert db['images'] == items and len(db['annotations']) == ref['instances']
        assert all(r['category_id'] == 1 and not r['iscrowd'] and r['area'] > 0 for r in db['annotations'])
        db['info'] = {}
        return db
    return items


def setup(a):
    def git(*args):
        return subprocess.check_output(['git', '-C', str(a.repo), *args], text=True).strip()
    assert git('rev-parse', 'HEAD') == UPSTREAM
    assert not git('status', '--porcelain', '--', 'configs', 'mmdet')
    name, weight_pin, config_pin = WEIGHTS[a.depth]
    weight = a.cache / name
    cfg_path = a.repo / 'configs' / 'dacf_net' / 'ssdd' / ('dacf_resnet%d.py' % a.depth)
    assert digest(cfg_path) == config_pin and digest(weight) == weight_pin
    sys.path.insert(0, str(a.repo))
    import mmdet
    import mmcv
    import mmengine
    from mmcv.ops import get_compiling_cuda_version
    from mmengine.config import Config
    from mmengine.logging import MMLogger
    from mmengine.runner import set_random_seed
    from mmengine.runner.checkpoint import get_torchvision_models
    from mmdet.utils import register_all_modules
    from mmdet.registry import MODELS
    assert Path(mmdet.__file__).resolve().parent == (a.repo / 'mmdet').resolve()
    assert mmdet.__version__ == '3.3.0' and mmcv.__version__ == '2.1.0'
    assert get_compiling_cuda_version() == torch.version.cuda == '11.8'
    register_all_modules()
    torch.set_num_threads(4 if a.action == 'check' else 1)
    cv2.setNumThreads(1)
    MMLogger.get_instance('dacf', log_level='WARNING')
    cfg = Config.fromfile(str(cfg_path))
    assert cfg.model.backbone.init_cfg.checkpoint == 'torchvision://resnet%d' % a.depth
    url = get_torchvision_models()['resnet%d' % a.depth]
    assert url == 'https://download.pytorch.org/models/' + name
    assert cfg.randomness.deterministic and cfg.randomness.seed == 42
    assert cfg.train_cfg.max_epochs == 12 and cfg.train_cfg.val_interval == 1
    assert cfg.train_dataloader.batch_size == 4 and cfg.test_pipeline[1].scale == (512, 512)
    set_random_seed(a.seed, deterministic=True)
    # Retain deterministic cuDNN; PyTorch 2.0.1 deterministic index_put fails on scalar CUDA assignments.
    if a.action != 'check':
        torch.use_deterministic_algorithms(False)
    cfg.model.backbone.init_cfg.checkpoint = str(weight)
    net = MODELS.build(cfg.model)
    assert type(net.neck).__name__ == 'MSAGFPN' and type(net.rpn_head).__name__ == 'CAGARPNHead'
    assert type(net).__name__ == 'HybridTaskCascade' and net.roi_head.num_stages == 3
    if a.action != 'test':
        net.init_weights()
        # MMEngine reports the absent ImageNet classifier as unexpected. Verify
        # that every tensor required by the feature extractor actually loaded.
        state = torch.load(weight, map_location='cpu', weights_only=True)
        backbone = net.backbone.state_dict()
        assert set(state) - set(backbone) == {'fc.weight', 'fc.bias'}
        for k, v in backbone.items():
            if k.endswith('num_batches_tracked'):
                assert int(v) == 0
            else:
                assert torch.equal(state[k], v), k
        del state, backbone
    if a.action != 'check':
        assert torch.cuda.is_available()
        net.cuda()
    origin = dict(upstream=UPSTREAM, backbone=a.depth, init=weight_pin, url=url, config=config_pin,
                  source=digest(Path(__file__)), scorer=digest(Path(assess.__file__)), splits=digest(SPLITS),
                  params=sum(v.numel() for v in net.parameters()), seed=a.seed, cudnn_deterministic=True,
                  global_determinism=torch.are_deterministic_algorithms_enabled(), cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'],
                  versions=dict(mmdet=mmdet.__version__, torch=str(torch.__version__), mmengine=mmengine.__version__,
                                mmcv=mmcv.__version__, cuda=torch.version.cuda, pycocotools=assess.version('pycocotools')))
    print('SETUP', origin, flush=True)
    return net, cfg, origin


def loaders(a, cfg, net):
    from mmengine.runner import Runner
    from mmengine.optim import build_optim_wrapper
    from mmengine.registry import PARAM_SCHEDULERS
    c = copy.deepcopy(cfg.train_dataloader)
    c.num_workers = 0
    c.persistent_workers = False
    c.batch_size = 1 if a.action == 'check' else a.batch
    c.dataset.data_root = str(a.data)
    c.dataset.ann_file = 'train.json'
    c.dataset.data_prefix.img = 'images/'
    loader = Runner.build_dataloader(c, seed=a.seed)
    assert len(loader.dataset) == 742 and len(loader) == math.ceil(742 / c.batch_size)
    optimizer = build_optim_wrapper(net, cfg.optim_wrapper)
    schedulers = []
    for sc in copy.deepcopy(cfg.param_scheduler):
        assert sc.by_epoch is False
        sc.setdefault('end', cfg.train_cfg.max_epochs * len(loader))
        schedulers.append(PARAM_SCHEDULERS.build(sc, default_args=dict(optimizer=optimizer,
                                                                       epoch_length=len(loader))))
    return loader, optimizer, schedulers


def val_transform(cfg):
    from mmengine.dataset import Compose
    c = copy.deepcopy(cfg.test_pipeline)
    assert [x.type for x in c] == ['LoadImageFromFile', 'Resize', 'LoadAnnotations', 'PackDetInputs']
    assert c[1].keep_ratio and c[1].scale == (512, 512)
    c[0] = dict(type='mmdet.LoadImageFromNDArray')
    del c[2]
    return Compose(c)


def cpu_masked_conv(net):
    """Only the CPU smoke test lacks the compiled CUDA masked-im2col op."""
    from mmcv.ops import MaskedConv2d
    from types import MethodType

    def dense(self, features, active=None):
        assert not self.training and not features.is_cuda and active is not None
        y = torch.nn.functional.conv2d(features, self.weight, self.bias, self.stride,
                                       self.padding, self.dilation, self.groups)
        assert active.shape == y[:, 0].shape and len(y) == 1
        return y * active.unsqueeze(1)
    for layer in [net.rpn_head.conv_cls, net.rpn_head.conv_reg]:
        assert isinstance(layer, MaskedConv2d)
        layer.forward = MethodType(dense, layer)


def merge(rows):
    keep = []
    for row in sorted(rows, key=lambda x: -x['score']):
        if keep and mask.iou([row['segmentation']], [x['segmentation'] for x in keep],
                             [0] * len(keep)).max() > .60:
            continue
        keep.append(row)
        if len(keep) >= 100:
            break
    return keep


@torch.no_grad()
def infer(net, tfm, image, iid, rotate=False):
    start = perf_counter()
    rows = []
    for k in range(4 if rotate else 1):
        x = np.ascontiguousarray(np.rot90(image, k))
        item = tfm(dict(img=x, img_id=iid))
        out, = net.test_step(dict(inputs=[item['inputs']], data_samples=[item['data_samples']]))
        ins = out.pred_instances.cpu().numpy()
        assert len(ins) <= 100 and not np.any(ins.labels) and np.isfinite(ins.scores).all()
        assert tuple(out.ori_shape[:2]) == x.shape[:2]
        for i in np.argsort(-ins.scores, kind='stable'):
            region = np.rot90(ins.masks[i], -k)
            assert region.shape == image.shape[:2]
            if region.any():
                code = mask.encode(np.asfortranarray(region, dtype=np.uint8))
                code['counts'] = code['counts'].decode('ascii')
                rows.append(dict(image_id=iid, category_id=1, score=float(ins.scores[i]), segmentation=code))
        if k == 0:
            first, elapsed = list(rows), perf_counter() - start
    return first, merge(rows) if rotate else None, elapsed, perf_counter() - start


def image_for(a, r):
    im = cv2.imread(str(a.data / 'images' / r['file_name']))
    assert im.shape[:2] == (r['height'], r['width'])
    return im


def check(a, cfg, net, tr, val):
    loader, opt, sched = loaders(a, cfg, net)
    loader.batch_sampler.sampler.set_epoch(0)
    batch = next(iter(loader))
    net.train()
    logs = net.train_step(batch, opt)
    for s in sched:
        s.step()
    assert all(torch.isfinite(v) for v in logs.values())
    assert all('s%d.loss_mask' % i in logs for i in range(3))
    from io import BytesIO
    buffer = BytesIO()
    torch.save(dict(schedulers=[s.state_dict() for s in sched], optimizer=opt.state_dict(),
                    rng=generator_states(a.action == 'gpucheck')), buffer)
    buffer.seek(0)
    sample = torch.load(buffer, map_location='cpu', weights_only=True)
    buffer.close()
    restore_generators(sample['rng'])
    for s, sd in zip(sched, sample['schedulers']):
        s.load_state_dict(sd)
    opt.load_state_dict(sample['optimizer'])
    del sample
    net.eval()
    if a.action == 'check':
        cpu_masked_conv(net)
    r = val['images'][0]
    single, four, _, _ = infer(net, val_transform(cfg), image_for(a, r), r['id'], rotate=True)
    db = dict(val, images=[r], annotations=[t for t in val['annotations'] if t['image_id'] == r['id']])
    for pred in [single, four]:
        stats, _ = assess.evaluate(db, {r['id']: pred})
        assert np.isfinite(stats['AP'])
    print('SMOKE', dict(train=len(tr['images']), val=len(val['images']), batch=len(batch['inputs']), loss=float(logs['loss']),
                            pred=(len(single), len(four)), cpu_dense_mask=a.action == 'check',
                            max_allocated_bytes=0 if a.action == 'check' else torch.cuda.max_memory_allocated()), flush=True)


def guard_empty_proposals(net):
    """An empty list of levels would otherwise reach torch.cat in upstream CAGA."""
    from mmengine.structures import InstanceData
    raw = net.rpn_head._predict_by_feat_single
    net.empty_proposal_calls = 0

    def checked(*args, **kwargs):
        anchors = kwargs.get('mlvl_anchors')
        if net.training or anchors is None or any(len(x) for x in anchors):
            return raw(*args, **kwargs)
        assert all(not bool(x.any()) for x in kwargs['mlvl_masks'])
        net.empty_proposal_calls += 1
        z = kwargs['cls_scores'][0]
        return InstanceData(bboxes=z.new_empty((0, 4)), scores=z.new_empty(0),
                            labels=z.new_empty(0, dtype=torch.long))
    net.rpn_head._predict_by_feat_single = checked


def atomic_checkpoint(obj, target):
    tmp = target.with_suffix('.pending')
    torch.save(obj, tmp)
    os.replace(tmp, target)


def generator_states(cuda):
    nm, keys, pos, gauss, cache = np.random.get_state()
    return dict(python=random.getstate(), numpy=[nm, keys.tolist(), pos, gauss, cache],
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state() if cuda else None)


def restore_generators(z):
    random.setstate(z['python'])
    nm, keys, pos, gauss, cache = z['numpy']
    np.random.set_state((nm, np.asarray(keys, dtype=np.uint32), pos, gauss, cache))
    torch.set_rng_state(z['torch'])
    if z['cuda'] is not None:
        torch.cuda.set_rng_state(z['cuda'])


def best_epoch(log):
    return max(log, key=lambda r: r['val']['AP'])['epoch']


def train(a, cfg, net, origin, tr, val):
    loader, opt, sched = loaders(a, cfg, net)
    tfm = val_transform(cfg)
    total = cfg.train_cfg.max_epochs
    protocol = dict(origin=origin, training=assess.read(SPLITS)['splits']['train'],
                    validation=assess.read(SPLITS)['splits']['val'], batch=a.batch, precision='fp32',
                    epochs=total, steps_per_epoch=len(loader), selection='max val single-view mask AP, earliest tie',
                    scheduler='official per-step LinearLR 0:200 then CosineAnnealingLR 200:total',
                    optimizer='official AdamW', seed=a.seed, device=torch.cuda.get_device_name())
    restart = a.out / 'latest.pt'
    finish = a.out / 'train.json'
    history, best = [], None
    if a.resume:
        assert not finish.exists()
        state = torch.load(restart, map_location='cpu', weights_only=True)
        assert state['protocol'] == protocol and len(state['schedulers']) == len(sched)
        net.load_state_dict(state['network'], strict=True)
        opt.load_state_dict(state['optimizer'])
        for solver, sd in zip(sched, state['schedulers']):
            solver.load_state_dict(sd)
        restore_generators(state['rng'])
        history, best = state['history'], state['best']
        assert 0 < len(history) <= total and best is not None
        print('RESUME', len(history), flush=True)
        del state
    else:
        a.out.mkdir(parents=True)
        assess.save(a.out / 'plan.json', protocol)
    expected = sorted(r['id'] for r in tr['images'])
    for epoch in range(len(history) + 1, total + 1):
        net.train()
        loader.batch_sampler.sampler.set_epoch(epoch - 1)
        lrs, losses, ids = [], [], []
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = perf_counter()
        for i, batch in enumerate(loader, 1):
            ids.extend(int(x.img_id) for x in batch['data_samples'])
            rates = [float(group['lr']) for group in opt.optimizer.param_groups]
            lrs.append([min(rates), max(rates)])
            logs = net.train_step(batch, opt)
            loss = float(logs['loss'].detach())
            if not math.isfinite(loss):
                raise FloatingPointError((epoch, i, loss))
            losses.append(loss)
            for solver in sched:
                solver.step()
            if i == 1 or i % 25 == 0 or i == len(loader):
                print('STEP', epoch, i, len(loader), 'loss', round(loss, 5), 'lr', max(rates),
                      'seconds', round(perf_counter() - start, 2), flush=True)
            del logs
        torch.cuda.synchronize()
        train_s = perf_counter() - start
        peak = torch.cuda.max_memory_allocated()
        assert sorted(ids) == expected and len(losses) == len(loader)
        net.eval()
        net.empty_proposal_calls = 0
        start = perf_counter()
        pred = {r['id']: infer(net, tfm, image_for(a, r), r['id'])[0] for r in val['images']}
        scores, _ = assess.evaluate(val, pred)
        assert np.isfinite(scores['AP'])
        rec = dict(epoch=epoch, steps=len(losses), samples=len(ids), mean_loss=float(np.mean(losses)),
                   first_lr=lrs[0], last_lr=lrs[-1], train_s=train_s, val_s=perf_counter() - start,
                   peak_allocated=peak, val=scores, empty_val_views=net.empty_proposal_calls,
                   trace=hashlib.sha256(np.asarray(ids, '<i8').tobytes()).hexdigest())
        history.append(rec)
        if best_epoch(history) == epoch:
            best = {k: v.detach().cpu() for k, v in net.state_dict().items()}
        print('VALIDATION', epoch, 'AP', scores['AP'], 'best_epoch', best_epoch(history),
              'val_seconds', rec['val_s'], flush=True)
        atomic_checkpoint(dict(protocol=protocol, history=history, best=best, network=net.state_dict(),
                               optimizer=opt.state_dict(), schedulers=[s.state_dict() for s in sched],
                               rng=generator_states(True)), restart)
        print('CHECKPOINT', epoch, flush=True)
    assert len(history) == total and all(r['epoch'] == i + 1 for i, r in enumerate(history))
    path = a.out / 'model.pt'
    atomic_checkpoint(best, path)
    report = dict(protocol=protocol, history=history, weights=digest(path), reason='official epochs completed',
                  best_epoch=best_epoch(history), steps=total * len(loader), seconds=sum(r['train_s'] for r in history))
    pending = finish.with_suffix('.pending')
    pending.write_text(json.dumps(report, allow_nan=False, indent=2), encoding='utf8')
    os.replace(pending, finish)
    print('DONE', 'epochs', total, 'best_epoch', report['best_epoch'], 'seconds', report['seconds'], flush=True)


def test(a, cfg, net, origin):
    fit = a.fit / 'train.json'
    trainrec = assess.read(fit)
    p = trainrec['protocol']
    assert p['origin'] == origin and p['epochs'] == len(trainrec['history']) == 12
    assert all(r['samples'] == 742 and r['steps'] == p['steps_per_epoch'] for r in trainrec['history'])
    assert trainrec['best_epoch'] == best_epoch(trainrec['history'])
    assert trainrec['reason'] == 'official epochs completed'
    file = a.fit / 'model.pt'
    assert digest(file) == trainrec['weights']
    net.load_state_dict(torch.load(file, map_location='cpu', weights_only=True), strict=True)
    net.eval()
    tfm = val_transform(cfg)
    items = manifest(a.data, 'test', False)
    a.out.mkdir(parents=True)
    names = ('dacf', 'dacf4')
    times = {k: [] for k in names}
    with (a.out / 'dacf.jsonl').open('x', encoding='utf8') as f, (a.out / 'dacf4.jsonl').open('x', encoding='utf8') as g:
        for j, r in enumerate(items):
            image = image_for(a, r)
            if j == 0:
                for _ in range(4):
                    infer(net, tfm, image, r['id'], rotate=True)
                net.empty_proposal_calls = 0
                torch.cuda.synchronize()
            first, four, t1, t4 = infer(net, tfm, image, r['id'], rotate=True)
            for name, h, pred, t in zip(names, (f, g), (first, four), (t1, t4)):
                h.write(json.dumps(dict(image_id=r['id'], coco=pred), allow_nan=False, separators=(',', ':')) + '\n')
                times[name].append(t)
            if (j + 1) % 50 == 0:
                print('TEST', j + 1, len(items), flush=True)
    receipt = dict(origin=origin, fit=digest(fit), weights=trainrec['weights'], best_epoch=trainrec['best_epoch'],
                   images=len(items), roster=assess.read(SPLITS)['splits']['test']['roster'],
                   jpg=assess.read(SPLITS)['splits']['test']['jpg'], empty_views=net.empty_proposal_calls,
                   fps={k: len(seq) / sum(seq) for k, seq in times.items()},
                   timings={k: dict(seconds=sum(seq), median_ms=float(np.median(seq) * 1000),
                                    p95_ms=float(np.quantile(seq, .95) * 1000)) for k, seq in times.items()},
                   outputs={k: digest(a.out / (k + '.jsonl')) for k in names})
    assess.save(a.out / 'receipt.json', receipt)
    db = manifest(a.data, 'test', True)
    views = {k: assess.evaluate(db, preds)[0] for k, _, preds in assess.predictions(a.out, db)}
    assess.save(a.out / 'score.json', dict(receipt=receipt, labels=digest(a.data / 'test.json'), views=views))
    print('TEST_AP', {k: x['AP'] for k, x in views.items()}, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['check', 'gpucheck', 'train', 'test'])
    for k in ('repo', 'data', 'cache'):
        p.add_argument('--' + k, type=Path, required=True)
    p.add_argument('--out', type=Path)
    p.add_argument('--fit', type=Path)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--depth', type=int, choices=[50, 101], default=50)
    p.add_argument('--batch', type=int, choices=[1, 2, 4], default=4)
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    assert not a.resume or a.action == 'train'
    if a.action in ('train', 'test'):
        assert a.out is not None and (not a.out.exists() or a.resume)
    if a.action == 'check':
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    net, cfg, origin = setup(a)
    guard_empty_proposals(net)
    if a.action == 'test':
        assert a.fit and not a.resume
        return test(a, cfg, net, origin)
    tr = manifest(a.data, 'train', True)
    val = manifest(a.data, 'val', True)
    if a.action in ('check', 'gpucheck'):
        return check(a, cfg, net, tr, val)
    return train(a, cfg, net, origin, tr, val)


if __name__ == '__main__':
    main()
