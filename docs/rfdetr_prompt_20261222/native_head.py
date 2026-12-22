"""Native RGB-free ship refinement on RSI4EO's HRSID train images only.

Train: python -I -B -X utf8 native_head.py --work PRIVATE_DIR
Use: load_native(work)(gray_0_1, gaussian_prompt) -> [N, 2, 128, 128].
The independent sigmoid channels correspond to COCO and rounded polygon masks.
This is a task-specific adaptation of the Gaussian LIE and channel mixing
from the project's UNet++ work. No published refiner weights enter training.
"""
import argparse
import copy
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


TRAIN = 'ae97cca181d4e4b8196f16722cf6a645b0af4f74b793d984515c6eb9b2f5c92a'
SIDE = 128
SEED = 5281
STEPS = 2400
BATCH = 32
LR = 0.002
FRACTION = 0.14


def digest(file):
    h = sha256()
    with file.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def unit(n, m, stride=1, kernel=3):
    return nn.Sequential(nn.Conv2d(n, m, kernel, stride, kernel//2, bias=False),
                         nn.BatchNorm2d(m), nn.SiLU(inplace=True))


class LocalContrast(nn.Module):
    """Gaussian target sensitivity and learned axial filters on a two-scale contrast field."""
    def __init__(self):
        super().__init__()
        t = torch.arange(-2, 3, dtype=torch.float32)
        g = torch.softmax(-0.5 * t.square(), dim=0)
        self.register_buffer('gaussian', torch.outer(g, g)[None, None])
        self.local = unit(4, 8)
        self.horizontal = nn.Conv2d(8, 4, (1, 5), padding=(0, 2), bias=False)
        self.vertical = nn.Conv2d(8, 4, (5, 1), padding=(2, 0), bias=False)

    def forward(self, gray, prompt):
        log = torch.log1p(gray * 8.)
        sensitive = F.conv2d(torch.sigmoid(2 * (log - 1.)), self.gaussian, padding=2)
        near = F.avg_pool2d(log, 5, 1, 2, count_include_pad=False)
        # The reduced-resolution branch gives a wider context without a large native kernel.
        far = F.avg_pool2d(F.avg_pool2d(log, 4), 5, 1, 2, count_include_pad=False)
        far = F.interpolate(far, size=gray.shape[-2:], mode='bilinear', align_corners=False)
        c = torch.cat((sensitive, log - near, log - far, prompt), dim=1)
        latent = self.local(c)
        return torch.cat((c, gray, log, prompt.square(), gray * prompt,
                          self.horizontal(latent), self.vertical(latent)), dim=1)


class ShuffleResidual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.branch = nn.Sequential(
            unit(channels, channels//2, kernel=1),
            nn.Conv2d(channels//2, channels//2, 3, padding=1, groups=channels//2, bias=False),
            nn.BatchNorm2d(channels//2), nn.SiLU(inplace=True),
            nn.Conv2d(channels//2, channels, 1, bias=False), nn.BatchNorm2d(channels),
            nn.ChannelShuffle(2),
        )

    def forward(self, x):
        return F.silu(x + self.branch(x))


class NativeHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.lie = LocalContrast()
        self.stem = nn.Sequential(unit(16, 24), unit(24, 24))
        widths = (24, 40, 64, 96, 128)
        self.down = nn.ModuleList()
        self.up = nn.ModuleList()
        for i, (a, b) in enumerate(zip(widths, widths[1:])):
            self.down.append(nn.Sequential(unit(a, b, 2), unit(b, b), ShuffleResidual(b)))
            self.up.append(nn.Sequential(unit(a + b, a), unit(a, a)))
        self.mid = nn.Sequential(unit(128, 128), ShuffleResidual(128))
        self.out = nn.Conv2d(24, 2, 1)

    def forward(self, gray, prompt):
        x = self.lie(gray, prompt).to(memory_format=torch.channels_last)
        levels = [self.stem(x)]
        for block in self.down:
            levels.append(block(levels[-1]))
        y = self.mid(levels.pop())
        for block, skip in zip(reversed(self.up), reversed(levels)):
            y = F.interpolate(y, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            y = block(torch.cat((y, skip), dim=1))
        return self.out(y)


def load_native(work: Path) -> nn.Module:
    folder = Path(work) / 'native1'
    info = json.loads((folder/'train.json').read_bytes())
    checkpoint = folder/'ema.pt'
    if info['source'] != TRAIN or info['steps'] != STEPS or digest(checkpoint) != info['sha256']:
        raise ValueError('Unverified native head')
    net = NativeHead()
    net.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
    return net.eval()


def fit_cache(work):
    root = work/'fit'
    info = json.loads((root/'cache.json').read_bytes())
    assert info['split']=='train' and info['source']==TRAIN and info['images']==3090
    assert (info['instances'],info['kept'],info['skipped'])==(9135,8939,196)
    table = torch.empty((info['kept'],3,SIDE,SIDE), dtype=torch.uint8, device='cuda')
    bounds = torch.empty((info['kept'],4), dtype=torch.float32, device='cuda')
    ids = set()
    offset = 0
    for fn, checksum in info['files'].items():
        path = root/fn
        assert path.parent==root and digest(path)==checksum
        with np.load(path, allow_pickle=False) as arrays:
            raw, boxes, indices = arrays['pix'], arrays['boxes'], arrays['indices']
        end = offset+len(raw)
        assert raw.shape[1:]==(3,SIDE,SIDE) and raw.dtype==np.uint8
        assert raw[:,1:].max()==1 and len(indices)==len(boxes)==len(raw)
        assert np.all(raw[:,1].sum(axis=(1,2))>0) and np.all(boxes[:,2:]>=1)
        ids.update(map(tuple, indices.tolist()))
        table[offset:end].copy_(torch.from_numpy(raw))
        bounds[offset:end].copy_(torch.from_numpy(boxes))
        offset = end
    assert offset==len(ids)==len(table)
    return table, bounds


def prepare(cache, idx, training, step):
    table, bounds = cache
    batch = table[idx]
    boxes = bounds[idx]
    wh = boxes[:, 2:]
    centers = boxes[:, :2] + 0.5 * wh
    axis = torch.arange(SIDE, device=table.device)
    if training:
        # Translate each example by an independent integer number of pixels.
        # Do not resample either mask. Reflected context is used only outside
        # the translated image, where the target masks are exactly zero.
        limits = (62 - 0.5 * wh).floor().clamp(0, 17)
        delta = (torch.rand_like(wh) * (limits*2+1)).floor() - limits
        coords = axis[None,None,:] - delta.long()[:,:,None]
        pos = (SIDE-1) - ((coords % (2*SIDE-2)) - (SIDE-1)).abs()
        address = (pos[:,1,:,None]*SIDE+pos[:,0,None,:]).flatten(1)
        batch = batch.flatten(2).gather(2,address[:,None,:].expand(-1,3,-1)).view(-1,3,SIDE,SIDE)
        # Mask out reflected slivers of the target in the padded strips.
        valid = (coords>=0) & (coords<SIDE)
        batch[:,1:] *= (valid[:,1,:,None] & valid[:,0,None,:])[:,None]
        # Box prediction errors are independent of the camera translation.
        level = 0.35 + torch.rand_like(wh[:,:1]) * 0.9
        centers = centers + delta + (torch.randn_like(wh) * (.045*wh+.42) * level).clamp(-7,7)
        wh = wh * torch.exp((torch.randn_like(wh)*.11*level).clamp(-.32,.32))
    dist = (axis[None,None,:]+.5-centers[:,:,None]) / (.55*wh[:,:,None]).clamp_min(2.)
    g = (-.5 * dist.square()).exp()
    hint = (g[:,1,:,None]*g[:,0,None,:])[:,None]
    if training:
        if step & 1:
            batch, hint = batch.flip(3), hint.flip(3)
        if step & 2:
            batch, hint = batch.flip(2), hint.flip(2)
        if step & 4:
            batch, hint = batch.transpose(2,3), hint.transpose(2,3)
    gray = batch[:,:1].float()/255.
    if training:
        gain = 0.90 + 0.20 * torch.rand_like(gray[:,:,:1,:1])
        gray = (gray * gain).clamp_max(1.)
    return gray, hint, batch[:,1:].float()


def objective(y, t):
    dim = (-2,-1)
    band = F.max_pool2d(t,3,1,1) + F.max_pool2d(-t,3,1,1)
    bce = F.binary_cross_entropy_with_logits(y,t,reduction='none')
    p = y.sigmoid()
    dice = 1 - (2 * (p*t).sum(dim)+1)/((p+t).sum(dim)+1)
    edge = (bce * band).sum(dim)/band.sum(dim).clamp_min(1.)
    return (4*bce.mean(dim) + dice + .45*edge).mean()


@torch.no_grad()
def probe(net, cache, ids):
    net.eval()
    sums = []
    for ix in ids.split(16):
        gray, prompt, truth = prepare(cache,ix,False,0)
        y = net(gray,prompt).float()
        hit = y>0
        tgt = truth>0
        iou = (hit&tgt).sum((2,3))/(hit|tgt).sum((2,3)).clamp_min(1)
        sums.append(iou)
    return torch.cat(sums).mean(0).tolist()


def train(work):
    torch.cuda.set_per_process_memory_fraction(FRACTION)
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    folder = work/'native1'
    folder.mkdir(exist_ok=True)
    if (folder/'train.json').exists() or (folder/'ema.pt').exists():
        raise FileExistsError('Training outputs already exist')
    start = time.perf_counter()
    cache = fit_cache(work)
    model = NativeHead().to(device='cuda', memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.001,fused=True)
    ids = torch.randperm(len(cache[0]),device='cuda')[:160]
    before = probe(ema,cache,ids)
    print('train-only probe initial',before,'windows',len(cache[0]),flush=True)
    trace = []
    loss_sum = 0.
    for step in range(1,STEPS+1):
        ix = torch.randint(len(cache[0]), (BATCH,), device='cuda')
        gray, prompt, truth = prepare(cache,ix,True,step)
        scale = (step/100 if step<=100 else .06+.47*(1+math.cos(math.pi*(step-100)/(STEPS-100))))
        opt.param_groups[0]['lr'] = LR*scale
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            y = model(gray,prompt)
        loss = objective(y.float(),truth)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            alpha = max(.006,2./(step+1))
            torch._foreach_lerp_(list(ema.parameters()),list(model.parameters()),alpha)
            for dst, src in zip(ema.buffers(),model.buffers()):
                dst.copy_(src)
        loss_sum += float(loss.detach())
        if step==1 or step%100==0:
            record = dict(step=step, loss=loss_sum/(1 if step==1 else 99 if step==100 else 100),
                          grad_norm=float(norm), seconds=round(time.perf_counter()-start,2),
                          peak_reserved_MiB=torch.cuda.max_memory_reserved()//2**20)
            if step==1 or step%600==0:
                record['fit_mask_iou'] = probe(ema,cache,ids)
            trace.append(record)
            print(record,flush=True)
            loss_sum = 0.
    after = probe(ema,cache,ids)
    checkpoint = folder/'ema.pt'
    with checkpoint.open('xb') as f:
        torch.save(ema.cpu().state_dict(),f)
    report = dict(source=TRAIN,split='train',images=3090,total=9135,kept=len(cache[0]),skipped=196,
        cache_sha256=digest(work/'fit/cache.json'),source_sha256=digest(Path(__file__)),
        sha256=digest(checkpoint),seed=SEED,steps=STEPS,batch=BATCH,peak_lr=LR,ema_final_decay=.994,
        optimizer='AdamW',precision='BF16 autocast, FP32 loss',memory_fraction=FRACTION,
        parameters=sum(p.numel() for p in model.parameters()),trace=trace,
        probe='same 160 training windows, exact boxes, no detection evaluation',
        probe_channels=['COCO','cv2.fillPoly'],probe_initial=before,probe_final=after,
        peak_reserved_MiB=torch.cuda.max_memory_reserved()//2**20,elapsed_seconds=time.perf_counter()-start)
    with (folder/'train.json').open('x',encoding='utf8') as f:
        json.dump(report,f,allow_nan=False,indent=2)
        f.write('\n')
    loaded = load_native(work)
    assert all(torch.equal(v,loaded.state_dict()[k]) for k,v in ema.state_dict().items())
    print('verified EMA',report['sha256'],after,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--work',type=Path,required=True)
    train(parser.parse_args().work)
