"""Box-only inference for the three ResNet cascade checkpoints in RSI4EO HRSID-full.

Small PyTorch/torchvision adapter for the public weights and YAML configurations.
No Detectron2 dependency, training, DINO branch or mask inference. The input is
uint8 gray and the outputs are continuous XYXY pixel-edge coordinates and scores.
rot counts counterclockwise quarter turns. One tile is processed at a time.

References:
 https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/hrsid-full
 https://github.com/facebookresearch/detectron2/tree/main/detectron2/modeling
"""
from pathlib import Path
import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.ops import batched_nms, nms, roi_align
from torchvision.models import resnet50, resnet101
import yaml


def _resnet(state, depth, device):
    """Map v1.5 bottlenecks to torchvision. Both BN flavors use stored eval stats."""
    with torch.device('meta'):
        model = {50: resnet50, 101: resnet101}[depth](weights=None)
    model.fc = torch.nn.Identity()
    keys = {}
    for key in model.state_dict():
        if key.endswith('num_batches_tracked'):
            keys[key] = torch.zeros((), dtype=torch.int64, device=device)
            continue
        if key.startswith('conv1.'):
            src = 'stem.' + key
        elif key.startswith('bn1.'):
            src = 'stem.conv1.norm.' + key.split('.')[-1]
        else:
            layer, block, suffix = key.split('.', 2)
            prefix = 'res%d.%s.' % (int(layer[-1])+1, block)
            if suffix.startswith('downsample.'):
                suffix = suffix.replace('downsample.0.', 'shortcut.').replace('downsample.1.', 'shortcut.norm.')
            elif suffix.startswith('bn'):
                suffix = 'conv' + suffix[2] + '.norm.' + suffix.split('.')[-1]
            src = prefix + suffix
        keys[key] = state.pop('backbone.bottom_up.' + src)
    model.load_state_dict(keys, strict=True, assign=True)
    return model.eval().requires_grad_(False)


def _delta(boxes, delta, weights, h, w):
    """Decode class-independent deltas, clipping only to the unpadded view."""
    scale = boxes[:, 2:] - boxes[:, :2]
    d = delta.float() / weights
    centers = boxes[:, :2] + .5*scale + d[:, :2]*scale
    half = .5*scale*d[:, 2:].clamp_max(math.log(1000./16)).exp()
    y = torch.cat((centers-half, centers+half), 1)
    y[:, 0::2].clamp_(0, w)
    y[:, 1::2].clamp_(0, h)
    return y


def _pool(features, boxes, side, samples):
    """Assign proposals to FPN P2:P5 and keep coordinates in FP32 in ROIAlign."""
    with torch.autocast(device_type=boxes.device.type, enabled=False):
        area = (boxes[:, 2:] - boxes[:, :2]).prod(dim=1)
        levels = (4 + torch.log2(area.sqrt()/224. + 1.e-8)).floor().clamp_(2, 5)
        rois = torch.cat([torch.zeros_like(boxes[:, :1]), boxes.float()], 1)
        pooled = features[0].new_empty((len(boxes), features[0].size(1), side, side))
        for level, feature in enumerate(features[:4], 2):
            idx = torch.where(levels == level)[0]
            if len(idx):
                p = roi_align(feature.float(), rois[idx], side, spatial_scale=2.**(-level),
                              sampling_ratio=samples, aligned=True)
                pooled[idx] = p.to(pooled.dtype)
        return pooled


def _undo(boxes, rot, h, w):
    x0, y0, x1, y1 = boxes.T
    if rot == 1:
        return np.stack((w-y1, x0, w-y0, x1), axis=1)
    if rot == 2:
        return np.stack((w-x1, h-y1, w-x0, h-y0), axis=1)
    if rot == 3:
        return np.stack((y0, h-x1, y1, h-x0), axis=1)
    return boxes


def _tiles(length, width=384, overlap=128):
    if length <= width:
        return [0]
    return sorted(set(range(0, length-width+1, width-overlap)) | {length-width})


class Detector:
    def __init__(self, root: Path, name: str, *, device='cuda', bf16=True):
        if name not in ('r101_full', 'grown_r101_full', 'r50_micro_full'):
            raise ValueError('Unsupported detector ' + name)
        self.name = name
        self.device = torch.device(device)
        self.bf16 = bf16 and self.device.type == 'cuda'
        root = Path(root)
        cfg = yaml.safe_load((root / (name+'.yaml')).read_text(encoding='utf8'))['MODEL']
        self.box = cfg['ROI_BOX_HEAD']
        self.rpn = cfg['RPN']
        self.tiled = name == 'r50_micro_full'
        if not (cfg['BACKBONE']['NAME'] == 'build_resnet_fpn_backbone' and
                not cfg['RESNETS']['STRIDE_IN_1X1'] and
                cfg['FPN']['FUSE_TYPE'] == 'sum' and
                self.box['POOLER_TYPE'] == 'ROIAlignV2' and self.box['CLS_AGNOSTIC_BBOX_REG'] and
                cfg['ROI_HEADS']['NUM_CLASSES'] == 1 and cfg['ROI_HEADS']['NAME'] == 'CascadeROIHeads'):
            raise ValueError('Unsupported cascade geometry or backbone')
        self.mean, self.std = [self._tensor(cfg['PIXEL_' + key]).view(1, 3, 1, 1)
                               for key in ('MEAN', 'STD')]
        data = torch.load(root / (name+'.pth'), map_location='cpu', weights_only=True, mmap=True)['model']
        self.state = {k: v.to(device=self.device, dtype=torch.float32) for k,v in data.items()
                      if not k.startswith('roi_heads.mask_head.') and not k.endswith('num_batches_tracked')}
        self.backbone = _resnet(self.state, cfg['RESNETS']['DEPTH'], self.device)
        anchor = cfg['ANCHOR_GENERATOR']
        self.offset = anchor['OFFSET']
        self.cells = []
        for i,sizes in enumerate(anchor['SIZES']):
            ratios = anchor['ASPECT_RATIOS']
            cell = []
            for size in sizes:
                for ratio in ratios[i if len(ratios)>1 else 0]:
                    x = math.sqrt(size*size/ratio)/2
                    y = x*ratio
                    cell.append([-x,-y,x,y])
            self.cells.append(self._tensor(cell))
        self.rpn_delta = self._tensor(self.rpn['BBOX_REG_WEIGHTS'])
        self.stages = [self._tensor(x) for x in cfg['ROI_BOX_CASCADE_HEAD']['BBOX_REG_WEIGHTS']]
        self.min_size = cfg['PROPOSAL_GENERATOR']['MIN_SIZE']
        self._usage = set()

    def _tensor(self,x):
        return torch.tensor(x,dtype=torch.float32,device=self.device)

    def _layer(self, data, key, linear=False):
        state = self.state
        self._usage.add(key)
        weight = state[key+'.weight']
        bias = state.get(key+'.bias')
        if linear:
            return F.linear(data, weight, bias)
        value = F.conv2d(data, weight, bias, padding=weight.shape[-1]//2)
        if key+'.norm.weight' in state:
            self._usage.add(key+'.norm')
            value = F.group_norm(value, 32, state[key+'.norm.weight'], state[key+'.norm.bias'])
        return value

    def _pyramid(self, x):
        m = self.backbone
        x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
        residuals = []
        for stage in [m.layer1,m.layer2,m.layer3,m.layer4]:
            x = stage(x)
            residuals.append(x)
        result = []
        last = None
        for level in range(5,1,-1):
            cur = self._layer(residuals[level-2],'backbone.fpn_lateral%d'%level)
            if last is not None:
                cur = cur + F.interpolate(last,scale_factor=2.,mode='nearest')
            result.insert(0,self._layer(cur,'backbone.fpn_output%d'%level))
            last = cur
        result.append(F.max_pool2d(result[-1], 1, 2))
        return result

    def _proposals(self, pyramid, h, w):
        # Top-k first: decoding is independent per anchor and anchors are never truncated by image bounds.
        prefix = 'proposal_generator.rpn_head.'
        boxes, scores, levels = [], [], []
        for i,(f,cell) in enumerate(zip(pyramid,self.cells,strict=True)):
            z = F.relu(self._layer(f,prefix+'conv'))
            obj = self._layer(z,prefix+'objectness_logits')[0].permute(1,2,0).reshape(-1)
            reg = self._layer(z,prefix+'anchor_deltas')[0].permute(1,2,0).reshape(-1,4)
            val, idx = obj.topk(min(self.rpn['PRE_NMS_TOPK_TEST'],obj.numel()))
            site = idx // len(cell)
            shift = torch.stack([site % f.shape[-1],site // f.shape[-1]],dim=1)
            ref = cell[idx % len(cell)] + ((shift.float()+self.offset)*2**(i+2)).repeat(1,2)
            boxes.append(_delta(ref,reg[idx],self.rpn_delta,h,w))
            scores.append(val.float())
            levels.append(torch.full_like(idx,i))
        b,s,lvl = map(torch.cat,(boxes,scores,levels))
        valid = ((b[:,2:] - b[:,:2]) > self.min_size).all(1) & torch.isfinite(s)
        b,s,lvl = b[valid],s[valid],lvl[valid]
        keep = batched_nms(b,s,lvl,self.rpn['NMS_THRESH'])[:self.rpn['POST_NMS_TOPK_TEST']]
        return b[keep]

    def _cascade(self, features, boxes, h, w):
        probs = []
        for stage,weights in enumerate(self.stages):
            head = 'roi_heads.box_head.%d.' % stage
            predict = 'roi_heads.box_predictor.%d.' % stage
            z = _pool(features,boxes,self.box['POOLER_RESOLUTION'],self.box['POOLER_SAMPLING_RATIO'])
            for j in range(self.box['NUM_CONV']):
                z = F.relu(self._layer(z,head+'conv%d'%(j+1)))
            z = z.flatten(1)
            for j in range(self.box['NUM_FC']):
                z = F.relu(self._layer(z,head+'fc%d'%(j+1),linear=True))
            logit = self._layer(z,predict+'cls_score',linear=True)
            probs.append(logit.float().softmax(dim=1)[:,0])
            boxes = _delta(boxes,self._layer(z,predict+'bbox_pred',linear=True),weights,h,w)
        scores = sum(probs)/len(probs)
        valid = (scores>.01) & torch.isfinite(scores) & torch.isfinite(boxes).all(1)
        boxes,scores = boxes[valid],scores[valid]
        keep = nms(boxes,scores,.5)[:150]
        return boxes[keep],scores[keep]

    def _single(self, gray, size):
        h,w = gray.shape
        factor = size/min(h,w)
        rh,rw = round(h*factor),round(w*factor)
        im = cv2.resize(np.ascontiguousarray(gray),(rw,rh),interpolation=cv2.INTER_LINEAR)
        x = torch.from_numpy(im).to(self.device).float()[None,None]
        x = (x-self.mean)/self.std
        x = F.pad(x,(0,(-rw)%32,0,(-rh)%32))
        with torch.autocast(self.device.type,dtype=torch.bfloat16,enabled=self.bf16):
            features = self._pyramid(x)
            b = self._proposals(features,rh,rw)
            if len(b):
                b,s = self._cascade(features,b,rh,rw)
                missing = [k for k in self.state if k.rsplit('.',1)[0] not in self._usage]
                if missing:
                    raise ValueError('Unused detector parameters: '+str(missing))
            else:
                s = b.new_empty(0)
        return b.float().cpu().numpy()*np.asarray([w/rw,h/rh]*2,np.float32),s.float().cpu().numpy()

    @torch.inference_mode()
    def __call__(self, gray: np.ndarray, size: int, rot: int=0):
        if gray.ndim!=2 or gray.dtype!=np.uint8 or min(gray.shape)<=0 or size<=0:
            raise ValueError('Detector expects nonempty H x W uint8 and a positive target short side')
        h,w = gray.shape
        rot = int(rot)%4
        im = np.rot90(gray,rot)
        if self.tiled:
            vh,vw = im.shape
            bb,ss = [],[]
            for y in _tiles(vh):
                for x in _tiles(vw):
                    endx,endy = min(vw,x+384),min(vh,y+384)
                    b,s = self._single(im[y:endy,x:endx],size)
                    b += np.array([x,y,x,y],np.float32)
                    keep = np.ones(len(b),bool)
                    if x: keep &= b[:,0] > x+12
                    if y: keep &= b[:,1] > y+12
                    if endx<vw: keep &= b[:,2] < endx-12
                    if endy<vh: keep &= b[:,3] < endy-12
                    bb.append(b[keep])
                    ss.append(s[keep])
            b,s = np.concatenate(bb),np.concatenate(ss)
            idx = nms(torch.from_numpy(b),torch.from_numpy(s),.5).numpy()
            b,s = b[idx],s[idx]
        else:
            b,s = self._single(im,size)
        return _undo(b,rot,h,w),s
