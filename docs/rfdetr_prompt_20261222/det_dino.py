"""ResNet-50 + DINO box branch for RSI4EO HRSID full and tiled checkpoints.

Requires only each downloaded EMA state, its matching YAML, and local packages.
No from_pretrained calls, no Detectron2 or external backbone files. The ViT
receives the pad-to-32 canvas. Registered and class tokens never enter FPN.
See https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/hrsid-full
"""
from pathlib import Path
import math

import numpy as np
import torch
from torch.nn import functional as F
from torchvision.ops import nms
import yaml

if __package__:
    from .detector import Detector as Base, _resnet, _tiles, _undo
else:
    from detector import Detector as Base, _resnet, _tiles, _undo


def _vit(kind, params, device):
    """Construct on meta and bind the provided weights with strict shape checking."""
    if kind == 'sat':
        from transformers import DINOv3ViTConfig, DINOv3ViTModel
        config = DINOv3ViTConfig(hidden_size=1024, num_hidden_layers=24,
                                 num_attention_heads=16, intermediate_size=4096,
                                 image_size=224, patch_size=16, num_register_tokens=4,
                                 layer_norm_eps=1e-5, rope_theta=100., hidden_act='gelu',
                                 pos_embed_rescale=2., key_bias=False, query_bias=True,
                                 value_bias=True, use_gated_mlp=False, attn_implementation='sdpa')
        model_type = DINOv3ViTModel
    elif kind == 'dinov2':
        from transformers import Dinov2Config, Dinov2Model
        config = Dinov2Config(hidden_size=1024, num_hidden_layers=24,
                              num_attention_heads=16, image_size=518,
                              patch_size=14, layer_norm_eps=1e-6, mlp_ratio=4,
                              hidden_act='gelu', qkv_bias=True, attn_implementation='sdpa')
        model_type = Dinov2Model
    else:
        raise ValueError(kind)
    with torch.device('meta'):
        vit = model_type(config)
    expected = set(vit.state_dict())
    aliases = {'.attention.q_proj.': '.attention.attention.query.',
               '.attention.k_proj.': '.attention.attention.key.',
               '.attention.v_proj.': '.attention.attention.value.',
               '.attention.o_proj.': '.attention.output.dense.'}
    state = {}
    for key, value in params.items():
        name = key
        if name not in expected and kind == 'dinov2':
            for old,new in aliases.items():
                name = name.replace(old,new)
        if name not in expected and kind == 'sat':
            name = name.removeprefix('model.')
        if name in state:
            raise ValueError('Ambiguous ViT parameter ' + key)
        state[name] = value
    vit.load_state_dict(state,strict=True,assign=True)
    if kind == 'sat':
        # Non-persistent inverse frequencies are derived from config, not serialized.
        owner = getattr(vit, 'model', vit)
        owner.rope_embeddings = type(owner.rope_embeddings)(config)
    if any(t.is_meta for t in (*vit.parameters(), *vit.buffers())):
        raise ValueError('Missing non-persistent buffers')
    return vit.to(device).eval().requires_grad_(False)


class Detector(Base):
    def __init__(self, root: Path, name: str, *, device='cuda', bf16=True):
        if name not in ('dinov2_detector_full','dinov2_tiled_full',
                        'sat_detector_fixed','sat_micro_full'):
            raise ValueError('Unsupported hybrid detector ' + name)
        root = Path(root)
        self.name = name
        self.device = torch.device(device)
        self.bf16 = bf16 and self.device.type == 'cuda'
        self.tiled = False
        self.window = {'sat_micro_full':384,'dinov2_tiled_full':512}.get(name,0)
        cfg = yaml.safe_load((root / (name+'.yaml')).read_text(encoding='utf8'))['MODEL']
        self.kind = cfg.get('DINO_KIND','sat')
        self.mix = float(cfg['DINO_FIXED_FUSION'])
        self.box = cfg['ROI_BOX_HEAD']
        self.rpn = cfg['RPN']
        if not (cfg['BACKBONE']['NAME']=='build_dino_hybrid_fpn' and
                cfg['RESNETS']['DEPTH']==50 and not cfg['RESNETS']['STRIDE_IN_1X1'] and
                cfg['FPN']['FUSE_TYPE']=='sum' and self.mix>0 and
                self.box['POOLER_TYPE']=='ROIAlignV2' and self.box['CLS_AGNOSTIC_BBOX_REG'] and
                cfg['ROI_HEADS']['NUM_CLASSES']==1 and cfg['ROI_HEADS']['NAME']=='CascadeROIHeads'):
            raise ValueError('Not the fixed-fusion hybrid cascade')
        self.mean,self.std = [self._tensor(cfg['PIXEL_'+key]).view(1,3,1,1) for key in ('MEAN','STD')]
        self.sat_scale = self._tensor([.229/.213,.224/.156,.225/.143]).view(1,3,1,1)
        self.sat_shift = self._tensor([(.485-.430)/.213,(.456-.411)/.156,(.406-.296)/.143]).view(1,3,1,1)
        data = torch.load(root/(name+'.pth'),map_location='cpu',weights_only=True,mmap=True)['model']
        prefix = 'backbone.bottom_up.'
        params = {}
        projections = {}
        self.state = {}
        for key,v in data.items():
            if key.startswith('roi_heads.mask_head.') or key.endswith('.num_batches_tracked'):
                continue
            if key.startswith(prefix+'dino.'):
                params[key[len(prefix+'dino.'):]] = v
            elif key.startswith(prefix+'projections.'):
                projections[key[len(prefix+'projections.'):]] = v
            elif key == prefix+'gates':
                continue  # Unused in fixed fusion.
            else:
                k = key.replace(prefix+'cnn.',prefix)
                self.state[k] = v.to(self.device,dtype=torch.float32)
        self.backbone = _resnet(self.state,50,self.device)
        self.vit = _vit(self.kind,params,self.device)
        # The fixed path applies GN without learned affine terms.
        self.projections = [projections.pop('%d.0.weight'%j).to(self.device,dtype=torch.float32)
                            for j in range(4)]
        unused_affines = {f'{j}.1.{key}' for j in range(4) for key in ('weight','bias')}
        if not set(projections) <= unused_affines:
            raise ValueError('Unknown hybrid parameters: ' + str(set(projections)-unused_affines))
        anchors = cfg['ANCHOR_GENERATOR']
        self.offset = anchors['OFFSET']
        self.cells = []
        for i,sizes in enumerate(anchors['SIZES']):
            ratios = anchors['ASPECT_RATIOS']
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

    def _pyramid(self, x):
        h,w = x.shape[-2:]
        if self.kind=='dinov2':
            skip,norm = 1,self.vit.layernorm
            ph,pw = max(1,round(h/14)),max(1,round(w/14))
            dx = F.interpolate(x,size=(ph*14,pw*14),mode='bilinear',align_corners=False)
        else:
            skip,norm = 5,self.vit.norm
            ph,pw = h//16,w//16
            dx = x*self.sat_scale+self.sat_shift
        states = self.vit(pixel_values=dx,output_hidden_states=True,return_dict=True).hidden_states
        if len(states)!=25:
            raise ValueError('Expected embedding plus 24 transformer blocks')
        m = self.backbone
        x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
        fused = []
        for j,stage in enumerate((m.layer1,m.layer2,m.layer3,m.layer4)):
            x = stage(x)
            tokens = norm(states[6*(j+1)])[:,skip:]
            fmap = tokens.transpose(1,2).reshape(x.shape[0],1024,ph,pw)
            residual = F.group_norm(F.conv2d(fmap,self.projections[j]),32)*self.mix
            fused.append(x+F.interpolate(residual,size=x.shape[-2:],mode='bilinear',align_corners=False))
        result = []
        last = None
        for level in range(5,1,-1):
            cur = self._layer(fused[level-2],'backbone.fpn_lateral%d'%level)
            if last is not None:
                cur = cur+F.interpolate(last,scale_factor=2.,mode='nearest')
            result.insert(0,self._layer(cur,'backbone.fpn_output%d'%level))
            last = cur
        result.append(F.max_pool2d(result[-1],1,2))
        return result

    @torch.inference_mode()
    def __call__(self,gray: np.ndarray,size: int,rot: int=0):
        if not self.window:
            return super().__call__(gray,size,rot)
        if gray.ndim!=2 or gray.dtype!=np.uint8 or min(gray.shape)<=0 or size<=0:
            raise ValueError('Expected a nonempty H x W uint8 array and positive size')
        rot = int(rot)%4
        im = np.rot90(gray,rot)
        h,w = im.shape
        tile = self.window
        boxes,scores = [],[]
        for y in _tiles(h,tile,128):
            for x in _tiles(w,tile,128):
                right,bottom = min(x+tile,w),min(y+tile,h)
                b,s = self._single(im[y:bottom,x:right],size)
                b += np.array([x,y,x,y],np.float32)
                keep = np.ones(len(b),bool)
                if x>0: keep &= b[:,0]>x+12
                if y>0: keep &= b[:,1]>y+12
                if right<w: keep &= b[:,2]<right-12
                if bottom<h: keep &= b[:,3]<bottom-12
                boxes.append(b[keep])
                scores.append(s[keep])
        b,s = np.concatenate(boxes),np.concatenate(scores)
        idx = nms(torch.from_numpy(b),torch.from_numpy(s),.5).numpy()
        return _undo(b[idx],rot,*gray.shape),s[idx]
