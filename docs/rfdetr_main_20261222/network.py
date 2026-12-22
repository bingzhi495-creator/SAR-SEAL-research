"""Residual insertions on the actual RF-DETR forward path, without editing the installation."""
from pathlib import Path
import sys
import torch
from torch import nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent/'rfdetr_ops_20261222'),
                str(HERE.parent/'rfdetr_geofield_20261221/real')]
from source_heads import modules
from rfdetr.utilities.tensors import nested_tensor_from_tensor_list


def conv(c,d,k=1):
    return nn.Sequential(nn.Conv2d(c,d,k,padding=k//2,bias=False),nn.GroupNorm(4,d),nn.SiLU())


def zero(layer):
    nn.init.zeros_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


class Spatial(nn.Module):
    """Fuse sensor contrast and local shape at DINO, neck or spatial mask features."""
    def __init__(self,c,name,ops):
        super().__init__()
        self.name=name
        self.down=conv(c,16)
        if name in ('lie','learn','tem','ps','mix','gray'):
            if name!='gray':
                self.lie=ops['lie' if name=='learn' else 'gauss'](3,3)
            self.img=conv(2,16,3)
        if name in ('shuffle','mix'):
            self.block=ops['ShuffleUnitV1'](16,16)
        elif name in ('cbam','tem'):
            self.block=ops['CBAM_block'](16,16)
        elif name in ('snake','ps'):
            self.block=nn.Identity()
        else:
            assert name in ('conv','lie','learn','gray')
            self.block=conv(16,16,3)
        if name in ('snake','ps','mix'):
            self.axes=nn.ModuleList([ops['snake'](16,8,9,1,i,True) for i in range(2)])
        if name=='tem':
            # The old batch_former attended over images. Here each spatial site is a token.
            self.encoder=ops['batch_former'](16,4,dropout=0.).encoder
        self.out=zero(nn.Conv2d(16,c,1,bias=False))

    def forward(self,x,rgb):
        s=self.down(x)
        if hasattr(self,'img'):
            raw=F.interpolate(rgb,size=x.shape[2:],mode='area')
            if hasattr(self,'lie'):
                pair=torch.cat(self.lie(raw),1)
            else:
                gray=raw.mean(1,keepdim=True)
                pair=torch.cat([gray,gray-F.avg_pool2d(gray,3,1,1)],1)
            xy=self.img(pair)
            s=s+xy
        z=self.block(s)
        if hasattr(self,'axes'):
            v=[op(s) for op in self.axes]
            if self.name in ('ps','mix'):
                v=[f*(1+.5*g.tanh()) for f,g in zip(v,xy.chunk(2,1))]
            z=z+torch.cat(v,1)
        if hasattr(self,'encoder'):
            pooled=.5*(F.adaptive_max_pool2d(z,12)+F.adaptive_avg_pool2d(z,12))
            seq=pooled.flatten(2).permute(2,0,1)
            att=self.encoder(seq).permute(1,2,0).reshape_as(pooled)
            z=z+F.interpolate(att,size=z.shape[2:],mode='bilinear',align_corners=False)
        return x+self.out(z)


class Query(nn.Module):
    """Fuse proposal-local appearance before the next decoder layer or terminal heads."""
    def __init__(self,name,ops):
        super().__init__()
        self.name=name
        assert name in ('mlp','grid','lie','ps','shuffle','cbam')
        self.compress=conv(256,16)
        self.embed=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,32),nn.SiLU())
        self.appearance=nn.Identity() if name in ('mlp','grid') else Spatial(16,name,ops)
        self.write=nn.Sequential(nn.Linear(64,64),nn.SiLU(),zero(nn.Linear(64,256,bias=False)))
        self.register_buffer('grid',torch.tensor([(i,j) for i in (-.45,0,.45) for j in (-.45,0,.45)]))

    def forward(self,q,memory,ref,rgb):
        b,n,c=memory.shape
        assert n==48*48 and ref.shape[-1]==4
        local=self.embed(q)
        if self.name=='mlp':
            return q+self.write(torch.cat([local,local],-1))
        field=self.compress(memory.transpose(1,2).reshape(b,c,48,48))
        if not isinstance(self.appearance,nn.Identity):
            field=self.appearance(field,rgb)
        points=ref[:,:,:2].unsqueeze(2)+ref[:,:,2:].unsqueeze(2)*self.grid
        f=F.grid_sample(field,2*points-1,align_corners=False,padding_mode='border').transpose(1,2)
        return q+self.write(torch.cat([local,f.mean(-1),f.amax(-1)],-1))


class Arm(nn.Module):
    def __init__(self,tag,ops):
        super().__init__()
        self.parts=nn.ModuleDict()
        if tag=='base':
            return
        for spec in tag.split('+'):
            loc,kind=spec.split('-')
            assert loc in ('d1','d2','d3','d4','neck','q2','q4','m1','m2','m4','post') and loc not in self.parts
            self.parts[loc]=Query(kind,ops) if loc.startswith('q') else Spatial(384 if loc.startswith('d') else 256,kind,ops)


def make_arms(tags,ops,init):
    result={}
    for tag in tags:
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(init)
            result[tag]=Arm(tag,ops).cuda()
    return result


class Fusion:
    """Each lane is a separate model on the same image. Original detector is always in eval."""
    def __init__(self,model,arms):
        self.model=model
        self.arms=list(arms.values())
        self.locs=set(k for a in self.arms for k in a.parts)
        self.k=len(self.arms)
        self.handles=[]
        self.calls={k:0 for k in self.locs}
        enc=model.backbone[0].encoder
        if self.k>1:
            self.handles.append(enc.register_forward_pre_hook(lambda m,inp:(inp[0][:1],)))
        self.handles.append(enc.register_forward_hook(self.features))
        self.handles.append(model.backbone[0].projector.register_forward_hook(self.neck))
        for loc,layer in [('m1',model.segmentation_head.blocks[0]),('m2',model.segmentation_head.blocks[1]),
                          ('m4',model.segmentation_head.blocks[3]),('post',model.segmentation_head.spatial_features_proj)]:
            if loc in self.locs:
                self.handles.append(layer.register_forward_hook(lambda mod,args,y,k=loc:self.apply(k,y)))
        for loc,step in [('q2',1),('q4',3)]:
            if loc in self.locs:
                def fuse(mod,args,kwargs,y,k=loc):
                    return self.apply(k,y,args[1],kwargs['reference_points'][:,:,0])
                self.handles.append(model.transformer.decoder.layers[step].register_forward_hook(fuse,with_kwargs=True))

    def apply(self,loc,x,*extra):
        if loc not in self.locs:
            return x
        self.calls[loc]+=1
        out=[]
        for i,a in enumerate(self.arms):
            v=x[i:i+1]
            if loc in a.parts:
                v=a.parts[loc](v,*(e[i:i+1] for e in extra),self.rgb)
            out.append(v)
        return torch.cat(out,0)

    def features(self,mod,args,values):
        assert len(values)==4 and values[0].shape==(1,384,48,48)
        return [self.apply('d'+str(i+1),t.expand(self.k,-1,-1,-1)) for i,t in enumerate(values)]

    def neck(self,mod,args,y):
        assert len(y)==1
        return [self.apply('neck',y[0])]

    def __call__(self,batch):
        assert batch.tensors.shape==(1,3,576,576) and not self.model.training
        x=batch.tensors
        self.rgb=(x*x.new_tensor([.229,.224,.225])[None,:,None,None]+
                  x.new_tensor([.485,.456,.406])[None,:,None,None]).clamp(0,1)
        if self.k>1:
            batch=nested_tensor_from_tensor_list([x[0]]*self.k,block_size=24)
        self.calls={k:0 for k in self.locs}
        pred=self.model(batch)
        assert all(v==1 for v in self.calls.values()),self.calls
        return {k:pred[k] for k in ['pred_masks','pred_boxes','pred_logits']}

    def close(self):
        for h in self.handles:
            h.remove()
