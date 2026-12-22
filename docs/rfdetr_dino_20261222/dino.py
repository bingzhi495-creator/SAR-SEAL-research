"""RF-DETR Seg Nano, internal DINO residuals and live segmentation/quality heads."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent/'rfdetr_main_20261222')]
from network import nn,torch,F,modules,zero,conv
from engine import load,encode,sha,parser,json,images,STOCK
from heads_inside import OutputTap,build,mask,rgb_from,codebook,emit,native_raster
from raster import _raster


def local_cues(rgb):
    # Work before 12x12 patch aggregation. Bounded log contrast against a
    # local background with a variance floor to protect homogeneous water.
    z=torch.log1p(8*rgb.mean(1,keepdim=True))
    pool=lambda x:F.avg_pool2d(x,13,1,6,count_include_pad=False)
    mu=pool(z)
    sd=((pool(z*z)-mu*mu).clamp_min(0)+.04).sqrt()
    contrast=((z-mu)/sd).tanh()
    small=F.avg_pool2d(contrast,3,1,1,count_include_pad=False)
    # A coherent bright line has a stronger response along it than across it.
    h=F.avg_pool2d(small,(1,7),1,(0,3),count_include_pad=False)
    v=F.avg_pool2d(small,(7,1),1,(3,0),count_include_pad=False)
    return contrast, h, v


class DINOBranch(nn.Module):
    def __init__(self,kind,ops):
        super().__init__()
        assert kind in ('plain','gray','lie','sar','ps','shuffle','tem','shift')
        self.kind=kind
        self.down=conv(384,16)
        self.mix=conv(4,16,3)
        self.write=zero(nn.Conv2d(16,384,1,bias=False))
        self.block=conv(16,16,3)
        if kind not in ('plain','gray'):
            self.lie=ops['gauss'](3,3)
            self.lie.local_sum.requires_grad_(False)
        if kind=='ps':
            self.axis=nn.ModuleList([ops['snake'](16,8,9,1,i,True) for i in range(2)])
            self.axis[0].dsc_conv_y.requires_grad_(False)
            self.axis[1].dsc_conv_x.requires_grad_(False)
        if kind=='shuffle':
            self.block=ops['ShuffleUnitV1'](16,16)
        if kind=='tem':
            self.block=ops['CBAM_block'](16,16)
            self.context=ops['batch_former'](16,4,dropout=0.).encoder

    def forward(self,t,rgb):
        side=rgb.shape[-1]//12
        assert t.shape==(1,1+side**2,384)
        patch=t[:,1:]
        x=F.layer_norm(patch,(384,)).transpose(1,2).reshape(1,384,side,side)
        feature=self.down(x)
        if self.kind=='plain':
            cues=feature[:,:4]
        else:
            image=F.avg_pool2d(rgb,2,2)
            gray=image.mean(1,keepdim=True)
            if self.kind in ('gray','lie'):
                c=gray-F.avg_pool2d(gray,5,1,2,count_include_pad=False)
                a,b=gray,c
                if self.kind=='lie':
                    a,b=self.lie(image)
                cues=torch.cat([gray,c,a,b],1)
            else:
                c,h,v=local_cues(image)
                a,b=self.lie(((1+c)*.5).expand(-1,3,-1,-1).contiguous())
                cues=torch.cat([c,(h-v).abs(),a*(1+h),b*(1+v)],1)
            # Preserve a small bright target and its surrounding context.
            cues=.5*(F.avg_pool2d(cues,6,6)+F.max_pool2d(cues,6,6))
            if self.kind=='shift':
                cues=cues.roll((13,19),dims=(2,3))
        s=feature+self.mix(cues)
        u=self.block(s)
        if self.kind=='ps':
            u=u+torch.cat([op(s) for op in self.axis],1)
        if self.kind=='tem':
            pool=F.avg_pool2d(u,4,4)
            seq=pool.flatten(2).permute(2,0,1)
            ctx=self.context(seq).permute(1,2,0).reshape_as(pool)
            u=u+F.interpolate(ctx,size=side,mode='bilinear',align_corners=False)
        # No gradients through the choice of local scale. Keep the class slot untouched.
        scale=patch.detach().std(-1,keepdim=True,unbiased=False).clamp(min=1e-5)
        delta=.2*scale*self.write(u).flatten(2).transpose(1,2).tanh()
        return torch.cat([t[:,:1],patch+delta],dim=1).contiguous()


class Joint(nn.Module):
    def __init__(self,model,ops,folder,sites,init):
        super().__init__()
        self.model=model
        assert not model.training and all(not p.requires_grad for p in model.parameters())
        self.tap=OutputTap(model)
        train=json.loads((folder/'train.json').read_bytes())
        assert train['steps']==735 and train['matched']==9256
        self.heads=nn.ModuleDict(build(['lie','Q-plain'],ops,self.tap,train['init']))
        self.initial_heads={}
        for k,v in self.heads.items():
            path=folder/(k+'.pt')
            h=sha(path.read_bytes())
            assert h==train['arms'][k]['sha256']
            self.initial_heads[k]=h
            v.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
        self.branches=nn.ModuleDict()
        self.disabled=False
        self.handles=[]
        self.eval()
        enc=model.backbone[0].encoder.encoder
        assert enc.config.num_windows==1 and enc.config.num_register_tokens==0
        assert list(enc.config.out_features)==['stage3','stage6','stage9','stage12']
        for loc in sites:
            ix,kind=loc.split('-')
            layer=int(ix)
            assert 1<=layer<=11 and ix not in self.branches
            with torch.random.fork_rng(devices=[0]):
                torch.manual_seed(init)
                self.branches[ix]=DINOBranch(kind,ops).cuda()
            def modify(mod,args,y,key=ix):
                if self.disabled:
                    return y
                self.calls.append(key)
                z=self.branches[key](y[0],self.rgb)
                return (z,)+y[1:]
            self.handles.append(enc.encoder.layer[layer-1].register_forward_hook(modify))
        self.eval()

    def raw(self,batch):
        self.rgb=rgb_from(batch)
        self.calls=[]
        outputs=self.model(batch)
        assert sorted(self.calls)==sorted(self.branches)
        return outputs

    def quality(self,raw):
        return self.heads['Q-plain'](self.tap.hs,self.tap.after,raw['pred_masks'].detach(),
                     raw['pred_boxes'].detach(),raw['pred_logits'].detach(),self.rgb)

    def detail(self,indices):
        return mask(self.heads['lie'],self.tap,self.rgb,indices)

    def forward(self,batch,alpha=.65):
        raw=self.raw(batch)
        prob=raw['pred_logits'].sigmoid()
        q=self.quality(raw).sigmoid()
        p=torch.stack([(1-alpha)*prob[:,:,0]+alpha*q,prob[:,:,1]],-1)
        return p,self.detail(slice(None)),raw['pred_boxes']

    def close(self):
        self.tap.close()
        for h in self.handles:
            h.remove()


def arguments():
    p=parser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--prior',type=Path,required=True)
    p.add_argument('--name',required=True)
    p.add_argument('--sites',nargs='*',default=[])
    p.add_argument('--depth',type=int,choices=[-1,0,3,6,12],default=12)
    p.add_argument('--init',type=int,default=5221)
    p.add_argument('--limit',type=int,default=384)
    p.add_argument('--rate',type=float,default=1.)
    return p
