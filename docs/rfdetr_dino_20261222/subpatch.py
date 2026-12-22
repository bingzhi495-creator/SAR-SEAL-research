"""Retain within-patch locations in DINO. Optional query-conditioned subcell readout."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import fit_joint as fj
from dino import (Joint,local_cues,nn,conv,zero,F,torch,arguments,modules,load,json)


class Cells(nn.Module):
    def __init__(self,name,ops):
        super().__init__()
        assert name in ('pooled','cells','bridge','misaligned','graybridge')
        self.kind=name
        self.down=conv(384,16)
        self.embed=conv(36,16)
        self.context=ops['ShuffleUnitV1'](16,16)
        self.write=zero(nn.Conv2d(16,384,1,bias=False))
        self.read=name in ('bridge','misaligned','graybridge')
        if self.read:
            self.expand=nn.Sequential(nn.Conv2d(16,8*9,1),nn.PixelShuffle(3))
            self.output=nn.Sequential(conv(12,12,3),zero(nn.Conv2d(12,8,1,bias=False)))
            self.coef=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,8),nn.Tanh())
        if name!='graybridge':
            self.lie=ops['gauss'](3,3)
            self.lie.local_sum.requires_grad_(False)

    def forward(self,t,rgb):
        assert t.shape==(1,2305,384)
        p=t[:,1:]
        x=self.down(F.layer_norm(p,(384,)).transpose(1,2).reshape(1,384,48,48))
        image=F.avg_pool2d(rgb,2,2)
        c,h,v=local_cues(image)
        if self.kind=='graybridge':
            a,b=h-c,v-c
        else:
            a,b=self.lie(((1+c)*.5).expand(-1,3,-1,-1).contiguous())
        z=torch.cat([c,(h-v).abs(),a*(1+h),b*(1+v)],1)
        grid=.5*(F.avg_pool2d(z,2,2)+F.max_pool2d(z,2,2))
        # Each DINO patch covers twelve source pixels per side. The nine
        # subcells represent 4x4 pixels each on the normalized input grid.
        if self.kind=='misaligned':
            grid=grid.roll((39,57),dims=(2,3))
        data=F.pixel_unshuffle(grid,3)
        if self.kind=='pooled':
            data=data.reshape(1,4,9,48,48).mean(2,keepdim=True).expand(-1,-1,9,-1,-1).reshape_as(data)
        ctx=self.context(x+self.embed(data))
        delta=self.write(ctx).flatten(2).transpose(1,2).tanh()
        if self.read:
            self.basis=self.output(torch.cat([self.expand(ctx),grid],1))
        scale=p.detach().std(-1,keepdim=True,unbiased=False).clamp_min(1e-5)
        return torch.cat([t[:,:1],p+.2*scale*delta],dim=1).contiguous()


class CellModel(Joint):
    def __init__(self,model,ops,folder,sites,init):
        assert len(sites)==1
        ix,name=sites[0].split('-')
        super().__init__(model,ops,folder,[ix+'-sar'],init)
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(init)
            self.branches[ix]=Cells(name,ops).cuda()
        self.ix=ix
        self.eval()

    def detail(self,indices):
        z=super().detail(indices)
        block=self.branches[self.ix]
        if not block.read:
            return z
        coeff=block.coef(self.tap.hs[:,indices])
        residual=torch.einsum('bdhw,bnd->bnhw',block.basis,coeff)
        return z+F.interpolate(residual,size=432,mode='bilinear',align_corners=False)


def run(a):
    folder=a.work/str(a.seed)/a.name
    ops=modules(a.source)
    model,prep=load(a)
    if a.replay:
        info=json.loads((folder/'train.json').read_bytes())
        a.depth,a.sites,a.init=info['depth'],info['sites'],info['init']
    else:
        folder.mkdir(parents=True)
    net=CellModel(model,ops,a.prior/str(a.seed)/'fine',a.sites,a.init)
    if a.replay:
        fj.groups(net,a)
    else:
        fj.train(a,net,prep,folder)
    info=json.loads((folder/'train.json').read_bytes())
    fj.restore(net,folder,info)
    for split in a.evaluate:
        fj.evaluate(a,net,prep,folder,split)
    net.close()


if __name__=='__main__':
    p=arguments()
    p.add_argument('--replay',action='store_true')
    p.add_argument('--evaluate',nargs='*',default=['dev','rsdd'])
    run(p.parse_args())
