"""Direct, single-image inference for trained RF-DETR internal branches and heads.

No access to training labels or development labels. Build a new detector per configuration.
"""
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from network import torch,nn,modules
from engine import load,parser,encode,sha,images,STOCK,json,raster
from heads_inside import OutputTap,build,quality,mask,codebook,emit,rgb_from
from deform import SampleFusion,build_arms


def checked_load(module,folder,info,tag):
    path=folder/(tag+'.pt')
    assert sha(path.read_bytes())==info['arms'][tag]['sha256']
    module.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    module.eval().requires_grad_(False)


class IntegratedRFDETR(nn.Module):
    """Call on a single normalized NestedTensor. No RLE, threshold or top-k in forward."""
    def __init__(self,model,ops,root,upstream=None,detail='base',quality_name='none',alpha=.5):
        super().__init__()
        self.detector=model
        self.detail=detail
        self.quality_name=quality_name
        self.alpha=alpha
        assert 0<=alpha<=1
        self.tap=OutputTap(model)
        self.fusion=None
        if upstream:
            group,tag=upstream.split('/')
            folder=root/group
            info=json.loads((folder/'train.json').read_bytes())
            arms=build_arms(model,[tag],ops,info['init'])
            checked_load(arms[tag],folder,info,tag)
            self.branch=arms[tag]
            self.fusion=SampleFusion(model,arms)
        names=[] if detail=='base' else [detail]
        if quality_name=='avg':
            names+=['Q-plain','Q-lie','Q-shuffle']
        elif quality_name!='none':
            names+=['Q-'+quality_name]
        self.heads=nn.ModuleDict()
        if names:
            folder=root/'fine'
            info=json.loads((folder/'train.json').read_bytes())
            for tag,part in build(names,ops,self.tap,info['init']).items():
                checked_load(part,folder,info,tag)
                self.heads[tag]=part
        self.eval()

    def close(self):
        self.tap.close()
        if self.fusion:
            self.fusion.close()

    @torch.no_grad()
    def forward(self,batch):
        assert not self.training and batch.tensors.shape==(1,3,576,576)
        raw=(self.fusion or self.detector)(batch)
        rgb=rgb_from(batch)
        prob=raw['pred_logits'].sigmoid()
        scores=[quality(v,self.tap,raw,rgb).sigmoid() for k,v in self.heads.items() if k.startswith('Q-')]
        if scores:
            prob[:,:,0]=(1-self.alpha)*prob[:,:,0]+self.alpha*torch.stack(scores).mean(0)
        planes=raw['pred_masks']
        if self.detail!='base':
            planes=mask(self.heads[self.detail],self.tap,rgb,slice(None))
        assert torch.isfinite(prob).all() and torch.isfinite(planes).all()
        return dict(probabilities=prob,pred_masks=planes,pred_boxes=raw['pred_boxes'])


@torch.no_grad()
def replay(a):
    model,prep=load(a)
    ops=modules(a.source)
    folder=a.work/str(a.seed)
    net=IntegratedRFDETR(model,ops,folder,a.upstream,a.detail,a.quality,a.alpha)
    out=folder/'replay'/a.split/a.name
    out.mkdir(parents=True)
    start=time.perf_counter()
    total=0
    for i,(row,im) in enumerate(images(a,a.split),1):
        pred=net(prep(im))
        code=codebook(pred['probabilities'][0])
        ids=code[0]
        total+=len(ids)
        rles=raster(pred['pred_masks'][0,ids],im.size[::-1])
        emit(out,row['image_id'],code,dict(zip(ids,rles,strict=True)))
        if i==1 or i%100==0:
            print(i,total,round(time.perf_counter()-start,2),flush=True)
    assert i=={'rsdd':74,'dev':705}[a.split]
    net.close()
    digest=sha((out/STOCK).read_bytes())
    report=dict(images=i,seed=a.seed,split=a.split,name=a.name,upstream=a.upstream,
                detail=a.detail,quality=a.quality,alpha=a.alpha,sha256=digest,
                detections=total,seconds=time.perf_counter()-start)
    if a.expect:
        expected=folder/a.expect/STOCK
        report.update(equal_to=a.expect,identical=digest==sha(expected.read_bytes()))
    (out/'replay.json').write_bytes(encode(report))
    print(report,flush=True)


if __name__=='__main__':
    p=parser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--name',required=True)
    p.add_argument('--upstream',help='group/arm, e.g. sample/a2-psO')
    p.add_argument('--detail',default='base')
    p.add_argument('--quality',default='none')
    p.add_argument('--alpha',type=float,default=.5)
    p.add_argument('--expect',help='Optional relative native export for byte comparison')
    p.add_argument('--split',choices=['dev','rsdd'],default='dev')
    replay(p.parse_args())
