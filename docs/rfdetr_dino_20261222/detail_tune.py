"""Direct boundary supervision of the jointly tuned LIE mask and optional block-9 branch."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from dino import Joint,torch,F,modules,load,arguments,json
import fit_joint as fj
from readout import render,resize,inputs,prepare,to_tensor


class DetailModel(Joint):
    def __init__(self,model,ops,folder,sites,init,sensor):
        super().__init__(model,ops,folder,sites,init)
        self.sensor=sensor

    def detail(self,ids):
        if self.sensor=='stock':
            return super().detail(ids)
        data=inputs(self,ids)
        if self.sensor=='grid':
            return render(self.heads['lie'],data,self.rgb,self.rgb.shape[-1])
        hi=render(self.heads['lie'],data,self.full_image,self.full_image.shape[-1])
        if self.sensor=='native':
            return hi
        low=render(self.heads['lie'],data,self.rgb,432)
        return .5*(hi+resize(low,hi.shape[-1]))


def objective(z,truth,pack):
    regular=fj.lossfn(z,pack)
    # Supervise the thresholded boundary surrogate on the original image lattice.
    # The union of a detached local band and true foreground defines the
    # high-resolution term. Keep the original point loss for global negatives.
    gt=truth[:,0]
    logits=resize(z,800)[0]
    with torch.no_grad():
        support=(logits>-4.) | (gt>0)
        inside=F.avg_pool2d(gt[:,None],3,1,1)[:,0]
        weight=1.+2.*((inside>0)&(inside<1)).float()
    p=(1.5*logits).sigmoid()*support
    w=weight*support
    hit=(p*gt*w).sum((-1,-2))
    area=((p+gt)*w).sum((-1,-2))
    overlap=1-(2*hit+1)/(area+1)
    return regular+.8*overlap.mean()


def run(a):
    folder=a.work/str(a.seed)/a.name
    ops=modules(a.source)
    model,standard=load(a)
    if a.replay:
        info=json.loads((folder/'train.json').read_bytes())
        a.depth,a.sites,a.init=info['depth'],info['sites'],info['init']
        a.sensor=info['sensor']
        a.size=info['detector_size']
    else:
        folder.mkdir(parents=True)
    net=DetailModel(model,ops,a.prior/str(a.seed)/'fine',a.sites,a.init,a.sensor)
    if a.size!=576:
        standard=prepare(a.size)
    def prep(image):
        if a.sensor not in ('stock','grid'):
            net.full_image=to_tensor(image).unsqueeze(0).cuda()
        return standard(image)
    if a.replay:
        fj.groups(net,a)
    else:
        fj.train(a,net,prep,folder,detail_objective=objective)
    info=json.loads((folder/'train.json').read_bytes())
    fj.restore(net,folder,info)
    for split in a.evaluate:
        fj.evaluate(a,net,prep,folder,split)
    net.close()


if __name__=='__main__':
    p=arguments()
    p.add_argument('--replay',action='store_true')
    p.add_argument('--sensor',choices=['native','stock','blend','grid'],default='stock')
    p.add_argument('--size',type=int,default=576)
    p.add_argument('--evaluate',nargs='*',default=['dev','rsdd'])
    run(p.parse_args())
