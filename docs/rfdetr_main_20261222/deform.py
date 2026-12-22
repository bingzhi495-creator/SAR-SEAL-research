"""Change sampling locations and attention weights inside the actual cross attention."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from network import Fusion,Arm,torch,nn,modules
from sampling import Sampling
from engine import parser,load
import experiment as exp

STUDY=('a2-plain a2-lie a2-ps a2-shuffle a4-plain a4-lie a4-ps '
       'a2-psO a2-psW a2-lie+a4-ps').split()


def build_arms(model,tags,ops,init):
    arms={}
    for tag in tags:
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(init)
            pieces=tag.split('+')
            ordinary=[v for v in pieces if not v.startswith('a')]
            a=Arm('+'.join(ordinary) or 'base',ops)
            for part in pieces:
                if not part.startswith('a'):
                    continue
                loc,kind=part.split('-')
                cross=model.transformer.decoder.layers[int(loc[1:])-1].cross_attn
                assert loc not in a.parts and cross.n_levels==1
                block=Sampling(kind.rstrip('OW'),ops,cross.n_heads,cross.n_points)
                block.offset.requires_grad_(not kind.endswith('W'))
                block.weight.requires_grad_(not kind.endswith('O'))
                a.parts[loc]=block
            arms[tag]=a.cuda()
    return arms


class SampleFusion(Fusion):
    def __init__(self,model,arms):
        super().__init__(model,arms)
        self.res={}
        for loc in self.locs:
            if not loc.startswith('a'):
                continue
            att=model.transformer.decoder.layers[int(loc[1:])-1].cross_attn
            def prep(m,args,key=loc):
                self.calls[key]+=1
                query,reference,memory=args[:3]
                updates=[]
                for i,arm in enumerate(self.arms):
                    if key in arm.parts:
                        updates.append(arm.parts[key](query[i:i+1],reference[i:i+1],memory[i:i+1],self.rgb))
                    else:
                        n=m.n_heads*m.n_points
                        updates.append((query.new_zeros((1,164,n*2)),query.new_zeros((1,164,n))))
                for j in (0,1):
                    self.res[key,j]=torch.cat([u[j] for u in updates],0)
            self.handles.append(att.register_forward_pre_hook(prep))
            for j,layer in enumerate([att.sampling_offsets,att.attention_weights]):
                def add(mod,args,y,index=(loc,j)):
                    delta=self.res.pop(index)
                    assert delta.shape==y.shape
                    return y+delta
                self.handles.append(layer.register_forward_hook(add))

    def __call__(self,batch):
        raw=super().__call__(batch)
        assert not self.res
        return raw


if __name__=='__main__':
    p=parser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--group',required=True)
    p.add_argument('--task',choices=['train','eval','both'],default='both')
    p.add_argument('--limit',type=int,default=640)
    p.add_argument('--lr',type=float,default=.0003)
    p.add_argument('--mode',choices=['native','std','mask'],default='native')
    p.add_argument('--arms',nargs='+',default=STUDY)
    p.add_argument('--select',nargs='+')
    p.add_argument('--split',choices=['dev','rsdd'],default='dev')
    p.add_argument('--suffix',default='')
    p.add_argument('--eval-limit',type=int,default=705)
    p.add_argument('--init',type=int,default=5217)
    a=p.parse_args()
    assert len(a.arms)==len(set(a.arms)) and 'base' not in a.arms
    model,prep=load(a)
    ops=modules(a.source)
    exp.Fusion=SampleFusion
    exp.make_arms=lambda tags,ops,init:build_arms(model,tags,ops,init)
    folder=a.work/str(a.seed)/a.group
    if a.task!='eval':
        exp.train(a,model,prep,ops,folder)
    if a.task!='train':
        exp.evaluate(a,model,prep,ops,folder)
