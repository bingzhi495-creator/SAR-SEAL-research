"""Check window layout and gradient paths on a single FIT example."""
from pathlib import Path
import sys
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'rfdetr_main_20261222')]
from network import torch
from engine import load,parser
from train import fit_rows,sample
from heads_inside import OutputTap

def inspect(a):
    net,prep=load(a)
    db,rows=fit_rows(a.root)
    batch=prep(sample(a.root,db,rows[0])[0])
    enc=net.backbone[0].encoder.encoder
    print(type(enc),enc.config.out_features,enc.config.num_windows,enc.config.window_block_indexes)
    print([k for k,v in net.named_children()])
    active={}
    def keep(index):
        def save(m,x,y):
            v=y[0] if isinstance(y,tuple) else y
            active[index]=v
            print(index,list(v.shape),v.std().item(),v.requires_grad,len(x))
        return save
    enc.embeddings.register_forward_hook(keep(0))
    for i,b in enumerate(enc.encoder.layer,1):
        b.register_forward_hook(keep(i))
    tap=OutputTap(net)
    net.requires_grad_(True)
    raw=net(batch)
    print('actual heads',tap.before.shape,tap.hs.shape,tap.q.shape,[(k,v.requires_grad) for k,v in raw.items() if torch.is_tensor(v)])
    print('lens',len(active))
    for k,v in active.items():
        v.retain_grad()
    (raw['pred_logits'].mean()+raw['pred_masks'].mean()+raw['pred_boxes'].mean()).backward()
    print('active',[(k,round(float(v.grad.norm()),6) if v.grad is not None else None) for k,v in active.items()])
    print('inactive',[k for k,v in net.named_parameters() if v.grad is None][:35])
    print('peak',torch.cuda.max_memory_allocated()/2**20)
if __name__=='__main__':
    inspect(parser().parse_args())
