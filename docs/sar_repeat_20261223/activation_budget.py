"""Optional memory fallback. Keep the controlled optimization loop and full FP32 batches."""
from pathlib import Path
import sys,hashlib
from contextlib import contextmanager
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import cat_train as base
from cat_train import torch
from torch.utils.checkpoint import checkpoint

@contextmanager
def scratch_bn(module):
    """Recompute on private BN state without a second persistent running-stat update."""
    old=[]
    try:
        for m in module.modules():
            if isinstance(m,torch.nn.modules.batchnorm._BatchNorm) and m.training and m.track_running_stats:
                for key in ('running_mean','running_var','num_batches_tracked'):
                    val=getattr(m,key)
                    if val is not None:
                        old.append((m,key,val))
                        setattr(m,key,val.detach().clone())
        yield
    finally:
        for m,key,val in old:setattr(m,key,val)

def wrap(m):
    initial=m.forward
    def run(*args,**kw):
        if not torch.is_grad_enabled() or not m.training:return initial(*args,**kw)
        called=False
        def forward(*v):
            nonlocal called
            if not called:
                called=True
                return initial(*v,**kw)
            with scratch_bn(m):
                return initial(*v,**kw)
        return checkpoint(forward,*args,use_reentrant=False,preserve_rng_state=True)
    m.forward=run

def configure(net):
    names=[]
    frozen=set(net.backbone.layer1.modules())
    for name,m in net.named_modules():
        if m in frozen:continue
        if m.__class__.__name__ in ('Bottleneck','ContextAggregation','HierarchicalRoIExtractor'):
            wrap(m);names.append(name)
        if name.startswith('neck.0.stages.') and len(name.split('.'))==5 and isinstance(m,torch.nn.Sequential):
            wrap(m);names.append(name)
    assert 'backbone.layer2.0' in names and 'neck.0.stages.0.0' in names
    assert 'roi_head.bbox_roi_extractor' in names
    return names

def control(a):
    # Two CPU steps from identical initial states, inputs, RNG and optimization.
    # Inspect every gradient before stepping and every state tensor afterwards.
    raw=base.setup
    proof=[]
    for use in (False,True):
        store={}
        def prepare(args):
            model,origin=raw(args)
            if use:store['count']=len(configure(model))
            store['model']=model
            return model,origin
        base.setup=prepare
        try:base.train(a)
        finally:base.setup=raw
        model=store.pop('model')
        def pin(t):
            if t is None:return None
            return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
        state={k:pin(v) for k,v in model.state_dict().items()}
        grads={k:pin(v.grad) for k,v in model.named_parameters()}
        assert any(x is not None for x in grads.values())
        proof.append((state,grads))
        del model
    assert proof[0]==proof[1],'CPU check differs'
    print('IDENTICAL',store['count'],len(state),len(grads),flush=True)

if __name__=='__main__':
    p=base.common()
    p.add_argument('--seed',type=int,default=9302)
    p.add_argument('--batch',type=int,default=2)
    p.add_argument('--max-seconds',type=float)
    p.set_defaults(lr=None,steps=None,replay_schedule=None)
    a=p.parse_args()
    assert a.model=='cat'
    if a.check:
        control(a)
    else:
        raw=base.setup
        def prepare(args):
            net,info=raw(args)
            info['activation_checkpointing']=dict(source=base.digest(Path(__file__)),layers=configure(net),reentrant=False)
            return net,info
        base.setup=prepare
        base.train(a)
