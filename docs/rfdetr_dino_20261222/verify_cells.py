"""No GPU. Verify geometric registration of the subcell path on synthetic signals."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from subpatch import Cells,torch,F,modules
import argparse


def verify(root):
    torch.set_num_threads(2)
    ops=modules(root)
    # All nine separate channels must refer to the correct patch and subcell.
    a=torch.arange(4*144*144).reshape(1,4,144,144).float()
    packed=F.pixel_unshuffle(a,3)
    for i in range(3):
        for j in range(3):
            assert torch.equal(packed[:,3*i+j::9],a[:,:,i::3,j::3])
    assert torch.equal(a,F.pixel_shuffle(packed,3))
    image=torch.rand(1,3,576,576)
    tokens=torch.randn(1,2305,384)
    for name in ('cells','pooled','bridge','misaligned','graybridge'):
        torch.manual_seed(5221)
        branch=Cells(name,ops).eval()
        result=branch(tokens,image)
        assert torch.equal(tokens,result)
        if branch.read:
            assert not branch.basis.any()
        with torch.no_grad():
            branch.write.weight.normal_(0,.04)
            if branch.read:
                branch.output[-1].weight.normal_(0,.04)
        result=branch(tokens,image)
        delta=result[:,1:]-tokens[:,1:]
        assert torch.equal(tokens[:,0],result[:,0]) and delta.abs().max()>0
        assert (delta.abs()<=.2*tokens[:,1:].std(-1,unbiased=False,keepdim=True)+1e-6).all()
        cost=delta.square().mean()
        if branch.read:
            coef=branch.coef(torch.randn(1,8,256))
            cost=cost+torch.einsum('bdhw,bnd->bnhw',branch.basis,coef).square().mean()
        cost.backward()
        for k,p in branch.named_parameters():
            if p.requires_grad:
                assert p.grad is not None and torch.isfinite(p.grad).all(),k
        print(name,sum(p.numel() for p in branch.parameters() if p.requires_grad))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    verify(p.parse_args().source)
