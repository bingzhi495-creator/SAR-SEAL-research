"""A stride-two, prompt-conditioned decoder with three interchangeable 3x3 mixers."""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
def conv(n,m,k=1,s=1,g=1):
    return nn.Sequential(nn.Conv2d(n,m,k,s,k//2,groups=g,bias=False),nn.BatchNorm2d(m),nn.SiLU())
class Block(nn.Module):
    def __init__(self,c,kind):
        super().__init__()
        self.kind=kind
        self.mix=conv(c//4,c//4,3) if kind=='partial' else conv(c,c,3,g=c if kind=='dw' else 1)
        self.fuse=nn.Sequential(conv(c,c*2),nn.Conv2d(c*2,c,1,bias=False),nn.BatchNorm2d(c))
    def forward(self,x):
        if self.kind=='partial':
            a,b=torch.split(x,[x.shape[1]//4,x.shape[1]*3//4],1)
            y=torch.cat([self.mix(a),b],dim=1)
        else:y=self.mix(x)
        return x+self.fuse(y)

class ChipNet(nn.Module):
    def __init__(self,kind):
        super().__init__()
        assert kind in ('dense','dw','partial')
        def step(n,m,count):
            return nn.Sequential(conv(n,m,3,2),*[Block(m,kind) for _ in range(count)])
        self.stem=nn.Sequential(nn.PixelUnshuffle(2),conv(20,32,3),Block(32,kind))
        self.d1=step(32,64,1)
        self.d2=step(64,96,2)
        self.d3=step(96,128,2)
        self.top=conv(128,96)
        self.f2=nn.Sequential(conv(192,64),Block(64,kind))
        self.f1=nn.Sequential(conv(128,48),Block(48,kind))
        self.f0=nn.Sequential(conv(80,32),Block(32,kind))
        self.out=nn.Sequential(conv(32,32,3),nn.Conv2d(32,8,1),nn.PixelShuffle(2))
        self.quality=nn.Sequential(nn.Linear(128+64+32,96),nn.SiLU(),nn.Linear(96,11))
    def forward(self,x):
        a=self.stem(x.contiguous(memory_format=torch.channels_last))
        b=self.d1(a);c=self.d2(b);d=self.d3(c)
        def join(low,high):
            return torch.cat([F.interpolate(low,scale_factor=2,mode='bilinear',align_corners=False),high],dim=1)
        m=self.f2(join(self.top(d),c))
        f=self.f0(join(self.f1(join(m,b)),a))
        q=self.quality(torch.cat([z.float().mean((2,3)) for z in (d,m,f)],1))
        return self.out(f).float(),q.float()
