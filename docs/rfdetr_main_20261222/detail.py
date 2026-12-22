"""A query-conditioned higher-resolution readout inside the mask generator."""
from copy import deepcopy
import torch
from torch import nn
import torch.nn.functional as F
from network import conv,zero


class Detail(nn.Module):
    """Produce one image basis shared by decoder queries, before thresholding and top-k."""
    def __init__(self,kind,ops,head):
        super().__init__()
        self.kind=kind
        # Each variant trains an independent copy of the real fourth spatial block.
        self.last=deepcopy(head.blocks[3]).requires_grad_(True)
        if kind=='last':
            return
        self.compress=conv(256,16)
        self.spatial=conv(16,16,3)
        if kind in ('lie','shuffle','ps','bypass','learn'):
            self.lie=ops['lie' if kind=='learn' else 'gauss'](3,3)
            self.lie.local_sum.requires_grad_(False)
        else:
            assert kind=='gray'
        if kind in ('shuffle','ps'):
            self.spatial=ops['ShuffleUnitV1'](16,16)
        if kind=='ps':
            self.axes=nn.ModuleList([ops['snake'](16,8,9,1,i,True) for i in range(2)])
            self.axes[0].dsc_conv_y.requires_grad_(False)
            self.axes[1].dsc_conv_x.requires_grad_(False)
        self.sensor=nn.Sequential(nn.BatchNorm2d(4),conv(4,8,3))
        self.link=conv(16,8)
        self.fusion=nn.Sequential(conv(16,12,3),zero(nn.Conv2d(12,8,1)))
        self.coef=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,8),nn.Tanh())

    def forward(self,head,before,q,hs,rgb):
        x=self.last(before)
        z=torch.einsum('bchw,bnc->bnhw',head.spatial_features_proj(x),q)+head.bias
        if self.kind=='last':
            return z
        s=self.compress(x)
        y=self.spatial(s)
        if hasattr(self,'axes'):
            # Directional context at 48x48 avoids running the sampler on the large readout.
            small=F.avg_pool2d(s,3,3)
            axes=torch.cat([f(small) for f in self.axes],1)
            y=y+F.interpolate(axes,size=144,mode='bilinear',align_corners=False)
        size=144 if self.kind=='bypass' else 432
        rgb=F.interpolate(rgb,size=size,mode='bilinear',align_corners=False)
        gray=rgb.mean(1,keepdim=True)
        contrast=gray-F.avg_pool2d(gray,5,1,2)
        if hasattr(self,'lie'):
            h,v=self.lie(rgb)
        else:
            h=gray-F.avg_pool2d(gray,(1,3),1,(0,1))
            v=gray-F.avg_pool2d(gray,(3,1),1,(1,0))
        sensor=self.sensor(torch.cat([gray,contrast,h,v],1))
        context=F.interpolate(self.link(y),size=size,mode='bilinear',align_corners=False)
        basis=self.fusion(torch.cat([sensor,context],1))
        correction=torch.einsum('bdhw,bnd->bnhw',basis,self.coef(hs))
        if size!=144:
            z=F.interpolate(z,size=size,mode='bilinear',align_corners=False)
        return z+correction
