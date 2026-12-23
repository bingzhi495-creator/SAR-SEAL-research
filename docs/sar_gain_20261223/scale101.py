"""Deep encoder control for the four-scale SAR detector.
Only this process uses the adapted factory. Original R50 checkpoints remain unchanged.
"""
import sys,argparse
from pathlib import Path
import torch
from torchvision.models import resnet101
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sar_night_20261223'))
import det_experiment as recipe
PIN='63fe2227b86e8f1f2063f43a75c84d195911b6a0eace650907dd3dc62dd49a0a'
original_sources=recipe.source_hashes

def sources():
    return dict(original_sources(),**{Path(__file__).name:recipe.digest(Path(__file__))})

def build(variant,init=None):
    assert variant=='deep'
    # Instantiate non-backbone layers using the same seed and shapes as d_base.
    net=recipe.old.ScaleNet()
    enc=resnet101(weights=None)
    if init is not None:
        assert recipe.digest(init)==PIN
        enc.load_state_dict(torch.load(init,weights_only=True,map_location='cpu'),strict=True)
    del enc.fc,enc.avgpool
    net.enc=enc
    return net

def configure():
    recipe.RESNET=PIN
    recipe.build=build
    recipe.source_hashes=sources

def main():
    p=argparse.ArgumentParser()
    for k in ('work','root','out','init'):p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--seed',type=int,default=8201)
    p.add_argument('--steps',type=int,default=10500)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--task',choices=['both','val'],default='both')
    a=p.parse_args()
    a.variant='deep'
    configure()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.38)
    if a.task=='both':recipe.fit(a)
    torch.cuda.empty_cache()
    recipe.val(a)

if __name__=='__main__':main()
