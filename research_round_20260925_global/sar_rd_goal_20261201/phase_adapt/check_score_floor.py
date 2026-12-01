"""Post-fit output-budget check on the unadapted SSDD model over the same phase projection."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import torch

from adapt_roi import build_model, predict


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('teacher',type=Path);p.add_argument('val',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();torch.set_num_threads(4)
    net,_,_=build_model(SimpleNamespace(model='faster',min_size=448,max_size=640))
    net.load_state_dict(torch.load(a.teacher,map_location='cpu',weights_only=True))
    net.roi_heads.score_thresh=0.
    print('zero-floor outputs',predict(net.eval().requires_grad_(False).cuda(),a.val,a.out),flush=True)
