"""Blind frozen-model inference over every 512-pixel tile of the independent GRD slice."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import torch

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
LOCAL=OUT/"private"
sys.path.insert(0,str(ROOT/"third_development_signal"))
from infer import build_model


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    cfg=json.loads((ROOT/"rolling_proposals/expanded/selection.json").read_text())
    min_cut=min(cfg["thresholds"].values())
    net,_,_=build_model(SimpleNamespace(model="faster",min_size=448,max_size=640))
    net.load_state_dict(torch.load(ROOT/"rolling_origin/private/last.pt",map_location="cpu",weights_only=True))
    net.roi_heads.score_thresh=0.
    net.roi_heads.detections_per_img=100
    net.eval().cuda()
    a=np.load(LOCAL/"amplitude.npy",mmap_mode="r",allow_pickle=False)
    h,w=a.shape
    starts=[(y,x) for y in range(0,h,512) for x in range(0,w,512)]
    output=[]
    for start in range(0,len(starts),4):
        group=starts[start:start+4]
        images=[]
        for y,x in group:
            data=np.zeros((512,512),dtype=np.float32)
            raw=a[y:y+512,x:x+512]
            data[:raw.shape[0],:raw.shape[1]]=raw
            hi=max(float(np.percentile(data,99.8)),1e-6)
            images.append(torch.from_numpy(np.clip(data/hi,0,1)).cuda()[None].repeat(3,1,1))
        for (y,x),row in zip(group,net(images)):
            boxes=row["boxes"].cpu().numpy()
            scores=row["scores"].cpu().numpy()
            for b,s in zip(boxes[scores>=min_cut],scores[scores>=min_cut]):
                yy=y+float((b[1]+b[3])*.5)
                xx=x+float((b[0]+b[2])*.5)
                if 0<=yy<=h-1 and 0<=xx<=w-1:
                    output.append((float(s),yy,xx,f"{y//512}_{x//512}"))
    (LOCAL/"calls.json").write_text(json.dumps(output,separators=(",",":")),encoding="utf8")
    (OUT/"scan.json").write_text(json.dumps(dict(full_image_shape=[h,w],tiling="complete 512x512 grid, padded edge",
         charts=len(starts),threshold_source="frozen July 6, 2020",cuts=cfg["thresholds"],
         weak_cut_emitted_in_real_extent=len(output),annotation_input=False),indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    run()
