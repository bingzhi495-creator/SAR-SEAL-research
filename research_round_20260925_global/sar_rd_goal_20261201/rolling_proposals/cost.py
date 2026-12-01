"""Measure candidate-only inference overhead on the same 68 resident calibration images."""
from pathlib import Path
from statistics import median
from time import perf_counter
import sys
from types import SimpleNamespace

import torch
from scan_stages import OUT, ROOT, artifacts, read, save
sys.path.insert(0,str(ROOT/"third_development_signal"))
from infer import build_model,load_chart


def run(family):
    w,p,signal=artifacts(family,"20200706")
    ids=sorted(read(p))
    resident=[load_chart(signal/"images"/(k+".npy")) for k in ids]
    batches=[resident[n:n+4] for n in range(0,len(ids),4)]
    net,_,_=build_model(SimpleNamespace(model="faster",min_size=448,max_size=640))
    net.load_state_dict(torch.load(w,map_location="cpu",weights_only=True))
    net.eval().cuda()
    configs={"baseline":(.005,100),"zero100":(0.,100),"zero300":(0.,300)}
    stats={k:[] for k in configs}
    members=list(configs)
    with torch.inference_mode():
        for mode in members:
            net.roi_heads.score_thresh,net.roi_heads.detections_per_img=configs[mode]
            net(batches[0])
        for repeat in range(3):
            for name in members[repeat:]+members[:repeat]:
                net.roi_heads.score_thresh,net.roi_heads.detections_per_img=configs[name]
                torch.cuda.synchronize()
                t=perf_counter()
                for images in batches:
                    net(images)
                torch.cuda.synchronize()
                stats[name].append((perf_counter()-t)*1000/len(ids))
    return {k:dict(ms_per_chart_runs=v,median_ms_per_chart=median(v)) for k,v in stats.items()}


if __name__=="__main__":
    torch.set_num_threads(2)
    save(OUT/"inference_cost.json",dict(gpu=torch.cuda.get_device_name(),batch=4,charts=68,
         warmup="one batch per option; complete 68-chart sweep 3x per option in rotating order",
         scope="detector forward including proposal processing; resident input tensors, no file IO or geoscoring",
         families={f:run(f) for f in ("early","expanded")}))
