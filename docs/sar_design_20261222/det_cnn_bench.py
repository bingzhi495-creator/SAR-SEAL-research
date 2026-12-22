"""Time standalone single-view calls after a complete three-profile export.

The first eight VAL images are warm-up. Joint export reuses view zero from a
rotation batch. A batch-one timing run may differ slightly in floating point.
The published VAL single-view measurements are from val_single.json.
"""
import sys
import time
from pathlib import Path
import torch
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from det_cnn_predict import (load_detector, arguments, run, predict, Archive, names,
                             digest, save, read, LIMIT)


def bench(args):
    torch.cuda.set_per_process_memory_fraction(LIMIT)
    torch.set_num_threads(1)
    net=load_detector(args.work,args.tag).to('cuda',memory_format=torch.channels_last)
    zips=Archive(args.root)
    keys=names(args.lists,'val')[:72]
    try:
        images=[zips.image(key) for key in keys]
    finally:
        zips.close()
    for pic in images[:8]:
        predict(net,pic,'single')
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    elapsed=[]
    for pic in images[8:]:
        stamp=time.perf_counter()
        boxes=predict(net,pic,'single')
        torch.cuda.synchronize()
        elapsed.append(time.perf_counter()-stamp)
        assert len(boxes)<=100 and all(v[4]>=.005 for v in boxes)
    times=np.asarray(elapsed)
    result=dict(split='val',profile='single',input_shape=[1,1,800,800],precision='BF16 autocast',
        GPU=torch.cuda.get_device_name(),checkpoint=digest(args.work/(args.tag+'.pt')),
        script=digest(HERE/'det_cnn_predict.py'),benchmark=digest(Path(__file__)),
        validation_single_sha256=digest(args.work/'val_single.json'),
        warmup=8,n=int(times.size),fps=float(1./times.mean()),mean_ms=1000*float(times.mean()),
        median_ms=1000*float(np.median(times)),p95_ms=1000*float(np.quantile(times,.95)),
        peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
        scope='One image per synchronous call including upload, prediction, peak decoding and CPU NMS. '
              'JPEG read and decode excluded. Shared GPU, contention may vary. First 72 sorted VAL files.')
    save(args.work/'bench.json',result)
    print('single',result,flush=True)


if __name__=='__main__':
    p=arguments()
    p.add_argument('--skip-export',action='store_true')
    args=p.parse_args()
    args.profile='all'
    args.directory='.'
    args.tag='final'
    if not args.skip_export:
        run(args)
    bench(args)
