"""Single-image frozen SAR feature extractor. Requires the original checkpoints."""
from pathlib import Path
import sys, time
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent/'sar_rebuild_20261223')]
import online as old
from online import discovery, query_data, query_net, h, ship, boundary, read, digest, cuda, load
import fast_detector, fast_masks

class Network:
    def __init__(self,a,arm):
        assert arm in ('mono','pair')
        cfg=read(HERE.parent/'sar_gain_20261223/results/locked_plan.json')
        self.detectors=[cuda(discovery.original(a))]
        self.heads=[cuda(ship.load(a,'m_iso_8113'))]
        if arm=='pair':
            self.detectors.append(load(old.scale101.build('deep'),a.bank/'deep8201/ema.pt',cfg['weights']['deep8201']))
            self.heads.append(cuda(ship.load(a,'m_iso_8112')))
        self.edge=cuda(boundary.load(a.night/'b_edge_8302'))
        train=read(old.RES/'training.json')
        self.rank=[]
        for seed in query_net.SEEDS:
            k='11_'+str(seed)
            self.rank.append(load(query_net.CandidateQuery('11'),a.model/(k+'.pt'),train['runs'][k]['weights']))
        self.npar={k:sum(p.numel() for net in v for p in net.parameters()) for k,v in
            dict(detector=self.detectors,masks=self.heads,edge=[self.edge],query=self.rank).items()}
        self.parameters=sum(self.npar.values())
    @torch.inference_mode()
    def extract(self,gray,profile='all',timing=None):
        start=time.perf_counter()
        boxes=fast_detector.boxes_for(self.detectors,gray,mode=profile)
        t1=time.perf_counter()
        if not boxes:return [],np.empty(0)
        data={k:torch.from_numpy(v).to('cuda') for k,v in zip(('image','geom','neighbors','relation','valid'),
                query_data.features(gray,np.array(boxes,'f')))}
        p=np.mean([query_net.infer(m,data) for m in self.rank],axis=0)
        t2=time.perf_counter()
        fast_masks.fields_for(self.heads,self.edge,gray,boxes)
        if timing is not None:timing.append([t1-start,t2-t1,time.perf_counter()-t2])
        return boxes,p
