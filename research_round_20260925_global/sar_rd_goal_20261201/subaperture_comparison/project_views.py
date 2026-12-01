"""Two power images from the exact same four complex, range-migrated azimuth contributions."""
import argparse
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
import torch

from admit import CACHE, HERE, ROOT, write
sys.path.insert(0,str(ROOT/'inverse_slc_pilot'))
from operator_pair import LocalFocus
from phase_projection import project


@torch.inference_mode()
def views(data, xml, safe, device):
    op=LocalFocus(xml,safe,len(data),device)
    assert ET.parse(op.geometry.safe_path).findtext('adsHeader/polarisation')=='VH'
    measured=torch.as_tensor(data,device=device,dtype=torch.complex64)
    rd=torch.fft.fft(measured,dim=0,norm='ortho')
    looks=torch.zeros((4,512,512),dtype=torch.complex64,device=device)
    for step,(left,right,start,stop,w,lo,frac,valid) in enumerate(op.parts):
        # Apply the same normalized Hann support, quadratic phase and range correction to both branches.
        transfer=torch.fft.fft(w.conj(),dim=1,norm='ortho').conj()
        sub=transfer @ rd[:,start:stop]
        looks[step%4,:,left:right]=valid*((1-frac)*sub.gather(1,lo)+frac*sub.gather(1,lo+1))
    coherent=looks.sum(dim=0).abs().square()
    noncoherent=looks.abs().square().sum(dim=0)
    null=torch.fft.fft(looks,dim=0).abs().square().mean(dim=0)
    scale=float(noncoherent.max())
    assert scale>0 and bool(torch.isfinite(coherent).all() and torch.isfinite(noncoherent).all())
    error=float((null-noncoherent).abs().max())/scale
    assert error<1e-5
    return coherent.cpu().numpy(),noncoherent.cpu().numpy(),error


def main(device):
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    safe=ROOT/'engineering_local/safe_annotations'
    selection=json.loads((CACHE/'selection.json').read_text());by_chart={r['key']:r for r in selection}
    target=CACHE/'views';target.mkdir(exist_ok=True);audit=[];first=None
    for idx,key in enumerate(sorted(by_chart,key=int)):
        row=by_chart[key];dest=target/(key+'.npz')
        if not dest.is_file() or not idx:
            data=np.load(row['rc'],allow_pickle=False);xml=ET.parse(row['xml']).getroot()
            assert np.iscomplexobj(data) and np.isfinite(data).all() and data.shape[1]==512
            c,i,err=views(data,xml,safe,device)
            if not idx:
                reference=project(data,xml,safe,1,True,device=device)**2
                first=float(np.max(np.abs(reference-c))/np.max(reference))
                assert first<1e-5,first
            tmp=dest.with_suffix('.part.npz');np.savez(tmp,coherent=c,noncoherent=i,identity_error=err,
                pulse_count=len(data),mean_cross_ratio=float(np.mean(c-i,dtype=np.float64)/np.mean(i,dtype=np.float64)))
            tmp.replace(dest)
        with np.load(dest,allow_pickle=False) as d:
            audit.append((int(d['pulse_count']),float(d['identity_error']),float(d['mean_cross_ratio'])))
        if (idx+1)%50==0:print('projected verified source charts',idx+1,flush=True)
    a=np.array(audit)
    write(HERE/'projection.json',dict(charts=len(a),polarization='VH',subapertures=4,columns=512,
        device=device,actual_pulses_min_median_max=np.percentile(a[:,0],[0,50,100]).tolist(),
        retained_root_phase_identity_max_relative=float(a[:,1].max()),
        first_chart_vs_prior_full_aperture_power_relative_max=first,
        within_chart_mean_cross_term_over_incoherent_energy_p10_p50_p90=np.percentile(a[:,2],[10,50,90]).tolist()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--device',default='cpu');main(parser.parse_args().device)
