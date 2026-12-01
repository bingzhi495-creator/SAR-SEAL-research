"""Project both native polarizations before blind VH inference on the empty-annotation cohort."""
import argparse
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from phase_projection import project


def run(root,private):
    cohort=json.loads((private/'cohort.json').read_text());cal=json.loads((root/'phase_train_calibration.json').read_text())['selected']
    if cal['sign']!=1 or not cal['migrate']:raise ValueError('Unexpected train calibration')
    for pol in ('vh','vv'):
        dest=private/('projection_'+pol);dest.mkdir(exist_ok=True)
        for i,k in enumerate(cohort,1):
            out=dest/(k+'.npy')
            if not out.is_file():
                f=private/('rc_'+pol)/(k+'.npy');a=np.load(f,allow_pickle=False)
                if not np.iscomplexobj(a) or not np.isfinite(a).all() or a.shape[1]!=512:raise ValueError('Invalid raw signal')
                xml=ET.parse(root/f'intake_local/full_labels/train/DB_OPENSAR_VD_{k}.xml').getroot()
                result=project(a,xml,root/'engineering_local/safe_annotations',cal['sign'],cal['migrate'])
                tmp=out.with_suffix('.new.npy');np.save(tmp,result,allow_pickle=False);tmp.replace(out)
            if i%60==0:print(pol,'projections',i,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('private',type=Path);a=p.parse_args();run(a.root,a.private)
