"""Lock native and cross-polarization thresholds using only the earlier July pass."""
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT/'physical_scale_workpoint'))
from measure import run_day


def main():
    earlier, vv = run_day('20200719',polarization='VV')
    vh = json.loads((ROOT/'physical_scale_workpoint/thresholds.json').read_text())
    out = {'source_date':'2020-07-19','polarization':'VV','calibration':earlier,
           'vv_cutoffs':{k:vv[k+'_120m'] for k in ('rd','focused')},
           'vh_cutoffs':{k:vh[k+'_120m'] for k in ('rd','focused')},'used_new_pass_labels':False}
    (HERE/'workpoints.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
