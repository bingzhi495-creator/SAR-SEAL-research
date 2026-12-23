"""Complete a pre-defined 2x2 detector x edge evaluation on the validation split."""
from pathlib import Path
import argparse, subprocess, sys, json, shutil, time
HERE = Path(__file__).resolve().parent
PREV = HERE.parent / 'sar_design_20261222'
NIGHT = HERE.parent / 'sar_night_20261223'
METRIC = HERE.parent / 'rfdetr_prompt_20261222'

def run(a):
    def call(exe, prog, *args):
        print(prog.name, *args[:1], flush=True)
        subprocess.run([str(exe), '-I', '-B', '-X', 'utf8', '-u', str(prog), *map(str,args)],check=True)
    base = ['--root',a.root,'--work',a.work]
    for det,edge in [('base','edge'),('detail','base'),('base','base'),('detail','edge')]:
        name='d_'+det+'_8201'
        tag='b_'+edge+'_8302'
        folder=a.out/(det+'_'+edge)
        folder.parent.mkdir(parents=True,exist_ok=True)
        call(sys.executable,PREV/'assemble.py',*base,'--split','val','--out',folder,'--inputs',
             a.night/name/'multi.json','--grid','mask','--cut','.02')
        call(a.gpu,NIGHT/'ship_head.py','val',*base,'--folder',folder,'--night',a.night,'--models','m_iso_8113')
        call(a.gpu,NIGHT/'boundary.py','val',*base,'--folder',folder,'--out',a.night/tag,'--variant',edge)
        pred=folder/'pred'
        call(sys.executable,PREV/'refined.py','--folder',folder,'--out',pred,
             '--names','main_quality','main_one','--workers',3)
        out=folder/'scores.json'
        call(sys.executable,METRIC/'evaluate.py','--directory',pred,'--gt',a.root/'annotations/train2017.json',
             '--split','val','--base','main_quality','--workers',2,'--draws',0,'--out',out)
        row=json.loads(out.read_bytes())
        assert (row['images'],row['annotations'],row['groups'])==(552,1912,20)
        print(folder.name,row['results']['main_quality']['metrics'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','work','night','gpu','out'):p.add_argument('--'+k,required=True,type=Path)
    run(p.parse_args())
