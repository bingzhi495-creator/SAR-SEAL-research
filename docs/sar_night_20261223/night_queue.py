"""Time-limited, serial, local HRSID validation. No TEST mode. See README for the protocol."""
import argparse,hashlib,json,os,shutil,subprocess,sys,time,traceback,ctypes
from pathlib import Path
from datetime import datetime

HERE=Path(__file__).resolve().parent
PRIOR=HERE.parent/'sar_design_20261222'
METRIC=HERE.parent/'rfdetr_prompt_20261222'
ARMS='coarse main_one main main_quality main_certainty integer grid'.split()
PRIMARY='main_quality'
NOW=lambda:datetime.now().astimezone().isoformat(timespec='seconds')

def load(p):return json.loads(p.read_bytes())
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def write(p,obj):
    temp=p.with_suffix('.partial')
    with temp.open('w',encoding='utf8') as f:json.dump(obj,f,indent=2,allow_nan=False)
    for ix in range(8):
        try:os.replace(temp,p);return
        except PermissionError:
            if ix==7:raise
            time.sleep(.2)

class TimeLimit(Exception):pass
class Skip(Exception):pass

class Session:
    def __init__(self,a):
        self.a=a
        self.n=a.night
        self.w=a.work
        self.end=datetime.fromisoformat(a.until).timestamp()
        self.runs=self.n/'runs'
        self.runs.mkdir(exist_ok=True)
        (self.n/'logs').mkdir(exist_ok=True)
        self.base=['--root',a.root,'--work',self.w]
        self.gt=a.root/'annotations/train2017.json'
        self.results={}
        self.errors=[]
        self.paths={'scale':self.w/'scale/multi.json','rf':self.w/'rf/val.json'}
        self.count=0
        self.session=str(os.getpid())+'_'+str(int(time.time()))

    def left(self):return self.end-time.time()
    def free(self):return shutil.disk_usage(self.n).free/(1024**3)
    def note(self,step,status,**k):
        obj=dict(time=NOW(),pid=os.getpid(),session=self.session,step=step,status=status,
                 until=self.a.until,seconds_left=int(self.left()),free_gib=round(self.free(),2),**k)
        with (self.n/'events.jsonl').open('a',encoding='utf8')as f:f.write(json.dumps(obj,allow_nan=False)+'\n')
        write(self.n/'status.json',obj)
        print(json.dumps(obj),flush=True)
    def board(self):
        table=dict(time=NOW(),split='val',images=552,annotations=1912,primary=PRIMARY,
                   runs=list(self.results.values()),errors=self.errors)
        write(self.n/'board.json',table)
    def task(self,tag,exe,source,*args,final=False):
        remaining=(self.left()+(600 if final else 0))
        if remaining<8:raise TimeLimit()
        if self.free()<5:raise Skip('Less than 5 GiB free')
        self.count+=1
        log=self.n/'logs'/('%s_%03d_%s.log'%(self.session,self.count,tag))
        cmd=[str(exe),'-I','-B','-X','utf8','-u',str(source),*map(str,args)]
        self.note(tag,'running',log=log.name,program=source.name)
        start=time.time()
        with log.open('xb')as fp:
            job=subprocess.Popen(cmd,stdout=fp,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                                  creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            try:
                while job.poll() is None:
                    slack=self.left()+(600 if final else 0)
                    if slack<1:raise TimeLimit()
                    try:job.wait(timeout=min(10,slack))
                    except subprocess.TimeoutExpired:pass
            finally:
                if job.poll() is None:
                    job.terminate()
                    try:job.wait(timeout=4)
                    except subprocess.TimeoutExpired:job.kill();job.wait()
        rc=job.returncode
        self.note(tag,'failed'if rc else 'done',log=log.name,exit_code=rc,seconds=round(time.time()-start,2))
        if rc:raise RuntimeError('exit %s, see %s'%(rc,log.name))

    def attempt(self,name,func,*args,**kwargs):
        try:return func(*args,**kwargs)
        except TimeLimit:raise
        except Exception as exc:
            state='skipped' if isinstance(exc,Skip) else 'error'
            record=dict(name=name,state=state,reason='%s: %s'%(type(exc).__name__,str(exc)[:300]))
            self.errors.append(record)
            self.note(name,state,detail=record['reason'])
            if state=='error':traceback.print_exc()
            self.board()
            return None

    def allow(self,sec,space=8):
        if self.left()<sec:raise Skip('Insufficient time for the next complete job')
        if self.free()<space:raise Skip('Disk reserve reached')

    def train(self,role,variant,seed):
        tag='%s_%s_%d'%(role,variant,seed)
        dest=self.n/tag
        if role=='b':
            prog=HERE/'boundary.py'; steps=4000
            opts=[*self.base,'--out',dest,'--variant',variant,'--seed',seed,'--steps',steps,'--batch',24]
            receipt=dest/'train.json'
        elif role=='d':
            prog=HERE/('semantic.py'if variant in ('high','local')else 'det_experiment.py')
            steps=10500
            opts=[*self.base,'--out',dest,'--variant',variant,'--seed',seed,'--steps',steps,'--batch',8,'--init',self.a.init]
            receipt=dest/'train.json'
        else:
            assert role=='m'
            prog=HERE/'ship_head.py';steps=9600
            opts=[*self.base,'--night',self.n,'--tag',tag,'--variant',variant,'--seed',seed,'--steps',steps,'--batch',20,'--init',self.a.init]
            receipt=dest/'done.json'
        if not receipt.exists():
            self.allow(dict(b=410,d=1350,m=1100)[role],9)
            if dest.exists():raise Skip('Partial branch present. Keep it for inspection')
            self.task('fit_'+tag,self.a.gpu,prog,'fit',*opts)
        info=load(receipt)
        assert info['variant']==variant and info['steps']==steps and info['seed']==seed
        assert digest(dest/'ema.pt')==info.get('sha256',info.get('weights'))
        if role=='d':
            self.allow(200)
            if not (dest/'infer.json').exists():self.task('infer_'+tag,self.a.gpu,prog,'val',*opts)
            val=load(dest/'infer.json')
            assert val['images']==552 and val['results']['multi']['sha256']==digest(dest/'multi.json')
            if not (dest/'bbox.json').exists():
                self.task('bbox_'+tag,self.a.cpu,PRIOR/'box_eval.py','--gt',self.gt,
                          '--boxes',dest/'multi.json','--out',dest/'bbox.json')
            self.paths[tag]=dest/'multi.json'
        return tag

    def record(self,name,detectors,heads,polish,folder,weights,cut):
        dest=self.runs/name
        scores=load(dest/'scores.json')
        arms=scores['results']
        assert (scores['split'],scores['images'],scores['annotations'],scores['groups'])==('val',552,1912,20)
        assert scores['gt_sha256']==digest(self.gt) and scores['scoring_sha256']==digest(METRIC/'evaluate.py')
        assert scores['metric']=='COCO segm' and scores['max_dets']==[1,10,100]
        assert set(arms)==set(ARMS)
        r=load(dest/'pred/receipt.json')
        meta=load(folder/'boxes.json')['meta']
        assert meta==r['meta'] and not meta['oracle'] and meta['split']=='val'
        assert meta['sources']==[digest(self.paths[n])for n in detectors]
        assert meta['weights']==weights and meta['cut']==cut
        assert r['proposal']==digest(folder/'boxes.json') and r['native']==digest(folder/'main_native/native.json')
        assert r['source']==digest(PRIOR/'refined.py')
        for k,v in arms.items():
            assert v['sha256']==r['results'][k]['sha256']==digest(dest/'pred'/(k+'.jsonl'))
            assert v['unsorted_images']==0 and 0<v['detections']<=55200
            if name in ('ref','rfref'):
                label='scale_detail' if name=='ref' else 'hybrid_detail'
                orig=load(PRIOR/'results'/(label+'.json'))['results'][k]
                assert v['sha256']==orig['sha256'] and v['metrics']==orig['metrics']
        row=dict(name=name,detectors=list(detectors),heads=list(heads),polish=polish,weights=weights,cut=cut,
                 family='extended'if 'rf'in detectors else 'own',metrics=arms[PRIMARY]['metrics'],
                 boxes=meta['boxes'],sha256=arms[PRIMARY]['sha256'],scores_digest=digest(dest/'scores.json'),
                 readouts={k:v['metrics']['AP'] for k,v in arms.items()})
        self.results[name]=row
        self.board()
        self.note(name,'validated',mask_AP=row['metrics']['AP'],family=row['family'])
        return row

    def evaluate(self,name,detectors=('scale',),heads=('old',),polish='old',weights=None,cut=None):
        if name in self.results:return self.results[name]
        self.allow(30)
        weights=list(weights or [1.]*len(detectors))
        if cut is None:cut=.065 if 'rf'in detectors else .02
        dest=self.runs/name
        dest.mkdir(exist_ok=True)
        inputs=[self.paths[k]for k in detectors]
        if name in ('ref','rfref'):
            folder=self.w/('val_scale'if name=='ref'else 'val_hybrid')
        else:
            folder=dest/'val'
            if not (folder/'boxes.json').exists():
                self.allow(95,8.5)
                self.task('boxes_'+name,self.a.cpu,PRIOR/'assemble.py',*self.base,'--out',folder,'--split','val',
                          '--inputs',*inputs,'--grid',*['box'if k=='rf'else 'mask'for k in detectors],
                          '--weights',*weights,'--cut',cut)
            if not (folder/'main/fields.json').exists():
                if list(heads)==['old'] and digest(folder/'boxes.json')==digest(self.w/'val_scale/boxes.json'):
                    shutil.copytree(self.w/'val_scale/main',folder/'main')
                else:
                    self.task('fields_'+name,self.a.gpu,HERE/'ship_head.py','val',*self.base,'--night',self.n,
                              '--folder',folder,'--models',*heads)
            if not (folder/'main_native/native.json').exists():
                if polish=='old':
                    self.task('native_'+name,self.a.gpu,PRIOR/'native.py','eval',*self.base,'--folder',folder)
                else:
                    self.task('native_'+name,self.a.gpu,HERE/'boundary.py','val',*self.base,
                              '--out',self.n/polish,'--folder',folder)
        if not (dest/'pred/receipt.json').exists():
            self.task('readout_'+name,self.a.cpu,PRIOR/'refined.py','--folder',folder,'--out',dest/'pred',
                      '--names',*ARMS,'--workers',3)
        if not (dest/'scores.json').exists():
            self.task('score_'+name,self.a.cpu,METRIC/'evaluate.py','--directory',dest/'pred','--gt',self.gt,
                      '--split','val','--base','coarse','--workers',3,'--draws',0,'--out',dest/'scores.json')
        return self.record(name,detectors,heads,polish,folder,weights,cut)

    def candidate(self,*args,**kwargs):return self.attempt(args[0],self.evaluate,*args,**kwargs)
    def experiment(self,role,variant,seed):
        tag=self.attempt('train_%s_%s_%d'%(role,variant,seed),self.train,role,variant,seed)
        if tag is None:return
        if role=='b':return self.candidate(tag,polish=tag)
        if role=='m':return self.candidate(tag,heads=[tag])
        return self.candidate(tag,[tag])

    def top(self,predicate):
        choices=[r for r in self.results.values() if r['family']=='own'and predicate(r)]
        return max(choices,key=lambda r:r['metrics']['AP'])

    def fusion(self,label):
        # Select only against fixed detector or fixed segmentation controls.
        plain=lambda r:r['polish']=='old' and r['heads']==['old'] and len(r['detectors'])==1
        fixed=lambda r:r['detectors']==['scale'] and r['polish']=='old' and len(r['heads'])==1
        boundary=lambda r:r['heads']==['old'] and r['detectors']==['scale']
        detectors=sorted((r for r in self.results.values()if r['family']=='own'and plain(r)),
                         key=lambda r:-r['metrics']['AP'])
        heads=sorted((r for r in self.results.values()if r['family']=='own'and fixed(r)),
                         key=lambda r:-r['metrics']['AP'])
        if not detectors or not heads:raise Skip('References unavailable')
        topdet=detectors[0]['detectors']
        tophead=heads[0]['heads']
        bestb=self.top(boundary)['polish']
        ds=list(dict.fromkeys(t['detectors'][0]for t in detectors))[:3]
        ms=list(dict.fromkeys(t['heads'][0]for t in heads))[:3]
        def run(s,det,models,polish):
            if any(t['detectors']==list(det) and t['heads']==list(models) and t['polish']==polish
                   for t in self.results.values()):return
            self.candidate(label+'_'+s,det,models,polish)
        run('best_single',topdet,tophead,bestb)
        run('det_pair',ds[:2],['old'],'old')
        run('head_pair',['scale'],ms[:2],'old')
        run('pair',ds[:2],ms[:2],bestb)
        run('full',ds,ms,bestb)
        if 'rfref'in self.results:
            run('rf_single',topdet+['rf'],tophead,bestb)
            run('rf_pair',ds[:2]+['rf'],ms[:2],bestb)
            run('rf_head',['scale','rf'],ms,bestb)

    def report(self,stage,final=False):
        self.board()
        out=self.n/('audit_'+stage+'_'+self.session)
        self.task('review_'+stage,self.a.cpu,HERE/'night_check.py','--root',self.a.root,
                  '--night',self.n,'--out',out,final=final)
        h=digest(out/'checks.json')
        write(self.n/'last_check.json',dict(stage=stage,directory=out.name,sha256=h,
              board=digest(self.n/'board.json'),runs=len(self.results)))
        self.task('report_'+stage,self.a.cpu,HERE/'night_report.py','--night',self.n,'--stage',stage,final=final)
        self.note('review_'+stage,'verified',summary=out.name,sha256=h)
        return out

    def run(self):
        if self.left()<30:raise TimeLimit()
        self.note('queue','started')
        # A previously completed reference can be verified in place. No writes to the old run.
        self.evaluate('ref')
        self.candidate('rfref',['scale','rf'])
        first=self.n/'first.done'
        warm=self.n/'warm.done'
        while first.exists() is False and self.left()>120 and (self.n/'first.started').exists():
            time.sleep(5)
        if not first.exists() and not (self.n/'long_base').exists():
            self.task('long_fit',self.a.cpu,HERE/'first.py','--gpu',self.a.gpu,'--init',self.a.init,
                      '--work',self.n,'--until',self.a.until)
        if first.exists() and load(first)['returncode']==0:
            self.candidate('long',heads=['long_base'])
        self.attempt('review_initial',self.report,'initial')
        if self.a.external_warm:
            self.note('d_base_8201','waiting_for_initial_detector',log='warm.out')
            while not warm.exists() and self.left()>60:
                if not self.a.warm_pid:raise RuntimeError('Missing warmup process id')
                if os.name=='nt':
                    api=ctypes.windll.kernel32
                    h=api.OpenProcess(0x100000,False,self.a.warm_pid)
                    if not h:break
                    closed=api.WaitForSingleObject(h,0)==0
                    api.CloseHandle(h)
                    if closed:break
                time.sleep(10)
        self.experiment('d','base',8201)
        for v in ('edge','base'):self.experiment('b',v,8301)
        self.experiment('d','detail',8201)
        for v in ('axis','iso'):self.experiment('m',v,8111)
        self.attempt('first_mix',self.fusion,'mix1')
        self.attempt('review_first',self.report,'first')
        for v in ('high','local'):self.experiment('d',v,8201)
        for v in ('base','edge'):self.experiment('b',v,8302)
        self.attempt('second_mix',self.fusion,'mix2')
        # Repeat matched pairs before spending remaining time on further seeds.
        for i in (1,2,3):
            if self.left()<1200 or self.free()<13:break
            for v in (('iso','axis') if i%2 else ('axis','iso')):
                self.experiment('m',v,8111+i)
            for v in (('detail','base','local','high')if i%2 else ('base','detail','high','local')):
                self.experiment('d',v,8201+i)
            if i>1:
                for v in ('base','edge'):self.experiment('b',v,8301+i)
            self.attempt('mix_seed_'+str(i),self.fusion,'repeat'+str(i))
            if self.left()>180:self.attempt('review_seed_'+str(i),self.report,'repeat'+str(i))

def main():
    if not __debug__:raise RuntimeError('Requires assertions')
    p=argparse.ArgumentParser()
    for k in ('night','work','init','gpu','cpu','root'):p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--until',required=True)
    p.add_argument('--external-warm',action='store_true')
    p.add_argument('--warm-pid',type=int)
    a=p.parse_args()
    stamp=datetime.fromisoformat(a.until)
    if stamp.tzinfo is None or stamp.timestamp()<=time.time():raise ValueError('Specify a future offset-aware cutoff')
    if a.night.resolve()==a.work.resolve():raise ValueError('Use a separate private directory')
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
    s=Session(a)
    # The file lock is released by the OS on process exit. It is not a persistent power policy.
    with (s.n/'queue.lock').open('a+b')as lock:
        if os.name=='nt':
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        try:
            try:s.run()
            except TimeLimit:s.note('queue','time_limit')
            except Exception as e:
                traceback.print_exc()
                s.errors.append(dict(name='queue',state='error',reason=str(e)[:250]))
            if 'ref'not in s.results:
                s.note('queue','no_valid_reference')
                return 1
            try:valid=s.attempt('final_checks',s.report,'final',True)
            except TimeLimit:valid=None
            state='complete' if valid else 'unverified'
            s.note('queue',state,validated=len(s.results),issues=len(s.errors),
                   check=valid.name if valid else None)
            return 0 if valid else 2
        finally:
            if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
if __name__=='__main__':sys.exit(main())
