"""Train with the existing 3090-image training roster, including negatives."""
from pathlib import Path
import sys, argparse,time,copy,math
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent/'sar_night_20261223')]
from student import ChipNet,torch,nn,F
import ship_head as sh
from ship_head import phase,read,save,digest
def train(a):
    sh.cv2.setNumThreads(1);torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.55)
    teacher=sh.load(a,'m_iso_8113').eval().requires_grad_(False).to('cuda',memory_format=torch.channels_last)
    meta=read(a.night/'m_iso_8113/done.json')
    assert meta['samples']==digest(a.night/'chips/index.json')
    cache=phase.table(argparse.Namespace(work=a.night))
    for kind in a.kinds:
        folder=a.private/kind;folder.mkdir()
        torch.manual_seed(a.seed)
        model=ChipNet(kind).to('cuda',memory_format=torch.channels_last)
        ema=copy.deepcopy(model).eval().requires_grad_(False)
        opt=torch.optim.AdamW(model.parameters(),lr=.0025,weight_decay=.012,fused=True)
        src=[x for x in model.state_dict().values() if x.is_floating_point()]
        dst=[x for x in ema.state_dict().values() if x.is_floating_point()]
        torch.manual_seed(a.seed+1)
        tic=time.perf_counter()
        trace=[];stats=torch.zeros(3,device='cuda')
        for step in range(1,a.steps+1):
            x,t,occ=phase.batch(cache,a,step)
            lr=.0025*(min(1.,step/120) if step<=120 else .04+.96*math.cos(math.pi*.5*(step-120)/(a.steps-120))**2)
            opt.param_groups[0]['lr']=lr;opt.zero_grad(set_to_none=True)
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):yt,qt=teacher(x)
            with torch.autocast('cuda',dtype=torch.bfloat16):y,q=model(x)
            hard,iou=phase.loss(y,q,t,occ)
            # Distil the two occupancy grids and the teacher's 11 quality logits.
            prob=(yt/1.5).sigmoid()
            soft=F.binary_cross_entropy_with_logits(y/1.5,prob,reduction='none')
            edge=1.+6.*prob*(1.-prob)
            kd=(soft*edge).mean()*2.25+.12*F.binary_cross_entropy_with_logits(q,qt.sigmoid())
            loss=hard+.75*kd
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),3.,error_if_nonfinite=True);opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(dst,src,max(.018,3/(step+2)))
                stats+=torch.stack([loss.detach(),iou.detach(),kd.detach()])
            if step in (1,20,a.steps) or step%300==0:
                last=trace[-1]['step'] if trace else 0
                z=(stats/(step-last)).tolist();stats.zero_()
                row=dict(step=step,loss=z[0],batch_iou=z[1],soft=z[2],seconds=time.perf_counter()-tic)
                print(kind,row,flush=True);trace.append(row)
        state=folder/'ema.pt'
        with state.open('xb') as fp:torch.save(ema.cpu().state_dict(),fp)
        check=ChipNet(kind);check.load_state_dict(torch.load(state,map_location='cpu',weights_only=True))
        assert all(torch.equal(x,y) for x,y in zip(check.state_dict().values(),ema.state_dict().values()))
        rec=dict(kind=kind,params=sum(v.numel() for v in model.parameters()),source=digest(Path(__file__)),
            architecture=digest(HERE/'student.py'),teacher=meta['weights'],samples=meta['samples'],data=meta['phase'],
            steps=a.steps,seed=a.seed,batch=a.batch,size=a.size,sha=digest(state),trace=trace)
        save(folder/'train.json',rec)
        print(kind,'VERIFIED',rec['params'],rec['sha'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('night','private'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--steps',type=int,default=2400)
    p.add_argument('--seed',type=int,default=10401)
    p.add_argument('--batch',type=int,default=20)
    p.add_argument('--size',type=int,default=160)
    p.add_argument('--kinds',nargs='+',default=['dw','dense','partial'])
    train(p.parse_args())
