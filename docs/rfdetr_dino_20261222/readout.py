"""Vary detector scale and LIE sensor sampling independently on a fixed model."""
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from dino import (Joint,torch,F,nn,load,modules,arguments,sha,encode,json,images,
                  codebook,emit,native_raster,STOCK,_raster)
from network import nested_tensor_from_tensor_list
from engine import make_coco_transforms_square_div_64
from torchvision.transforms.functional import to_tensor
from fit_joint import groups,restore
from subpatch import CellModel


def prepare(size):
    assert size%48==0
    tr=make_coco_transforms_square_div_64('val',size,multi_scale=False,expanded_scales=False,
        skip_random_resize=True,patch_size=12,num_windows=1,aug_config=None,scale_jitter=False,
        gpu_postprocess=False)
    def op(image):
        x,_=tr(image,None)
        assert x.shape==(3,size,size)
        return nested_tensor_from_tensor_list([x],block_size=12).to('cuda')
    return op


def resize(x,size):
    if x.shape[-2:]==(size,size):
        return x
    return F.interpolate(x,size=size,mode='bilinear',align_corners=False)


def inputs(net,ids):
    head=net.heads['lie']
    x=head.last(net.tap.before)
    proj=net.tap.head.spatial_features_proj(x)
    z=torch.einsum('bchw,bnc->bnhw',proj,net.tap.q[:,ids])+net.tap.head.bias
    return z,head.link(head.spatial(head.compress(x))),head.coef(net.tap.hs[:,ids])


def render(head,prep,rgb,size):
    z,ctx,coeff=prep
    field=resize(rgb,size)
    gray=field.mean(1,keepdim=True)
    contrast=gray-F.avg_pool2d(gray,5,1,2)
    h,v=head.lie(field)
    signal=head.sensor(torch.cat([gray,contrast,h,v],1))
    basis=head.fusion(torch.cat([signal,resize(ctx,size)],1))
    return resize(z,size)+torch.einsum('bdhw,bnd->bnhw',basis,coeff)


def model_for(a):
    ops=modules(a.source)
    model,prep=load(a)
    prior=a.prior/str(a.seed)/'fine'
    if a.checkpoint=='anchor':
        net=Joint(model,ops,prior,[],a.init)
    else:
        root=a.work/str(a.seed)/a.checkpoint
        info=json.loads((root/'train.json').read_bytes())
        a.depth=info['depth']
        assert a.size==info.get('detector_size',576)
        net=Joint(model,ops,prior,info['sites'],info['init'])
        groups(net,a)
        restore(net,root,info)
    return net.eval(),prep if a.size==576 else prepare(a.size)


@torch.no_grad()
def run(a):
    net,prep=model_for(a)
    root=a.work/str(a.seed)/a.name
    root.mkdir(parents=True)
    for split in a.splits:
        folder=root/split
        folder.mkdir()
        total=0
        t=time.perf_counter()
        meta=dict(seed=a.seed,checkpoint=a.checkpoint,input=a.size,split=split,alpha=a.alpha,arms={})
        for i,(row,image) in enumerate(images(a,split),1):
            batch=prep(image)
            raw=net.raw(batch)
            prob=raw['pred_logits'][0].sigmoid()
            q=net.quality(raw)[0].sigmoid()
            prob[:,0]=(1-a.alpha)*prob[:,0]+a.alpha*q
            code=codebook(prob)
            ids=code[0]
            total+=len(ids)
            up=inputs(net,ids)
            rgb=to_tensor(image).unsqueeze(0).cuda()
            assert rgb.shape[1]==3 and rgb.shape[-1]==(800 if split=='dev' else 512)
            side=image.width
            base=render(net.heads['lie'],up,net.rgb,432)
            if i==1:
                check=net.detail(torch.tensor(ids,device='cuda'))
                meta['original_error']=float((base-check).abs().max())
                assert meta['original_error']<1.e-4
            def export(name,values):
                if i==1:
                    (folder/name).mkdir()
                assert torch.isfinite(values).all()
                rles=(_raster(values[0]) if side==800 else native_raster(values[0],(side,side)))
                emit(folder/name,row['image_id'],code,dict(zip(ids,rles,strict=True)))
            export('stock',base)
            native=render(net.heads['lie'],up,rgb,side)
            export('native',native)
            ref=resize(base,side)
            export('blend',.5*(native+ref))
            if not a.short:
                export('sensor432',render(net.heads['lie'],up,rgb,432))
                export('cut_low',native+.3)
                export('cut_high',native-.3)
                export('sharp',1.5*native-.5*ref)
                export('grid',render(net.heads['lie'],up,net.rgb,a.size))
            if i%200==0:
                print(i,round(time.perf_counter()-t,2),flush=True)
            del ref,native,base
        assert i=={'dev':705,'rsdd':74}[split]
        for name in sorted(folder.iterdir()):
            meta['arms'][name.name]=dict(sha256=sha((name/STOCK).read_bytes()),detections=total)
        meta.update(images=i,seconds=time.perf_counter()-t)
        (folder/'export.json').write_bytes(encode(meta))
        print(split,i,total,meta['seconds'],flush=True)
    net.close()


if __name__=='__main__':
    p=arguments()
    p.add_argument('--size',type=int,default=576)
    p.add_argument('--alpha',type=float,default=.65)
    p.add_argument('--checkpoint',default='anchor')
    p.add_argument('--short',action='store_true')
    p.add_argument('--splits',nargs='+',default=['dev','rsdd'])
    run(p.parse_args())
