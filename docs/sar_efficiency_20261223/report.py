"""Build a standalone Chinese report from verified numeric summaries, no per-image data."""
from pathlib import Path
import json,argparse
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def make(folder):
    metrics=read(folder/'test.json')
    plan=read(folder/'plan.json')['models']
    timing=read(folder/'speed.json')
    assert timing['plan']==metrics['plan']
    speed=timing['systems']
    errors=read(folder/'errors.json')['systems']
    shore=read(folder/'shore.json')['systems']
    sensitivity=read(folder/'cutoff.json')['results']
    rows=[]
    arms={'pair':('双路','R50 + R101，双分割器，32 个检测视角'),
          'mono':('单路','R50，单分割器，16 个检测视角'),
          'dual2':('单路半视角','R50，单分割器，8 个检测视角'),
          'native':('单路原尺度','R50，单分割器，4 个检测视角')}
    for tag in ['old','joint']+[k+'_'+z for k in arms for z in ['raw','size']]:
        v=metrics['results'][tag];m=v['metrics']
        t=speed[tag];e=errors[tag]
        c=next(r for r in e['rows'] if r['score']==.3)
        f=next(r for r in e['froc'] if r['max_fpi']==.5)
        assert c['tp']+c['fn']==5922 and c['fp']+c['tp']==c['detections']
        delta=v['paired']['old']['AP']
        if tag in ('old','joint'):
            name='上轮推荐版' if tag=='old' else '上轮完整组合'
            profile='双路查询与尺度校准' if tag=='old' else '含第三路检测器与尺度校准'
            chosen=False
        else:
            arm,post=tag.rsplit('_',1)
            label,profile=arms[arm]
            name=label+(' · 校准' if post=='size' else ' · 原分')
            chosen=plan[arm]['primary']==post
            assert t['network']==sum(plan[arm]['parameters'].values())
        rows.append(dict(id=tag,name=name,profile=profile,selected=chosen,params=t['network']/1e6,
            fps=t['fps'],p95=t['p95_ms'],ap=m['AP'],ap50=m['AP50'],ap75=m['AP75'],apl=m['APl'],
            **delta,fp=c['fp'],fn=c['fn'],omission=c['fg_omission'],pd05=f['pd'],
            inshore=shore[tag]['inshore']['metrics']['AP'],offshore=shore[tag]['offshore']['metrics']['AP'],
            no_low=sensitivity[tag]['metrics']['AP'] if tag in sensitivity else None))
    assert len(rows)==len(speed)==10 and sum(r['selected'] for r in rows)==4
    note=('HRSID JPG 历史测试集 1,962 张，5,922 条标注。ΔAP 相对上轮推荐版，区间为按 136 个影像来源前缀配对重采样 1,500 次的 95% 百分位区间。'
        '各档按验证 AP 选择，原分含候选查询，校准另用 7 个线性系数。虚警、漏警和全图缺失采用分数 0.30，匹配 IoU ≥ 0.50。'
        '不同模型的分数含义有差异，固定虚警预算的检出率由测试曲线计算。RTX 3090 Ti 同图单张推理，每轮预热 8 张、计时 64 张，两轮逆序，含检测至掩膜编码，不含加载和 JPEG 解码。'
        '测试集曾用于开发，区间未包含训练和选型误差。')
    return dict(rows=rows,note=note)

def write(folder,out):
    data=make(folder)
    text=(HERE/'compare.html').read_text(encoding='utf8')
    assert text.count('/*DATA*/null')==1
    text=text.replace('/*DATA*/null',json.dumps(data,ensure_ascii=False,allow_nan=False))
    text=text.replace("scope=all.some(r=>kind(r)==='pick')?'pick':'all'","scope='all'")
    text=text.replace('direction=-1, current;', "direction=-1, current=all.slice().sort((a,b)=>b.ap-a.ap)[0].no;")
    with out.open('x',encoding='utf8',newline='\n') as f:f.write(text)
    for v in data['rows']:
        print(v['id'],'%.3f AP, %.3f FPS, %.3f M'%(v['ap'],v['fps'],v['params']))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,default=HERE/'results')
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    write(args.folder,args.out)
