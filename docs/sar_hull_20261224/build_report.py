"""Render the private reader's handout and CSV tables. Public inputs are aggregate JSON only."""
from pathlib import Path
import argparse,sys,hashlib,csv
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sar_repeat_20261223'))
from tables import layout,fitz,page,txt,note,row,box,read,text,end,PdfPages,M,C,T,R,B,BG
RES=HERE/'results'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def get(k):return read(RES/(k+'.json'))
def pm(x,n=3):
    if not x:return '—'
    return text(x['mean'],n)+(' ± '+text(x['sd'],n) if x['sd']!=None else '')
def dif(d):
    a,b=d['interval95']
    return '%+.3f  [%+.3f, %+.3f]'%(d['delta'],a,b)
def mean(z,k,n=2):return text(z[k]['mean'],n) if z[k] else '—'
def open_rows():
    for key,name in [('dacf','DACF-Net R50'),('lfg','LFG-Net R50')]:
        item=get(key)
        for view in [key,key+'4']:
            yield key,name,view,item,item['scores'][view]
SLABEL={'base':'原采样','base_fill':'原采样 + 补全','weak_base':'弱对比','weak_fill':'弱对比 + 补全',
        'clutter_base':'杂波','clutter_fill':'杂波 + 补全','both_base':'弱对比 + 杂波','both_fill':'三项组合'}
HORDER=[('base','原始双路'),('scores','仅调整分数'),('original','低分辨率 · 原检测器'),('reg','低分辨率 · 常规续训'),
        ('view','提高整图采样比例'),('source','大船采样 · 原掩膜头'),('normalmask','大船采样 · 长框掩膜头'),('chosen','大船采样 · 长框头加补全')]
def front(pdf):
    page('SAR 舰船实例分割    /    提高大船检出与船体覆盖','HRSID JPG 与 PSeg-SSDD 分开训练和评价   /   置信度阈值 0.30   /   匹配 IoU 0.50   /   AP 按 COCO 0.50 至 0.95','01')
    a=get('repeat_hrs');b=get('repeat_ssdd')
    dat=[('HRSID 原双路',a,'base'),('HRSID 大船分支',a,'chosen'),('SSDD 原方案',b,'base'),('SSDD 弱对比采样',b,'weak_base')]
    txt(37,139,'验证集选定的两套配置',16,C,True)
    txt(1545,139,'均值 ± 训练样本标准差，三次训练分别评分',11,M,False,'right')
    x=[48,462,615,764,946,1108,1290,1524]
    row(189,x,['模型','Mask AP','AP75','AP 大','虚警 / 漏警','缺失 %','外溢 %','弱对比检出率 %'],True)
    for i,(label,t,k) in enumerate(dat):
        z=t['results'][k]
        row(232+43*i,x,[label,pm(z['AP']),mean(z,'AP75'),mean(z,'APl',3),
             mean(z,'FP',1)+' / '+mean(z,'FN',1),mean(z,'omission'),mean(z,'spill'),mean(z,'weak_pd')],em=i%2==1)
    txt(37,434,'HRSID   /   原始大船标注 76 艘，分布于 45 张图',16,C,True)
    z=a['results'];start=z['base'];after=z['chosen']
    blocks=[('大船 AP','APl',100.),('命中数','large',76.),('大船前景缺失率 %','large_omission',100.)]
    for i,(label,k,cap) in enumerate(blocks):
        x=40+508*i
        txt(x,494,label,14,M,True)
        for j,(m,col) in enumerate([(start,B),(after,T)]):
            y=553+48*j
            txt(x,y,'原方案' if not j else '新分支',11,col,True)
            box(x+84,y-10,282,20,'#ebf0f3')
            box(x+84,y-10,282*m[k]['mean']/cap,20,col)
            txt(x+440,y,mean(m,k,1),13,col,True,'right')
    txt(37,703,'三次训练的平均 AP 差值及测试抽样区间',16,C,True)
    for j,(label,t,k) in enumerate([('HRSID',a,'chosen'),('SSDD',b,'weak_base')]):
        c=t['contrasts'][k]
        note(761+j*47,label,dif(dict(delta=c['AP']['mean'],interval95=c['interval95']))+'    /    逐次差值    '+'、'.join('%+.3f'%v for v in c['AP']['values']))
    note(889,'训练重复','HRSID 只重复新增的检测与分割分支，前期双路主模型固定。SSDD 原方案和弱对比方案均按三次目标域微调计算。')
    note(938,'统计范围','每组按 HRSID 文件名前缀或 SSDD 图像配对重采样 1,500 次。区间以固定权重为条件，未覆盖网络筛选和重训的波动。')
    note(987,'目标定义','按原始标注面积至少 9,216 平方像素定义大船。SSDD 测试仅有两艘大船，不能据此比较大目标能力。')
    note(1036,'误差定义','全图缺失率以真值前景为分母，包含漏掉的整船。外溢率以预测前景为分母。固定分数下的虚警和漏警受分数校准影响。')
    note(1085,'硬件与划分','单卡 RTX 3090 Ti。两套测试名单已有开发历史。HRSID 测试大船只有七个来源前缀，研究未验证未知港口的性能。')
    end(pdf)

def big(pdf):
    page('大船专项消融   /   定向采样与完整船体监督','HRSID 首组   /   相同的 1,962 张图、5,922 条标注   /   固定双路主模型   /   源模型与新增分支均独立于 RF-DETR','02')
    d=get('hrs_test')['results'];it=get('large_interval')
    txt(36,137,'低分辨率检测后，按原图坐标重建大掩膜',16,C,True)
    x=[48,481,621,769,910,1040,1191,1342,1522]
    row(184,x,['方案','AP','AP 大','大船命中','大船低分','虚警','漏警','缺失 %','外溢 %'],True)
    for j,(key,title) in enumerate(HORDER):
        a=d[key];m=a['metrics'];u=a['diagnosis']['large'];q=a['diagnosis']['all']
        row(227+43*j,x,[title,text(m['AP'],3),text(m['APl'],3),u['TP'],u['low_recoverable'],q['FP'],q['FN'],text(q['omission']),text(q['spill'])],em=key=='chosen')
    txt(36,610,'来源敏感性   /   每次移除一个含大船的影像前缀',16,C,True)
    txt(1548,610,'纵轴方向为新分支减原始双路的 AP 大增量',11,M,False,'right')
    for j,v in enumerate(it['leave_one_positive_source_out']):
        xpos=54+214*j
        box(xpos,791-v*5,145,v*5,T)
        txt(xpos+72,772-v*5,'%+.2f'%v,12,C,True,'center')
        txt(xpos+72,817,'移除来源 '+str(j+1),10,M,False,'center')
    note(881,'大船增量',dif(it)+'    /    1,500 次来源抽样中有 1,499 次含大船，另一次无分母。首组的七次移除检验均为正值。')
    note(930,'控制条件','额外检测器各训练 1,600 步。原检测权重、常规续训和整图增强三组均用相同补全头。最后三行固定大船采样检测器。')
    note(979,'作用区别','单独提高大掩膜赔率可增加固定阈值下的命中数，未带来 AP 大提升。定向采样对照差距更大，补全损失的独立贡献较小。')
    note(1028,'低分含义','低于 0.30 但与尚未匹配真值的 IoU 达 0.50。每图仍只计算前 100 个实例。新增检出也会伴随新的虚警和背景外溢。')
    note(1077,'选择限制','75 个验证候选中，首先保留整体 AP 损失不超过 0.20 点的方案，再按大船 AP 选优。验证集 14 艘大船仅来自一个影像前缀。')
    end(pdf)
def factors(pdf):
    page('三项改动的组合消融   /   补全、弱对比与杂波','PSeg-SSDD   /   去重后训练 742 张、验证 160 张、测试 232 张   /   原图共 546 艘船，弱对比组共 137 艘','03')
    trials=get('repeat_ssdd');data=trials['results']
    txt(36,134,'原尺度四旋转   /   每组检测 2,200 步，掩膜 1,800 步',16,C,True)
    x=[48,442,616,761,894,1052,1209,1361,1525]
    row(183,x,['采样与监督','AP ± SD','AP75','弱对比命中','虚警','漏警','缺失 %','外溢 %','已检缺失 %'],True)
    for i,(k,label) in enumerate(SLABEL.items()):
        z=data[k]
        row(226+43*i,x,[label,pm(z['AP']),mean(z,'AP75'),*[mean(z,j,1) for j in ('weak','FP','FN')],*[mean(z,j) for j in ('omission','spill','tp_miss')]],em=k=='weak_base',size=11)
    txt(36,598,'近岸子集与整体 AP 稳定性',16,C,True)
    x=[48,416,584,738,926,1096,1526]
    row(648,x,['采样与监督','近岸 AP','近岸虚警','近岸漏警','近岸 Pd %','整体 Pd %','整体 AP 差值和 95% 区间'],True)
    for i,k in enumerate(['base','weak_base','clutter_base','both_base','both_fill']):
        z=data[k];r=trials['contrasts'].get(k)
        row(691+i*43,x,[SLABEL[k],mean(z,'shore_AP'),mean(z,'shore_FP',1),mean(z,'shore_FN',1),mean(z,'shore_pd10'),mean(z,'pd10'),
            dif(dict(delta=r['AP']['mean'],interval95=r['interval95'])) if r else '参考'],em=k=='weak_base')
    note(927,'预先选型','绿色标出验证选定模型。训练与推理没有根据测试排序更换模型。其余组合用于评估单个因素以及组合影响。')
    note(976,'代理指标','弱对比按框内亮度 90 分位相对外环的标准化差异取低四分位，无法等同实际散射截面。杂波采样依据标注框外的局部纹理。')
    note(1025,'船体补全','原双网格损失增加不对称 Tversky 项与横纵投影覆盖。已检缺失率仅统计成功匹配的实例，召回变化也会改变匹配集合。')
    note(1074,'检出率 Pd','每图 0.10 次虚警以内的回顾性最高检出率。近岸口径来自官方测试分组，阈值由分数曲线得到，不能作为固定部署阈值。')
    end(pdf)

def compare(pdf):
    page('开源 SAR 实例分割模型   /   独立训练对照','PSeg-SSDD   /   本项目检测器种子 9201、掩膜种子 9513   /   两种外部网络均在 160 张独立验证图选轮','04')
    txt(36,136,'每轮单视图验证 AP',16,C,True)
    engines=[('dacf','DACF-Net',T),('lfg','LFG-Net',B)]
    vals=[q['val_AP'] for tag,_,_ in engines for q in get(tag)['schedule']]
    ceil=10*int(max(vals)/10+1)
    for i in range(0,ceil+1,10):
        y=479-270*i/ceil
        box(100,y,940,1,'#d7e3e8');txt(84,y,i,10,M,False,'right')
    epochs=[113+83*i for i in range(12)]
    for k,x in enumerate(epochs):txt(x,505,k+1,11,M,False,'center')
    for j,(tag,name,color) in enumerate(engines):
        obs=get(tag);series=obs['schedule'];idx=obs['best_epoch']-1
        z=[479-270*k['val_AP']/ceil for k in series]
        layout.ax.plot(epochs,z,color=color,lw=2.5,marker='o',ms=5)
        layout.ax.scatter([epochs[idx]],[z[idx]],color=color,s=120,edgecolor='white',zorder=5)
        msg=name+'  ·  R50'
        y=215+j*157
        txt(1107,y,msg,15,color,True)
        txt(1107,y+39,'最佳第 %d 轮    /    %.2f AP'%(idx+1,series[idx]['val_AP']),13,C,True)
        txt(1107,y+75,'末轮 %.2f AP    /    共 %d 步'%(series[-1]['val_AP'],obs['steps']),11,M)
        txt(1107,y+108,'训练用时 %.1f 分钟'%(obs['seconds']/60),11,M)
    txt(36,569,'同一测试集上的实例分割结果',16,C,True)
    x=[48,467,594,724,860,983,1124,1276,1396,1531]
    row(618,x,['模型','参数 M','AP','AP50','AP75','近岸 AP','虚警','漏警','缺失 %','外溢 %'],True,size=11)
    p=get('ssdd_test')
    entries=[(name+' ×'+('1' if view==k else '4'),o['parameters'],s) for k,name,view,o,s in open_rows()]
    entries.extend((name,get('speed_ssdd')['results']['chosen']['params'],p['results'][k]) for name,k in [('原方案 ×4','base'),('弱对比 ×4','weak_base')])
    for i,(n,count,z) in enumerate(entries):
        m=z['metrics']
        row(661+43*i,x,[n,text(count/1e6),text(m['AP']),text(m['AP50']),text(m['AP75']),text(z['by_site']['inshore']['AP']),
            m['FP'],m['FN'],text(m['omission']),text(m['spill'])],em=i==len(entries)-1,size=11)
    note(955,'训练投入','两种公开网络使用 ImageNet 骨干并在 SSDD 训练 12 轮。本项目使用 HRSID 预训练后分支微调。三者的预训练成本和计算量不同。')
    note(1004,'可比边界','DACF-Net 采用 512 等比输入。LFG-Net 使用 800 输入及本机的 DCNv2 接口适配。外部网络各训练一次，跑完日程不代表已充分收敛。')
    note(1053,'视图与选轮','×1 表示官方单视图，×4 表示四旋转。外部网络仅按单视图验证 AP 选权重。此页本项目也只列首组，避免用三次最优比较。')
    note(1102,'结论范围','模型、初始化、推理及选轮均已列明。只比较本次采用的可执行配置，不能据此推断所有 SAR 实例分割网络的排名。')
    end(pdf)

def speed(pdf):
    page('参数与速度   /   重复训练与工程成本','原图坐标实例分割   /   单卡、批量 1、四旋转   /   含后处理和掩膜 RLE 编码，排除权重加载、读盘与图像解码','05')
    txt(36,134,'本项目同一批验证图的交替在线测速',16,C,True)
    x=[48,495,747,999,1241,1522]
    row(184,x,['模型','参数 M','FPS','平均毫秒','中位毫秒','P95 毫秒'],True)
    for j,(d,k,n) in enumerate([('hrs','base','HRSID 原双路'),('hrs','chosen','HRSID 大船分支'),('ssdd','base','SSDD 原方案'),('ssdd','chosen','SSDD 弱对比采样')]):
        z=get('speed_'+d)['results'][k]
        row(227+j*43,x,[n,text(z['params']/1e6),text(z['fps']),text(1000/z['fps'],1),text(z['median_ms'],1),text(z['p95_ms'],1)],em=k=='chosen')
    txt(36,435,'外部模型全测试集推理计时',16,C,True)
    x=[48,553,795,1021,1263,1524]
    row(485,x,['模型','输入约束','参数 M','单视图 FPS','四视图 FPS','最佳验证轮'],True)
    for j,k in enumerate(('dacf','lfg')):
        q=get(k);v=q['receipt']['fps']
        row(528+j*43,x,[['DACF-Net R50','LFG-Net R50'][j],['512','800'][j],text(q['parameters']/1e6),text(v[k]),text(v[k+'4']),q['best_epoch']])
    txt(36,655,'三次独立训练的主指标',16,C,True)
    x=[48,494,699,901,1123,1525]
    row(706,x,['指标','第 1 次','第 2 次','第 3 次','均值 ± SD','原方案均值'],True)
    for j,(d,k,metric,label) in enumerate([('hrs','chosen','AP','HRSID 整体 AP'),('hrs','chosen','APl','HRSID 大船 AP'),
        ('hrs','chosen','large','HRSID 大船命中'),('ssdd','weak_base','AP','SSDD 整体 AP'),('ssdd','weak_base','shore_AP','SSDD 近岸 AP')]):
        a=get('repeat_'+d)['results'];s=a[k][metric]
        row(749+43*j,x,[label,*[text(v) for v in s['values']],pm(s),mean(a['base'],metric)],em=j==1)
    note(989,'测速范围','两套自研模型各预热 8 张，随后在相同 64 张验证图上交替测速。外部算法单独运行完整 232 张测试图，单视图复用第一次预测。')
    note(1038,'比较限制','各次设备时段和图像组成有差异。速度只用于估算本机部署成本。检测器与分割器分开微调，单分支运行不集成三次训练权重。')
    note(1087,'重复范围','首次测试完成后追加两组种子，保持验证集选定的配方。后续图例只用首组预测，选择兼顾优势与失败，样本比例以全量评估为准。')
    end(pdf)

def csvs(out):
    with (out/'metrics.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        cols=list(get('repeat_ssdd')['results']['base'])
        w.writerow(['dataset','method','run',*cols])
        for d in ('hrs','ssdd'):
            for k,v in get('repeat_'+d)['results'].items():
                for i in range(len(v['AP']['values'])):
                    w.writerow([d,k,i+1,*[v[x]['values'][i] if v[x] else '' for x in cols]])
    with (out/'ablation.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['dataset','method','variant','AP','AP50','AP75','APs','APm','APl','FP','FN','miss%','spill%','tp_miss%','inshore_AP','inshore_FP','weak_TP','large_TP'])
        for d,keys in [('hrs',HORDER),('ssdd',list(SLABEL.items()))]:
            for key,label in keys:
                z=get(d+'_test')['results'][key];m=z['metrics'];p=z['diagnosis']
                w.writerow([d,key,label,*[m[x] for x in ('AP','AP50','AP75','APs','APm','APl')],p['all']['FP'],p['all']['FN'],m['omission'],m['spill'],
                    p['all']['tp_omission'],z['by_site']['inshore']['AP'],p['inshore']['FP'],p['weak']['TP'],p['large']['TP']])
    with (out/'external.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['method','epoch','view_count','params','fps','AP','AP50','AP75','APs','APm','APl','FP','FN','omission','spill','inshore_AP','ours_minus_model','lower95','upper95'])
        for k,name,view,t,s in open_rows():
            w.writerow([name,t['best_epoch'],1 if view==k else 4,t['parameters'],t['receipt']['fps'][view],
                *[s['metrics'][x] for x in ('AP','AP50','AP75','APs','APm','APl','FP','FN','omission','spill')],
                s['by_site']['inshore']['AP'],t['paired'][view]['ours_minus_other'],*t['paired'][view]['interval95']])
    with (out/'epochs.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['method','epoch','loss','val_AP','val_AP75','train_seconds','val_seconds','best'])
        for k in ('dacf','lfg'):
            t=get(k)
            for r in t['schedule']:
                w.writerow([k,*[r[x] for x in ('epoch','loss','val_AP','val_AP75','train_seconds','val_seconds')],int(r['epoch']==t['best_epoch'])])

def make(out):
    out.mkdir(exist_ok=True)
    with PdfPages(out/'results.pdf') as pdf:
        for draw in (front,big,factors,compare,speed):draw(pdf)
    doc=fitz.open()
    with fitz.open(str(out/'results.pdf')) as z:
        assert z.page_count==5
        doc.insert_pdf(z)
    for d,src in [('hrs',out),('ssdd',out/'Native'),('ssdd',out)]:
        p=src/(d+'.pdf');rec=read(src/(d+'.json'))
        assert not rec['preview'] and rec['pdf']==digest(p) and rec['source']==digest(HERE/'panels.py')
        assert rec['png']==digest(src/(d+'.png'))
        assert rec['predictions']['base']==get(d+'_test')['hashes']['base']
        assert rec['predictions']['selected']==get(d+'_test')['hashes']['chosen' if d=='hrs' else 'weak_base']
        if d=='ssdd':
            for k in ('dacf','lfg'):assert rec['predictions'][k]==get(k)['receipt']['outputs'][k+('4' if src==out else '')]
        with fitz.open(str(p)) as z:
            assert z.page_count==1
            doc.insert_pdf(z)
    doc.set_toc([[1,label,i+1] for i,label in enumerate(['结果总览','大船消融','三项组合','外部模型','参数与速度','HRSID 大船案例','SSDD 外部单视图','SSDD 外部四旋转'])])
    final=out/'SAR_Hull.pdf'
    doc.save(str(final),garbage=3,deflate=True);doc.close()
    with fitz.open(str(final)) as z:
        assert len(z.get_toc())==z.page_count==8
        for i in range(8):
            with fitz.open(str(out/('results.pdf' if i<5 else ['hrs.pdf','Native/ssdd.pdf','ssdd.pdf'][i-5]))) as a:
                assert a[i if i<5 else 0].get_pixmap().samples==z[i].get_pixmap().samples
    csvs(out)
    print('Checked eight pages, image identity and method selection')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    make(p.parse_args().out)
