"""Reader's local handout and machine-readable comparison. No pixel data are published."""
from pathlib import Path
import csv,json,sys,argparse
from statistics import median
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sar_domain_train_20261223'))
import report as layout
from report import page,row,txt,note,box,plt,PdfPages,fitz,T,M,C,B,R,line,BG
N={'ssdd':'PSeg-SSDD','rsdd':'RSDD 公开','scene':'RSDD 隔离','common':'同图配对'}
L={'ours':'本项目 ×4','cat4':'CAT ×4','cat':'CAT ×1','maskrcnn4':'Mask R-CNN ×4','maskrcnn':'Mask R-CNN ×1',
   'overlap':'本项目 · 共享景','overlap_cat4':'CAT · 共享景','frozen':'直接迁移'}
def read(p):return json.loads(p.read_bytes())
def load():
    docs={}
    for d in N:
        x=read(HERE/'results'/('bench_'+d+'.json'))
        assert x['test']==d and x['results']['ours']['n']==x['results']['cat4']['n']==3
        docs[d]=x
    return docs
def text(v,d=2):return ('%.*f'%(d,v)) if v is not None else '—'
def m(row,k,d=2):
    z=row['metrics'][k]
    return text(z['mean'],d) if z else '—'
def ms(k):
    v=k['metrics']['AP']
    return text(v['mean'])+' ± '+text(v['sd']) if v['sd'] is not None else text(v['mean'])
def diff(x):
    lo,hi=x['interval95']
    return '%+.2f  [%+.2f, %+.2f]'%(x['difference']['mean'],lo,hi)
def end(pdf):pdf.savefig(layout.f);plt.close(layout.f)
def p1(pdf,data):
    page('SAR 舰船实例分割   /   三组随机种子复训','原尺度 800 画布   /   各自从 HRSID 初始化   /   目标域分别训练   /   相同测试图和四旋转视图   /   主指标为 COCO Mask AP','01')
    txt(36,137,'逐次得分和训练波动',16,C,True)
    cols=[47,369,518,658,797,1033,1188,1342,1533]
    row(185,cols,['数据集','方法','第 1 次','第 2 次','第 3 次','均值 ± 样本 SD','AP50','AP75','虚警 / 漏警'],True)
    j=0
    for d in ('ssdd','rsdd','scene'):
        x=data[d]
        for k in ('ours','cat4'):
            z=x['results'][k]
            row(228+j*43,cols,[N[d],L[k],*[text(v) for v in z['metrics']['AP']['values']],ms(z),m(z,'AP50'),m(z,'AP75'),
                    m(z,'FP',1)+' / '+m(z,'FN',1)],em=k=='ours');j+=1
    txt(36,517,'平均 AP 差值与测试样本不确定性',16,C,True)
    txt(1540,517,'本项目减去 CAT，正值表示本项目较高',11,M,False,'right')
    cols=[47,318,536,732,940,1221,1533]
    row(569,cols,['划分','测试图','船只','重采样单元','平均差值','区间下限','区间上限'],True)
    for j,d in enumerate(('ssdd','rsdd','scene')):
        x=data[d];dd=x['contrasts']['ours_minus_cat4']
        row(612+j*43,cols,[N[d],x['images'],x['instances'],str(x['resampling']['groups'])+(' 张图' if d=='ssdd' else ' 景'),
             '%+.2f'%dd['difference']['mean'],*['%+.2f'%v for v in dd['interval95']]])
    txt(36,780,'证据范围',16,C,True)
    note(830,'训练随机性','三次独立目标域训练，直接汇总各次得分。没有跨种子融合或按测试集选权重。虚警、漏警取三次计数的均值。')
    note(879,'抽样区间','同一批测试样本配对重采样 1,500 次。每次先按模型和种子分别重算 AP，再平均差值。95% 区间未包含重新训练的不确定性。')
    note(928,'时间匹配','每组按本项目两阶段的优化墙钟总时间给外部方法分配预算。输入窗口、优化器、有效更新次数、预训练历程与算力利用率不同。')
    note(977,'划分','SSDD 清除训练重复，保留官方测试集。RSDD 公开名单的训练和测试共享采集景，额外设置采集景互斥划分。')
    note(1026,'共享历史','公开测试集曾用于早期迁移评估。新的场景划分固定后单独训练。不能据此代表跨地点泛化、统一收敛结果或全部开源方法排名。')
    note(1075,'读图规则','后续定性图均使用第一组微调权重。每种场景展示不同误差方向，图像按明确规则选取，不能代替整体统计。')
    end(pdf)
def p2(pdf,data):
    page('训练和测试按采集景隔离后，表现有何变化','Instance-RSDD   /   87 个训练景、13 个验证景和 25 个测试景   /   数据按源影像产品及采集信息分组','02')
    txt(36,134,'只在两种划分都能评测的 166 张图上做配对',16,C,True)
    txt(36,177,'同一批 193 艘船，25 个采集景。隔离模型训练图从 2,736 张减为 2,121 张，差异同时受到训练数据量和构成变化的影响。',12,M)
    cols=[47,394,677,878,1099,1320,1532]
    row(230,cols,['模型','共享景 AP','隔离后 AP','差值','区间下限','区间上限','三次同方向'],True)
    c=data['common']
    for j,(a,b,k) in enumerate([('ours','overlap','held_minus_shared'),('cat4','overlap_cat4','cat_held_minus_shared')]):
        dz=c['contrasts'][k];z=dz['difference']
        row(273+j*43,cols,[L[a],ms(c['results'][b]),ms(c['results'][a]),'%+.2f'%z['mean'],
           *['%+.2f'%v for v in dz['interval95']],'是' if min(z['values'])>0 or max(z['values'])<0 else '否'])
    txt(36,383,'隔离测试集的 781 张图只评估隔离后训练的模型',16,C,True)
    txt(36,427,'其中 615 张来自旧训练名单，旧模型见过这些图。两侧均无同景切片、同产品编号或整图精确重复，仍有 6 处记录坐标相同。',12,M)
    cols=[47,384,532,705,881,1021,1166,1338,1530]
    row(484,cols,['子集','方法','AP','AP50','AP75','虚警','漏警','缺失 %','外溢 %'],True)
    for i,area in enumerate(['全部','GF-3','TerraSAR-X']):
        for j,k in enumerate(['ours','cat4']):
            t=data['scene']['results'][k]
            u=t if i==0 else dict(metrics=t['subgroups'][area])
            row(527+(2*i+j)*43,cols,[area,L[k],*[m(u,q,1 if q in ('FP','FN') else 2) for q in ('AP','AP50','AP75','FP','FN','omission','spill')]],em=j==0)
    txt(36,816,'检测与分割的误差口径',16,C,True)
    note(870,'告警统计','分数至少 0.30，掩膜 IoU 至少 0.50，逐实例一对一匹配。模型置信度的标定不同，另列按每图虚警预算计算的检出率。')
    note(919,'轮廓统计','缺失率以真值前景为分母，外溢率以预测前景为分母。按图合并前景后跨图累加，包含整船漏检及误检的影响。')
    note(968,'大目标限制','隔离测试集没有 COCO 大目标，公开名单仅有两艘。空缺指标保持缺项，不将其填成零。')
    note(1017,'适用范围','该实验排除了同次采集的直接重合。相同或邻近港口、同海区和相似观测条件仍可能出现。')
    note(1066,'方向','配对差值按隔离后减共享景计算，三次同方向表示三组种子差值同号，不能代替置信区间。')
    end(pdf)
def p3(pdf,data):
    page('训练预算、视图与告警代价','速度为完整测试名单的逐张实测值   /   时间预算按每次训练的墙钟时间匹配   /   不同运行时段的显卡负载有变化','03')
    cols=[47,405,570,711,872,1020,1165,1358,1533]
    row(145,cols,['数据集','方法','参数 M','训练次数','AP','AR100','检出率¹','缺失 %','FPS²'],True)
    j=0
    for d in ('ssdd','rsdd','scene'):
        for k in ('ours','cat4','cat','maskrcnn4','maskrcnn'):
            z=data[d]['results'][k]
            row(184+j*39,cols,[N[d],L[k],text(z['params']/1e6),z['n'],m(z,'AP'),m(z,'AR100'),text(z['metrics']['froc']['0.1']['mean']),m(z,'omission'),text(median(z['fps']))],em=k=='ours',h=39);j+=1
    txt(36,782,'1   检出率取每图虚警不超过 0.10 时的测试曲线最高值。   2   FPS 取各次测试吞吐量中位数，受桌面负载影响，不用于速度排名。',11,M)
    note(848,'外部对照','CAT 使用作者公开的 HRSID 增强权重，三次重训。标准 Mask R-CNN 使用本地历史 HRSID 权重，仅比第一组。')
    note(897,'视图','×1 为原方向，×4 为四次直角旋转。CAT 与标准 Mask R-CNN 将每视图掩膜还原后做掩膜去重。两种视图复用同一次训练。')
    note(946,'推理设置','原图居中补至 800。CAT 由框架末端补至 832。计时包含模型与恢复掩膜，排除文件读写。不同模型的内部后处理存在差别。')
    note(995,'预算说明','按每次末步与第一步的用时差除以间隔数，再乘更新步数。本项目对检测和掩膜分别计算并求和。详细预算和更新次数见数据表。')
    note(1044,'对比限制','按相同时间训练可比较当前设备上的训练产出。不能将差异单独归因于结构，或推断各方法充分训练后的排序。')
    end(pdf)
def write(out,data):
    with (out/'metrics.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        klist=['AP','AP50','AP75','APs','APm','APl','AR100','FP','FN','recall','omission','spill','fgIoU']
        w.writerow(['测试协议','模型','场景','序号',*klist,'Pd@0.10','Pd@0.25','Pd@0.50','FPS','优化秒数'])
        for d,x in data.items():
            for n,o in x['results'].items():
                for sub,part in dict(全体=o['metrics'],**o['subgroups']).items():
                    for j in range(o['n']):
                        w.writerow([N[d],L[n],sub,j+1,*[part[k]['values'][j] if part[k] else '' for k in klist],
                            *[part['froc'][k]['values'][j] for k in ('0.1','0.25','0.5')],
                            *[o[k][j] if o[k] and sub=='全体' and d!='common' else '' for k in ('fps','training_seconds')]])
    with (out/'budgets.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['训练组','序号','我方检测步数','我方分割步数','我方检测批量','我方掩膜批量','我方秒数','外部方法','外部步数','外部批量','外部图次','外部秒数','时间比','我方AP','外部四视图AP','外部单视图AP'])
        for d in ('ssdd','rsdd','scene'):
            for i in range(3):
                t=read(HERE/'results'/('ours_'+d+'_'+str(i)+'.json'))
                a=t['run']['train']
                for model in (['cat','maskrcnn'] if i==0 else ['cat']):
                    z=read(HERE/'results'/(model+'_'+d+'_'+str(i)+'.json'))
                    b=z['training'];c=z['budget']
                    w.writerow([N[d],i+1,*[a[h][k] for k in ['steps','batch'] for h in ['det','mask']],c['target'],model,
                       b['steps'],b['batch'],b['samples'],c['actual'],c['fraction'],t['metrics']['AP'],z['views'][model+'4']['metrics']['AP'],z['views'][model]['metrics']['AP']])
    with PdfPages(out/'summary.pdf') as pdf:
        p1(pdf,data);p2(pdf,data);p3(pdf,data)
    doc=fitz.open()
    for name in ('summary','ssdd','rsdd','scene'):
        with fitz.open(str(out/(name+'.pdf'))) as part:doc.insert_pdf(part)
    assert doc.page_count==6
    doc.set_toc([[1,name,i+1] for i,name in enumerate(['三种子重训','整景留出','预算与告警','PSeg-SSDD','RSDD 作者划分','RSDD 整景隔离'])])
    doc.save(str(out/'SAR_repeat.pdf'),garbage=3,deflate=True)
    doc.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    write(p.parse_args().out,load())
