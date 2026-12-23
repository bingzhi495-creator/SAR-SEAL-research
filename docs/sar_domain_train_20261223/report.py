"""Build the local reader's PDF and table with two aggregate and two example pages."""
import sys,os,csv,json,argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_pdf import PdfPages
import fitz
ROOT=Path(__file__).resolve().parent
def get(name):
    return json.loads((ROOT/'results'/(name+'.json')).read_bytes())
names={'ssdd':'PSeg-SSDD','rsdd':'Instance-RSDD'}
label={'source':'仅 HRSID 权重','det':'仅微调检测器','mask':'仅微调分割器','both':'两者分别微调','both_mono':'微调后多尺度','cat':'CAT 增强 · HRSID','contour':'HRSID + 校正'}
C='#14354a';M='#466376';T='#007968';R='#af4326';B='#54738a';line='#d6e4e7';BG='#e8f5f2'
fonts=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'
reg=fm.FontProperties(fname=str(fonts/'msyh.ttc'))
bold=fm.FontProperties(fname=str(fonts/'msyhbd.ttc'))
matplotlib.rcParams.update({'pdf.fonttype':42,'axes.unicode_minus':False})
def page(title,sub,num):
    global f,ax
    f=plt.figure(figsize=(15.9,11.9),dpi=100)
    ax=f.add_axes([0,0,1,1],xlim=(0,1590),ylim=(1190,0))
    ax.axis('off')
    box(34,24,7,50,T)
    txt(56,35,title,22,C,True)
    txt(56,66,sub,11,M)
    txt(1552,45,'SAR    /    '+num,13,T,True,'right')
    box(34,89,1520,1,line)
def txt(x,y,msg,size=12,col=C,b=False,align='left'):
    ax.text(x,y,str(msg),fontsize=size,color=col,ha=align,va='center',fontproperties=bold if b else reg)
def box(x,y,w,h,c):
    ax.add_patch(Rectangle((x,y),w,h,facecolor=c,edgecolor='none'))
def row(y,cols,vals,header=False,em=False,h=43,size=12):
    if header or em:box(34,y-h/2,1520,h,'#eff4f7' if header else BG)
    for j,(x,s) in enumerate(zip(cols,vals)):
        txt(x,y,s,size,T if em else (M if header else C),em or header,'left' if j==0 else 'right')
    box(34,y+h/2,1520,1,line)
def note(y,title,s):
    txt(38,y,title,11,T,True);txt(204,y,s,11,M)
def tabledata():
    out={}
    for d in names:
        r=get('test_'+d+'_multi')
        v=get('val_'+d+'_multi')
        assert r['systems']['both']['metrics']==get('test_'+d)['systems']['both']['metrics']
        out[d]=(r,v,get('cohort_'+d)['tables']['all'])
    return out
def first(pdf,db):
    page('同一套网络在两个 SAR 舰船数据集上分别训练','从相同 HRSID 权重出发   /   检测器和掩膜网络分别更新全部可训练层   /   测试集主对照固定原尺度与打分规则','01')
    for n,(d,(r,v,h)) in enumerate(db.items()):
        x=36+n*772
        a,b=r['systems']['source'],r['systems']['both']
        delta=b['paired']['source']
        txt(x,135,names[d],18,C,True)
        txt(x+720,136,'Mask AP   +%.2f 点'%delta['delta'],17,T,True,'right')
        for j,(val,k,col) in enumerate([(a,'仅 HRSID 权重',B),(b,'目标域微调',T)]):
            y=196+57*j
            txt(x,y,k,12,M)
            number=val['metrics']['AP']
            box(x+158,y-14,466,28,'#f0f4f6')
            box(x+158,y-14,466*number/100,28,col)
            txt(x+710,y,'%.2f'%number,16,col,True,'right')
        txt(x,309,'测试图 %d 张，舰船 %d 艘。AP 增量 95%% 区间为 [%.2f, %.2f] 点。'%(b['metrics']['images'],b['metrics']['instances'],delta['low'],delta['high']),11,M)
    txt(36,372,'实例分割与告警表现',16,C,True)
    txt(1550,372,'分数 ≥ 0.30    /    掩膜 IoU ≥ 0.50    /    缺失和外溢按全图前景并集计算',11,M,False,'right')
    cols=[48,423,553,682,807,937,1064,1185,1314,1420,1533]
    row(422,cols,['数据集','权重','AP50','AP75','召回 %','虚警','漏警','缺失 %','外溢 %','IoU %','FPS'],True)
    j=0
    for d,(r,v,h) in db.items():
        for key in ['source','both']:
            m=r['systems'][key]['metrics']
            row(465+j*43,cols,[names[d],label[key],*['%.2f'%m[z] for z in ('AP50','AP75','recall')],m['FP'],m['FN'],
                *['%.2f'%m[z] for z in ('omission','spill','fgIoU')],'%.2f'%r['inputs']['both']['fps'] if key=='both' else '—'],em=key=='both')
            j+=1
    txt(36,674,'在前后均检出的船只上复核轮廓',16,C,True)
    cols=[48,360,503,637,947,1233,1527]
    row(725,cols,['数据集','共同检出','新增检出','新增漏警','像素缺失 %','像素外溢 %','逐船平均 IoU %'],True)
    for n,(d,(r,v,h)) in enumerate(db.items()):
        row(768+43*n,cols,[names[d],h['shared'],h['recovered'],h['lost'],*['%.2f  →  %.2f'%(h['source'][k],h['fit'][k]) for k in ['missing','spill','mean_iou']]])
    txt(36,884,'如何解读',16,C,True)
    note(934,'轮廓差异','SSDD 的缺失下降，同时外溢增加。RSDD 的外溢下降，同时缺失增加。共同检出子集不含新检出或仍未检出的船。')
    note(981,'实验口径','单路 50.83 M，800 × 800 居中补边。RTX 3090 Ti，batch 1，计入变换与后处理，排除磁盘读取、JPEG 解码和结果写盘。')
    note(1028,'不确定性','固定预测配对重采样 1,500 次。SSDD 按图像，RSDD 按采集组。区间未覆盖训练随机性和开发过程中的选择。')
    note(1075,'适用范围','两套数据各训练一次。RSDD 训练和测试共享 112 个采集组，测试图已用于早期迁移评估。结果只支持本次划分和训练配方。')
    note(1122,'数据说明','所有 AP 按 COCO 实例掩膜规则以百分制报告。两域独立更新权重，边界修正与候选评分保留 HRSID 参数。')
    pdf.savefig(f);plt.close(f)
def second(pdf,db):
    page('分支消融、推理速度与主要误差','训练预算按数据量设置   /   检测与分割分开训练后组装   /   各域验证集和测试集独立统计','02')
    txt(36,132,'验证集分支消融',16,C,True)
    cols=[48,362,606,831,1054,1291,1531]
    row(181,cols,['数据集','训练 / 验证图','检测 / 掩膜步数','原始 AP','仅训检测 AP','仅训分割 AP','两者都训 AP'],True)
    for n,(d,(r,v,h)) in enumerate(db.items()):
        meta=get('split_'+d)['splits']
        row(224+n*43,cols,[names[d],'%d / %d'%(meta['train']['images'],meta['val']['images']),
            '%d / %d'%(get('fit_'+d+'_det')['steps'],get('fit_'+d+'_mask')['steps']),
            *['%.2f'%v['systems'][k]['metrics']['AP'] for k in ('source','det','mask','both')]])
    txt(36,339,'相同微调权重的测试结果',16,C,True)
    txt(1550,339,'多尺度同时调整候选、轮廓处理和打分规则，参数量保持 50.83 M',11,M,False,'right')
    cols=[48,391,548,697,857,1004,1132,1244,1380,1528]
    row(385,cols,['数据集','推理方式','AP','小目标','中目标','大目标','虚警','漏警','FPS','P95 毫秒'],True)
    j=0
    for d,(r,v,h) in db.items():
        for key in ['both','both_mono']:
            m=r['systems'][key]['metrics'];t=r['inputs'][key]
            row(428+43*j,cols,[names[d],'原尺度' if key=='both' else '多尺度',*['%.2f'%m[z] for z in ('AP','APs','APm','APl')],
                m['FP'],m['FN'],'%.2f'%t['fps'],'%.1f'%t['p95_ms']],em=key=='both');j+=1
    txt(36,628,'原尺度微调后的分场景表现',16,C,True)
    cols=[48,350,495,643,773,914,1047,1168,1280,1412,1531]
    row(677,cols,['数据集','场景 / 传感器','图像','船只','AP','AP50','AP75','虚警','漏警','缺失 %','外溢 %'],True)
    j=0
    for d,(r,v,h) in db.items():
        for key,m in r['systems']['both']['subgroups'].items():
            row(720+43*j,cols,[names[d],{'inshore':'近岸','offshore':'离岸'}.get(key,key),m['images'],m['instances'],
                *['%.2f'%m[z] for z in ('AP','AP50','AP75')],m['FP'],m['FN'],'%.2f'%m['omission'],'%.2f'%m['spill']]);j+=1
    note(939,'SSDD','近岸 46 张图占全体 19.8%，贡献 28 / 39 次漏警。验证集 F1 选择 0.21 后，测试漏警减至 25，虚警增至 55，AP 不变。')
    note(986,'RSDD','TerraSAR-X 占 157 / 740 张图，贡献 29 / 33 次漏警。应优先检查该子集的困难背景与轮廓缺失。')
    note(1033,'大目标限制','两套测试集各仅有 2 艘 COCO 大目标。单艘预测就可能显著改变该列的数值，不能判断大船优势。')
    note(1080,'训练解释','消融基于验证集的相同图像，两分支各自有收益。交互效应的配对区间均覆盖零，未确认额外的协同效应。')
    note(1127,'图例说明','后两页选取同图对比。CAT 仅使用 HRSID 权重，未在两个新域重训。样例用于定位错误，无法据此给外部方法排名。')
    pdf.savefig(f);plt.close(f)
def main(out):
    db=tabledata()
    with (out/'metrics.csv').open('x',encoding='utf-8-sig',newline='') as fp:
        w=csv.writer(fp)
        keys=['images','instances','AP','AP50','AP75','APs','APm','APl','AR100','TP','FP','FN','recall','false_per_image','omission','spill','fgIoU']
        w.writerow(['数据集','划分','方法','场景',*keys,'FPS','P95_ms'])
        for d,(r,v,h) in db.items():
            for phase,block in [('test',r),('val',v)]:
                for k,a in block['systems'].items():
                    speed=block['inputs'].get(k,{}) if phase=='test' else {}
                    for group,m in dict(all=a['metrics'],**a['subgroups']).items():
                        w.writerow([names[d],phase,label.get(k,k),group,*[m[z] for z in keys],
                           *[speed.get(z,'') if group=='all' else '' for z in ['fps','p95_ms']]])
    with PdfPages(out/'aggregate.pdf') as pdf:
        first(pdf,db);second(pdf,db)
    doc=fitz.open()
    for item in ('aggregate','ssdd','rsdd'):
        with fitz.open(str(out/(item+'.pdf'))) as part:doc.insert_pdf(part)
    doc.set_toc([[1,k,j+1] for j,k in enumerate(['两域训练结果','消融和误差','PSeg-SSDD','Instance-RSDD'])])
    assert doc.page_count==4
    doc.save(str(out/'SAR_training.pdf'),garbage=3,deflate=True)
    doc.close()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    main(p.parse_args().out)
