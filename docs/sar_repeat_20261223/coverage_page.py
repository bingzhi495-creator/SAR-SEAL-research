"""Add a local sampling audit and one-pass sensitivity analysis to the report."""
from pathlib import Path
import argparse,csv,sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from tables import page,row,txt,note,end,read,text,C,T,M,N,PdfPages,fitz
def appendix(out):
    cv=read(HERE/'results/coverage.json')
    timed=cv['timed']
    assert len(timed)==12
    data=[]
    with (out/'budgets.csv').open(encoding='utf-8-sig') as f:
        for r in list(csv.reader(f))[1:]:
            d=next(k for k,v in N.items() if v==r[0])
            i=int(r[1])-1
            key=r[7]+'_'+d+('_r'+str(i) if i else '')
            a=timed[key]
            assert a['steps']==int(r[8]) and a['samples']==int(r[10]) and abs(a['equivalent_seconds']-float(r[11]))<1e-9
            assert a['trace_verified'] and a['seed']==9201+101*i
            data.append((r[0],r[1],'按时间',a,float(r[13]),float(r[15]),float(r[14])))
    ep=cv['epoch']
    assert len(data)==12 and ep['trace_verified'] and ep['seen']==ep['eligible']==2121
    s=cv['scores']
    ref=next(r[4] for r in data if r[0]==N['scene'] and r[1]=='1')
    data.append((N['scene'],'1','完整遍历',ep,ref,s['cat']['metrics']['AP'],s['cat4']['metrics']['AP']))
    assert abs(ref-data[-1][6]-cv['contrasts']['cat4']['ours0_minus_epoch']['delta'])<1e-6
    cols=[46,266,383,512,628,791,948,1073,1211,1374,1532]
    fields=['训练组','模型','序号','时间 / 秒','步数','累计图次','见过 / 可用','覆盖率','单视图 AP','四视图 AP','本项目 AP']
    rows=[]
    with (out/'coverage.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['训练组','模型','序号','方式','种子','时间秒','步数','累计图次','训练图去重数','可用数','覆盖率%','单视图AP','四视图AP','本项目四视图AP'])
        for name,i,mode,a,our,one,four in data:
            cat=a['model']=='cat'
            w.writerow([name,a['model'],i,mode,a['seed'],a['equivalent_seconds'],a['steps'],a['samples'],a['seen'],a['eligible'],a['seen_pct'],one,four,our])
            rows.append([name,'CAT' if cat else 'MRCNN',i if mode=='按时间' else '1 补充',
                text(a['equivalent_seconds'],1),a['steps'],a['samples'],'%d / %d'%(a['seen'],a['eligible']),
                text(a['seen_pct'],1)+'%',text(one),text(four),text(our)])
    with PdfPages(out/'coverage.pdf') as pdf:
        page('训练样本覆盖与完整遍历对照','前 12 行按时间匹配   /   末行另行训练   /   MRCNN 为标准 Mask R-CNN   /   本项目均为同组四视图 AP','补充')
        row(139,cols,fields,True,h=39,size=11)
        for j,z in enumerate(rows):
            row(178+j*39,cols,z,em=j==12,h=39,size=11)
        txt(36,712,'RSDD 按景隔离   /   首组种子 9201，固定 781 张测试图',16,C,True)
        txt(1548,712,'按 25 景配对重采样 1,500 次',11,M,False,'right')
        x=[49,794,1042,1286,1530]
        row(762,x,['四视图比较','AP 差值','95% 下限','95% 上限','区间含零'],True)
        for j,(k,label) in enumerate([('epoch_minus_timed0','CAT 完整遍历减去 CAT 等时训练'),('ours0_minus_epoch','本项目首组减去 CAT 完整遍历')]):
            y=cv['contrasts']['cat4'][k];lo,hi=y['interval95']
            row(805+43*j,x,[label,'%+.3f'%y['delta'],'%+.3f'%lo,'%+.3f'%hi,'是' if lo<=0<=hi else '否'],em=j==1)
        note(921,'复核规则','按训练种子重放每批的图像和翻转次序，并与训练摘要核对。图次包含重复抽取，覆盖率按训练期间见过的不同图像数计算。')
        note(970,'追加原因','9 次 CAT 等时训练有 5 次未遍历全部样本。隔离组 3 次均未遍历，因此另从 HRSID 权重训练首组 1,061 步，末批重复 1 张。')
        note(1019,'判读范围','追加结果只用 1 个种子。总时间、学习率进度与样本覆盖同时变化，无法单独估计其中一个因素的效应，也未检验充分收敛。')
        note(1068,'时间口径','均为扣除首步后按步数折算的优化时间。本项目用 BF16 混合精度，外部对照用 FP32。两套训练实现对桌面负载变化的敏感性不同。')
        note(1117,'统计范围','差值以未舍入值计算。区间只描述固定权重的测试抽样波动。最后一行未纳入主表的三次等时均值。')
        end(pdf)
    doc=fitz.open()
    with fitz.open(str(out/'SAR_study.pdf')) as base,fitz.open(str(out/'coverage.pdf')) as extra:
        assert base.page_count==7 and extra.page_count==1
        doc.insert_pdf(base);doc.insert_pdf(extra)
        doc.set_toc(base.get_toc()+[[1,'训练样本覆盖与完整遍历',8]])
        doc.set_metadata({'title':'SAR 舰船实例分割 | 复训与采集景隔离'})
        doc.save(str(out/'SAR_validation.pdf'),garbage=3,deflate=True);doc.close()
        with fitz.open(str(out/'SAR_validation.pdf')) as final:
            assert len(final.get_toc())==final.page_count==8
            for i in range(8):
                src=base[i] if i<7 else extra[0]
                assert final[i].get_pixmap().samples==src.get_pixmap().samples
    print('Eight report pages and thirteen training records checked')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    appendix(p.parse_args().out)
