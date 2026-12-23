"""Additional matched-training-size analysis, using the exact same 166 images."""
from pathlib import Path
import sys,argparse,csv
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from tables import layout,read,page,row,txt,note,box,end,ms,m,text,C,M,T,BG,R,PdfPages,fitz
def build(out):
    result=read(HERE/'results/size_matched.json')
    size=read(HERE/'results/split_equal.json')
    assert size['common_train_images']==1644 and result['images']==166 and result['groups']==25
    data=result['results'];p=result['contrasts']
    labels={'rsdd':'原公开名单','equal':'同景 · 数量配平','scene':'隔离 · 数量配平'}
    controls=[('scene_minus_rsdd','隔离组减原公开组'),('equal_minus_rsdd','同景等量组减原公开组'),('scene_minus_equal','隔离组减同景等量组')]
    with (out/'size_matched.csv').open('x',encoding='utf-8-sig',newline='') as table:
        w=csv.writer(table)
        keys=['AP','AP50','AP75','APs','APm','APl','TP','FP','FN','recall','omission','spill','fgIoU']
        w.writerow(['训练组','训练图','训练船只','训练景','同景数','测试子集','序号',*keys])
        for k in labels:
            entry=data[k]
            for sub,part in dict(全体=entry['metrics'],**entry['subgroups']).items():
                for i in range(3):
                    w.writerow([labels[k],2736 if k=='rsdd' else 2121,3066 if k=='rsdd' else 2360,
                                87 if k=='scene' else 112,0 if k=='scene' else 25,sub,i+1,
                                *[part[j]['values'][i] if part[j] else '' for j in keys]])
    with PdfPages(out/'size_matched.pdf') as pdf:
        page('补充对照   /   排除训练图和船只数量不同的影响','本项目   /   每组独立训练三次   /   仅在共同的 166 张测试图上计分   /   25 个采集景、193 艘舰船','补充')
        txt(36,134,'三种训练划分的 Mask AP',16,C,True)
        cols=[48,371,536,710,905,1072,1232,1525]
        row(183,cols,['训练组','训练图','船只','与测试共享景','第 1 次','第 2 次','第 3 次','均值 ± 样本 SD'],True)
        for i,k in enumerate(labels):
            row(226+i*43,cols,[labels[k],'2736' if i==0 else '2121','3066' if i==0 else '2360','0' if i==2 else '25',
                *[text(z,3) for z in data[k]['metrics']['AP']['values']],ms(data[k])],em=i==2)
        txt(36,378,'相同测试图上的平均 AP 差值',16,C,True)
        txt(1548,378,'横线为按采集景重采样的 95% 区间，圆点为均值',11,M,False,'right')
        def xval(z):return 432+365*(z+2.)
        for pos in (-2,-1.5,-1,-.5,0,.5):
            x=xval(pos)
            box(x,440,1.5 if pos==0 else .8,245,C if pos==0 else '#d7e3ea')
            txt(x,717,('%+.1f'%pos) if pos else '0',11,M,False,'center')
        for i,(key,name) in enumerate(controls):
            v=p[key]
            lo,hi=v['interval95']
            val=v['difference']['mean']
            y=482+i*80
            txt(48,y,name,13,C,True)
            txt(393,y,'%+.3f'%val,13,T,True,'right')
            box(xval(lo),y-1.8,xval(hi)-xval(lo),3.6,T)
            for z in [lo,hi]:
                box(xval(z)-1,y-8,2,16,T)
                txt(xval(z),y-23,'%+.2f'%z,10,M,False,'center')
            layout.ax.plot([xval(val)],[y],marker='o',markersize=10,color=T)
        txt(36,785,'同样规模下，隔离模型三次 AP 都较低，平均差距的区间仍包含零。',15,T,True)
        note(845,'配平方法','两组各有 2,121 张图、2,360 个实例。传感器、单图船只数、总标注面积分为 29 个非空组合，每一组合的样本数相同。')
        note(894,'训练构成','两组共用 1,644 张图，其余 477 张不同。同景等量组的训练集覆盖 112 个采集景，隔离组训练集只覆盖 87 景。')
        note(943,'判读限制','固定的等量子集无法控制全部场景多样性。训练数量、景的组成和共享程度不能完全分离，不能推断因果影响。')
        note(992,'时间顺序','看到第一组隔离结果后追加本项分析。配平仅使用训练元数据和训练标注，没有根据预测误差挑选图像。')
        note(1041,'预测约束','其余 615 张隔离测试图中有部分用于同景等量组训练。因此本页三组均限定在原测试名单内相同的 166 张图上评分。')
        note(1090,'区间','对 25 个采集景配对重采样 1,500 次，每次分别重算三个种子的 AP 后对差值取平均。区间未覆盖换景划分或重训的不确定性。')
        end(pdf)
def merge(out):
    doc=fitz.open()
    with fitz.open(str(out/'SAR_repeat.pdf')) as main,fitz.open(str(out/'size_matched.pdf')) as extra:
        assert main.page_count==6 and extra.page_count==1
        doc.insert_pdf(main,from_page=0,to_page=1)
        doc.insert_pdf(extra)
        doc.insert_pdf(main,from_page=2,to_page=5)
    doc.set_toc([[1,k,i+1] for i,k in enumerate(['三组随机种子','采集景隔离','等量对照','时间预算与告警','PSeg-SSDD','Instance-RSDD','采集景隔离图例'])])
    doc.save(str(out/'SAR_study.pdf'),garbage=3,deflate=True);doc.close()
    with fitz.open(str(out/'SAR_study.pdf')) as doc:
        assert len(doc.get_toc())==doc.page_count==7
        for i in range(7):
            with fitz.open(str(out/('size_matched.pdf' if i==2 else 'SAR_repeat.pdf'))) as src:
                p=i if i<2 else (0 if i==2 else i-1)
                assert doc[i].get_pixmap().samples==src[p].get_pixmap().samples
    print('Seven-page PDF checked')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True);p.add_argument('--merge',action='store_true')
    a=p.parse_args()
    (merge if a.merge else build)(a.out)
