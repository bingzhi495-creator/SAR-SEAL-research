"""Check the compiled paper, source and figure provenance, and extract its 14 tables."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from io import StringIO
import argparse,csv,re,json,hashlib
import fitz

def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
def read(x):return json.loads(x.read_bytes())
def cell(s):
    s=re.sub(r'\\cite\{[^}]+\}','',s.strip())
    for k,v in [(r'\pm',' ± '),(r'\%','%'),(r'\times','×'),(r'10^{-4}','10⁻⁴'),
                (r'^{\ddagger}','‡'),('^{*}','*'),('$_{50}$','50'),('$_{75}$','75'),
                (r'\,',' '),('$',''),('--','–')]:
        s=s.replace(k,v)
    assert '\\' not in s and '{' not in s and '}' not in s,repr(s)
    return s.strip()
def main(p,work,out):
    doc=fitz.open(work/'main.pdf')
    log=(work/'main.log').read_text(encoding='utf8',errors='replace')
    tex=lambda n:(p/(n+'.tex')).read_text(encoding='utf8')
    body='\n'.join(tex(n) for n in re.findall(r'\\input\{([^}]+)\}',tex('main')))+tex('overview')
    assert all(w not in log for w in ['Overfull','Missing character','undefined references','multiply defined','LaTeX Error','Rerun to get'])
    assert not re.search(r'\\(?:color|textcolor|rowcolor|cellcolor|columncolor|pagecolor)\b',body+tex('main'))
    labels=re.findall(r'\\label\{([^}]+)\}',body)
    assert len(set(labels))==len(labels)
    assert set(re.findall(r'\\(?:eqref|ref)\{([^}]+)\}',body))<=set(labels)
    citations=set(k for m in re.findall(r'\\cite\{([^}]+)\}',body) for k in m.split(','))
    assert citations==set(re.findall(r'\\bibitem\{(.*?)\}',tex('references')))
    figures=work/'figures'
    trace=read(figures/'figure_trace.json')
    extra=read(figures/'rsdd_trace.json')
    assert trace['source']==sha(p/'qualitative.py')==extra['drawing']
    assert extra['source']==sha(p/'rsdd_qual.py')
    panels={k:trace[k] for k in ['general','special','ssdd','ablate']}
    panels['rsdd']=extra
    for k,t in panels.items():
        assert sha(figures/('qual_'+k+'.png'))==t['png'] and len(t['images'])==4
    for name in re.findall(r'\\includegraphics\[[^]]+\]\{(.*?)\}',body):
        assert (work/name).is_file()
    # Bounds in points on the approved layout. Only embedded vector diagrams may contain non-black glyphs.
    limits={4:(216,415),6:(72,266),7:(72,265),8:(72,264),9:(72,264)}
    colored=set();raster=set()
    for i,page in enumerate(doc,1):
        assert '??' not in page.get_text()
        assert len(page.get_text())>150
        if page.get_images():raster.add(i)
        for b in page.get_text('dict',flags=0)['blocks']:
            for line in b.get('lines',[]):
                for span in line['spans']:
                    x,y,w,h=span['bbox']
                    assert 0<=x<w<page.rect.width and 0<=y<h<page.rect.height
                    if span['color']:
                        assert page.get_xobjects() and i in limits and limits[i][0]<=y<h<=limits[i][1],(i,span)
                        colored.add(i)
        if i not in limits:
            for path in page.get_drawings():
                for c in [path.get('color'),path.get('fill')]:
                    assert not c or max(c)==min(c) and max(c) in (0.,1.),(i,c)
    assert set(limits)==colored and raster==set(range(21,26))
    assert len(doc)==28
    tables=re.findall(r'\\begin\{table\}(.+?)\\end\{table\}',body,re.S)
    assert len(tables)==14
    assert body.count(r'\begin{figure}')==11
    eq=sorted(set(int(v) for page in doc[:20] for v in re.findall(r'^\((\d+)\)$',page.get_text(),re.M)))
    assert eq==list(range(1,32)),eq
    names=['数据划分','训练配置','HRSID同图复评','自下而上连通域','公开论文参照','SSDD专用网络','本域等时训练','大船分支移除','大船尺度与抑制','候选与边界','弱对比杂波与补全','共同测试集','推理速度','轻量卷积']
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    with ZipFile(out/'SAR_tables.zip','w',compression=ZIP_DEFLATED) as z:
        for i,t in enumerate(tables,1):
            data=[[cell(c) for c in l.strip()[:-2].split('&')] for l in t.splitlines() if '&' in l and l.strip().endswith('\\\\')]
            assert len({len(v) for v in data})==1
            fp=StringIO(newline='')
            csv.writer(fp).writerows(data)
            z.writestr('%02d_%s.csv'%(i,names[i-1]),fp.getvalue().encode('utf-8-sig'))
            rows.append(len(data)-1)
        z.writestr('说明.txt',('表号与中文稿一致。数值沿用排版精度，成对计数和均值加减标准差保留原列。'
                     '数据源、版本、训练条件、样本量与区间定义见相应表注及正文。').encode('utf-8-sig'))
    report=dict(pages=len(doc),tables=len(tables),rows=rows,figures=11,numbered_equations=len(eq),
        references=len(citations),color_text_inside_vector_diagrams_only=sorted(colored),case_figure_pages=sorted(raster),
        case_rows=sum(len(t['images']) for t in panels.values()),pdf_sha256=sha(work/'main.pdf'))
    (out/'verified.json').write_bytes((json.dumps(report,indent=2)+'\n').encode('utf-8'))
    print(report)
if __name__=='__main__':
    q=argparse.ArgumentParser()
    q.add_argument('--work',type=Path,required=True)
    q.add_argument('--out',type=Path,required=True)
    a=q.parse_args();main(Path(__file__).resolve().parent,a.work,a.out)
