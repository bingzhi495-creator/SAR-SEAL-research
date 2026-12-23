"""Static data extraction for the pinned GCBANet HRSID archive only.

The result is a positional MMDetection export. It contains no filenames.
Use the unshuffled test2017.json image order, and check against Table 2.
No pickle.load, imports of archive modules or callbacks from the input.
"""
from collections import Counter
import argparse
from pathlib import Path
import json,pickletools,sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from dfss_score import GT,ROSTER,digest,read,score
import importlib.metadata
sys.path.insert(0,str(HERE.parent/'rfdetr_prompt_20261222'))
from evaluate import check_rle

ARCHIVE='ab636af536e6fb87d6aea4362dd068b96a062b253207d190252c53e3d125a269'
GCBAPKL='f3aea400dcc9015cfb480f1de9832e28601ca1c0409a44063888704afaba283b'
CODE='https://github.com/TianwenZhang0825/GCBANet'
PAPER='https://www.mdpi.com/2072-4292/14/9/2165#table_body_display_remotesensing-14-02165-t002'
TABLE=dict(AP=57.3,AP50=88.6,AP75=68.9,APs=57.0,APm=64.3,APl=25.9)
SYMBOLS=['numpy.core.multiarray _reconstruct','numpy ndarray','_codecs encode','numpy dtype']

def parse(blob):
    stack,memo,marks=[],{},[]
    for op,v,pos in pickletools.genops(blob):
        k=op.name
        if k=='PROTO':
            assert pos==0 and v==2
        elif k=='EMPTY_LIST':stack.append([])
        elif k=='EMPTY_DICT':stack.append({})
        elif k=='MARK':marks.append(len(stack))
        elif k in ('BINPUT','LONG_BINPUT'):
            assert v not in memo
            memo[v]=stack[-1]
        elif k=='BINGET':stack.append(memo[v])
        elif k in ('BINUNICODE','BININT1','BININT2','BININT','NONE'):stack.append(v)
        elif k in ('NEWFALSE','NEWTRUE'):stack.append(k=='NEWTRUE')
        elif k in ('TUPLE1','TUPLE2','TUPLE3'):
            n=int(k[-1])
            vals=tuple(stack[-n:])
            del stack[-n:]
            stack.append(vals)
        elif k=='APPEND':
            val=stack.pop()
            stack[-1].append(val)
        elif k in ('TUPLE','SETITEMS','APPENDS'):
            n=marks.pop()
            vals=stack[n:]
            del stack[n:]
            if k=='TUPLE':stack.append(tuple(vals))
            elif k=='APPENDS':stack[-1].extend(vals)
            else:
                assert len(vals)==4 and set(vals[::2])=={'size','counts'}
                stack[-1].update(zip(vals[::2],vals[1::2]))
        elif k=='GLOBAL':
            assert v in SYMBOLS
            stack.append(SYMBOLS.index(v))
        elif k=='REDUCE':
            args,ref=stack.pop(),stack.pop()
            if ref==2:
                assert len(args)==2 and args[1]=='latin1'
                stack.append(args[0].encode('latin1'))
            elif ref==0:
                assert args==(1,(0,),b'b')
                stack.append('array')
            elif ref==3:
                assert args==('f4',False,True)
                stack.append('f4')
            else:raise ValueError('unexpected data')
        elif k=='BUILD':
            state=stack.pop()
            if stack[-1]=='f4':assert state==(3,'<',None,None,None,-1,-1,0)
            else:
                assert stack.pop()=='array'
                version,shape,dtype,order,raw=state
                assert (version,dtype,order)==(1,'f4',False)
                assert 0<=shape[0]<=100 and shape[1:]==(5,) and len(raw)==20*shape[0]
                stack.append(np.frombuffer(raw,'<f4').reshape(shape))
        elif k=='STOP':
            assert len(stack)==1 and not marks and pos+1==len(blob)
            return stack[0]
        else:raise ValueError('unexpected opcode')
    raise ValueError('unterminated')

def extract(a):
    assert __debug__ and digest(a.archive)==ARCHIVE and digest(a.pkl)==GCBAPKL and digest(a.gt)==GT
    src=parse(a.pkl.read_bytes())
    ids=[im['id'] for im in read(a.gt)['images']]
    assert ids==list(range(1962)) and len(src)==len(ids)
    rows=[]
    for iid,(boxes,masks) in zip(ids,src):
        assert len(boxes)==len(masks)==1 and len(boxes[0])==len(masks[0])
        assert np.isfinite(boxes[0]).all() and np.all(np.diff(boxes[0][:,4])<=0)
        for bbox,m in zip(boxes[0],masks[0]):
            assert 0.<=bbox[4]<=1. and m['size']==[800,800]
            rle=m['counts'].decode('ascii')
            check_rle(rle)
            rows.append(dict(image_id=iid,category_id=1,score=float(bbox[4]),
                             segmentation=dict(size=m['size'],counts=rle)))
    freq=Counter(q['image_id'] for q in rows)
    assert len(rows)==9371
    output=a.folder/'gcba.json'
    raw=json.dumps(rows,allow_nan=False,separators=(',',':')).encode()
    if output.exists():assert output.read_bytes()==raw
    else:
        with output.open('xb') as f:f.write(raw)
    meta=dict(pred_sha256=digest(output),detections=len(rows),empty_images=1962-len(freq),
              max_detections=max(freq.values()))
    print(meta,flush=True)
    rec=score(a.gt,a.folder,'gcba',meta)
    print(rec['metrics'],flush=True)
    rec['reported']=TABLE
    rec['one_decimal_agreement']={k:round(rec['metrics'][k],1)==v for k,v in TABLE.items()}
    assert digest(a.pkl)==GCBAPKL
    out=dict(source=CODE,paper=PAPER,archive_sha256=ARCHIVE,pickle_sha256=GCBAPKL,images=1962,
             gt_sha256=GT,roster=ROSTER,annotations=5922,script_sha256=digest(Path(__file__)),
             scorer=digest(HERE/'dfss_score.py'),pycocotools=importlib.metadata.version('pycocotools'),
             metric='COCO segm maxDets=100 with original annotation IDs. AP and AR percent. Fixed-score metrics retain annotation zero, report ratios.',
             systems=dict(gcba=rec),
             scope='Official positional archive. MMDetection list order mapped to official JPG test2017.json (IDs 0..1961). Filenames, checkpoint and training provenance are not embedded. No retraining or local model execution.')
    with a.output.open('x',encoding='utf8') as f:json.dump(out,f,indent=2,allow_nan=False)
    print('VERIFIED',digest(a.output),flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for k in ('folder','gt','archive','pkl','output'):cli.add_argument('--'+k,type=Path,required=True)
    extract(cli.parse_args())
