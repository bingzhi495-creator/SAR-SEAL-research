"""Large ship evidence from independent resolutions. No image labels required."""
import sys
from pathlib import Path
import math
from pycocotools import mask as mu
HERE=Path(__file__).resolve().parent
H=HERE.parent/'sar_hull_20261224'
sys.path[:0]=[str(HERE),str(H)]
import fusion as original
assert Path(original.__file__).resolve()==H/'fusion.py'

MODES=('ref','quality','blend','low','extra','agree','stable','joint')
def needs_low(mode):return mode not in ('ref','quality','blend')

def merge(iid,base,old,low,mode):
    assert mode in MODES
    if mode=='ref':return original.combine(iid,base,old,1,0)
    if mode=='low':return original.combine(iid,base,low,1,0)
    if mode=='extra':return original.combine(iid,base,old+low,1,0)
    items=[]
    for group,boxes in enumerate([old,low] if needs_low(mode) else [old]):
        for b in boxes:
            r=original.combine(iid,[],[b],1,0)
            if not r:continue
            quality=b['presence']*b['certainty']**2*b['quality']
            items.append((group,b,r[0],quality))
    fresh=[]
    for idx,(group,b,r,q) in enumerate(items):
        mask=r['segmentation']
        other=[z['segmentation'] for g,_,z,_ in items if group!=g]
        support=0. if not other else float(mu.iou([mask],other,[0]*len(other)).max())
        s=r['score']
        if mode=='quality':s=q
        if mode=='blend':s=math.sqrt(s*q)
        if mode=='agree':s=s*(.72+.56*support)
        if mode=='stable':s=max(s,math.sqrt(s*q))*(.68+.64*support)
        if mode=='joint':s=(.35*s+.65*q)*(.60+.8*support)
        fresh.append((dict(r,score=min(.999,s)),b['levels'][0],True))
    if not fresh:return base
    kept=[];extra=[];alternates=[]
    for r,alt,added in sorted([(v,None,False) for v in base]+fresh,key=lambda t:-t[0]['score']):
        m=r['segmentation']
        check=[v['segmentation'] for v in kept] if added else extra
        if check and mu.iou([m],check,[0]*len(check)).max()>.60:continue
        kept.append(r)
        if added:
            extra.append(m)
            if alt and alt['counts']!=m['counts']:
                alternates.append(dict(r,score=r['score']*.07,segmentation=alt))
    return sorted(kept+alternates,key=lambda t:-t['score'])[:100]

def finish(rows,gray,config):
    if config.get('shore'):
        import shore
        rows=shore.adjust(rows,gray,config['shore'])
    if config.get('complete'):
        import complete
        rows=complete.adjust(rows,gray,config['complete'])
    return rows
