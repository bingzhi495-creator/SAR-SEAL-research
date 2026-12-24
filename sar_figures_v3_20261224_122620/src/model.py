"""JSON schema and checks on the scientific graph, before placement."""
from pathlib import Path
from dataclasses import dataclass
import json, re
ROOT=Path(__file__).resolve().parents[1]
SPEC=ROOT/'spec'; OUT=ROOT/'out'; TMP=ROOT/'tmp'
for p in [TMP,OUT/'paper',OUT/'deck',OUT/'checks']: p.mkdir(parents=True,exist_ok=True)
def read(name):return json.loads((SPEC/(name+'.json')).read_text('utf8'))
def save(name,obj):(SPEC/(name+'.json')).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n','utf8')
STYLE=read('style'); INDEX=read('index'); FACTS=read('facts')
def norm(s):return ' '.join(s.split())
@dataclass
class Sheet:
    k: str
    def __post_init__(self):
        self.H=INDEX[self.k]['height']
        self.nodes=[];self.edges=[];self.groups=[]
    def xy(self,x,y):return [round(x/1.8,6),round(1000*y/self.H,6)]
    def n(self,id,x,y,w,h,label='',shape='op',role='rule',**kw):
        x,y=self.xy(x,y);w,h=self.xy(w,h)
        self.nodes.append(dict(id=id,x=x,y=y,w=w,h=h,label=label,shape=shape,role=role,**kw))
        return id
    def dot(self,id,x,y):return self.n(id,x,y,0,0,'','dot','data')
    def e(self,a,b,ports='EW',via=(),label='',at=None,style='data',**kw):
        row={'id':'e%02d'%(len(self.edges)+1),'from':a,'to':b,'from_port':ports[0],'to_port':ports[1],'style':style,'via':[self.xy(*p) for p in via],'label':label,**kw}
        if at is not None:row['label_at']=self.xy(*at)
        self.edges.append(row)
    def g(self,id,x0,y0,x1,y1,label='',**kw):
        self.groups.append(dict(id=id,label=label,bbox=self.xy(x0,y0)+self.xy(x1,y1),label_at=self.xy(x0+14,y0+22),**kw))
    def dump(self):
        labels=[norm(n[f]) for n in self.nodes+self.edges+self.groups for f in ('label','label2','repeat') if n.get(f)]
        labels.extend(c for n in self.nodes for c in n.get('cards',[]))
        obj=dict(figure=self.k,canvas=dict(width=1800,height=self.H,coord='relative_0_1000',print_width_mm=178,background='#FFFFFF'),groups=self.groups,nodes=self.nodes,edges=self.edges,repeat_brackets=[dict(node=n['id'],text=n['repeat']) for n in self.nodes if n.get('repeat')],asserts={},required_text=list(dict.fromkeys(labels)),forbidden_text=STYLE['forbidden_text']+(['dual2'] if self.k!='16' else []),narrow=False)
        save('fig'+self.k,obj)
        return obj
def describe(k):
    if k in ('01','02'):return read('fig'+k)
    from importlib import import_module
    module='mono_spec' if k=='03' else 'early_spec' if k<'05' else 'feature_spec' if k<'08' else 'field_spec' if k<'12' else 'late_spec'
    f=Sheet(k);getattr(import_module(module),'fig'+k)(f)
    return f.dump()
def params():
    m=FACTS['models']
    queries=sum(m['Q'+i] for i in '123')
    mono=m['D1']+m['M1']+queries+m['E'];delta=m['D2']+m['M2'];pair=mono+delta;large=m['DL']+m['ML']
    d=dict(mono=mono,pair=pair,large=large,speed=mono+large,extra=pair+large,delta=delta,queries=queries)
    assert d==FACTS['totals'] and list(d.values())==[50830736,120466249,50643385,101474121,171109634,69635513,122451]
    for i,r in enumerate(FACTS['runs']):assert r[-1]==f"{d['speed' if i<2 else 'extra']/1e6:.2f} M"
    return d
def validate(obj):
    k=obj['figure'];N={n['id']:n for n in obj['nodes']};E=obj['edges']
    for t in ['nodes','groups','edges']:assert len({a['id'] for a in obj[t]})==len(obj[t]),t
    for n in N.values():
        assert n.get('role','data') in STYLE,(k,n)
        assert n['shape']=='dot' or (n['w']>0 and n['h']>0)
    for e in E:
        assert e['from'] in N and e['to'] in N,e
        assert e['style'] in (['train','leader'] if k=='15' else ['data','line','leader','port']),e
        v=e.get('via',[])
        assert all(a==c or b==d for (a,b),(c,d) in zip(v,v[1:])),e
    if k not in ('01','02'):return
    speed=k=='01';A=obj['asserts']
    by=lambda s:{n for n in N if N[n]['shape']==s}
    assert by('detector')==set(A['detectors'])==({'D1','DL'} if speed else {'D1','D2','DL'})
    assert by('mask_net')==set(A['mask_nets'])==({'M1','ML'} if speed else {'M1','M2','ML'})
    assert by('small_net')=={'E'} and by('stack3')=={'Q'} and N['Q']['cards']==['Q₁','Q₂','Q₃']
    c=2 if speed else 3
    assert N['count']['label']==f'detectors {c} · mask nets {c} · queries 3 · boundary 1'
    assert A['param_total']==params()[obj['version']]==A['main']+A['large']
    assert by('image_tile')=={'I'}
    for t in by('resample'):
        tags=[e['from'] for e in E if e['to']==t and e['style']=='port']
        assert len(tags)==1 and tags[0] in by('port_tag') and N[tags[0]]['label']=='I'
    outs=lambda n:[e['to'] for e in E if e['from']==n]
    ins=lambda n:[e['from'] for e in E if e['to']==n]
    assert outs('p')==['rank'] and ins('E')==['crop_e'] and sorted(outs('J3'))==['crop_e','dec']
    assert not any('q' in e.get('label','') for e in E if e['to'] in ['crop_e','E'])
    assert sorted(ins('merge'))==['base','cat']
    assert {e['from'] for e in E if e['style']=='leader'}=={'Z1','Z2'}
    large={i for i,n in N.items() if 595<=n['y']<=790 and n['x']<=680}
    main={i for i,n in N.items() if 80<=n['y']<=500 and 85<=n['x']<=850}
    seen=set(main);todo=list(main)
    while todo:
        for i in outs(todo.pop()):
            if i not in seen:seen.add(i);todo.append(i)
    assert 'B' in main and seen.isdisjoint(large)
    if speed:assert outs('merge')==['shore'] and outs('shore')==['rim'] and outs('rim')==['out']
    else:
        assert not {'shore','rim'}&N.keys() and outs('merge')==['out'] and N['offnote']['label']=='shore: off · complete: off'
        for i in '12':
            assert outs('D'+i)==['vote'+i] and outs('vote'+i)==['boxmerge'] and outs('M'+i)==['mu_m']
        assert outs('boxmerge')==['B'] and outs('crop_m')==['Jm'] and sorted(outs('Jm'))==['M1','M2']
        for n in read('fig01')['nodes']:
            id=n['id']
            if id in N and id not in ('D1','M1','vote1'):
                assert all(n.get(f)==N[id].get(f) for f in ('x','y','w','h')),id
