from glyphs import *
from layout import place
import copy
def base(w,h,mm=False):
    root=ET.Element('svg',nsmap={None:NS},width=('178mm' if mm else str(w)),height=(num(h*178/w)+'mm' if mm else str(h)),viewBox=f'0 0 {w} {h}')
    rect(root,0,0,w,h,WHITE,'none')
    return root
def draw(obj):
    k=obj['figure'];h=obj['canvas']['height']
    root=base(1800,h,True)
    for m in obj['groups']:
        g=el(root,'g',id='group-'+m['id'])
        l,t,r,b=m['bbox']
        if m.get('stroke')!='none':rect(g,l,t,r-l,b-t,'none',BAND,THIN,4)
        if m['label']:label(g,*m['label_at'],m['label'],SM,True,'start')
    controls=[]
    for e in obj['edges']:
        typ=e['style'];g=el(root,'g',id='edge-'+e['id'],**{'class':'edge style-'+typ},data_from=e['from'],data_to=e['to'])
        arrow(g,e['path'],THIN if typ=='leader' else NORMAL,typ=='data',{'leader':'20.2 20.2','train':'12 6 3 6'}.get(typ))
        if e.get('label'):controls.append((g,e))
    for n in obj['nodes']:
        g=el(root,'g',id='node-'+n['id'],**{'class':f"node role-{n['role']} shape-{n['shape']}"},data_box=pts([box(n)[:2],box(n)[2:]]),data_center=pts([(n['x'],n['y'])]))
        glyph(g,n)
        from roles import mark
        mark(g,n)
    if k in ('01','02'):
        from overview import notes
        notes(root,k)
    for g,e in controls:
        x,y=e['label_at'];w=width(e['label'])
        rect(g,x-w/2-3,y-13,w+6,27,WHITE,'none')
        label(g,x,y,e['label'],halo=True)
    return root
def xml(root):return ET.tostring(root,encoding='utf-8')
def paper(obj):
    a=draw(place(obj)); (OUT/'paper'/('fig'+obj['figure']+'.svg')).write_bytes(xml(a))
    return a
def cairo_source(doc):
    """Resolve baseline shifts and stroke halos explicitly for CairoSVG."""
    r=copy.deepcopy(doc)
    for a in r.xpath('//*[local-name()="text"]'):
        g=a.getparent();i=g.index(a);g.remove(a)
        w=width(a.get('data-label'),float(a.get('font-size')))
        if a.get('data-halo'):
            g.insert(i,ET.Element('rect',x=num(float(a.get('x'))-4),y=num(float(a.get('y'))-22),width=num(w+8),height='29',fill=WHITE));i+=1
        for t,x,y,z,b in measure(a):
            f=t.get('data-face');s=t.text
            if not s.strip():continue
            xx=x+extent(s[:len(s)-len(s.lstrip())],f,z)[0]
            c=ET.Element('text',x=num(xx),y=num(y),fill=a.get('fill'),**{'font-size':num(z),'font-family':FACES[f][1],'font-style':t.get('font-style','normal'),'font-weight':t.get('font-weight','normal')})
            if '̂' in s:
                pos=x+extent(s.split('̂')[0],f,z)[0]-z*.43
                mark=ET.Element('text',x=num(pos),y=num(y-.14*z),fill=a.get('fill'),**{'font-size':num(z*.96),'font-family':'Arial','font-weight':t.get('font-weight','normal')})
                mark.text='ˆ';g.insert(i,mark);i+=1
                s=s.replace('̂','')
            c.text=s.strip();g.insert(i,c);i+=1
    return xml(r)

def deck(doc,obj):
    k=obj['figure'];H=obj['canvas']['height'];out=base(3200,1800)
    g=el(out,'g',id='group-deck-title')
    label(g,77,106,k,65,True,'start');rect(g,186,69,8,76,INK,'none')
    label(g,227,106,INDEX[k]['title'],62,True,'start')
    label(g,3110,112,'schematic   示意',36,False,'end')
    path(g,[(70,179),(3130,179)],BAND,4)
    s=min(2470/1800,1490/H)
    a=el(out,'g',id='group-paper',transform=f'translate({70+(2470-s*1800)/2} {986-H*s/2}) scale({s})')
    for child in doc:a.append(copy.deepcopy(child))
    g=el(out,'g',id='group-deck-keys')
    path(g,[(2585,245),(2585,1710)],BAND,3)
    vocab=list(read('labels_zh').items())
    use=[[0,1,3,5,8,11],[0,1,4,5,6,11],[0,2,5,6,14,15,16],[0,1,2,12,13,14,15,16],[0,2,15,16,17],[2,3,4,15,16,18],[0,5,7,16,17],[0,5,15,16,17],[0,5,15,16,17],[0,5,6,17],[0,6,7,8,9],[1,2,3,5,10,14,15],[0,1,9,10,11],[12,13,17],[0,1,16,18],[0,1,2,15,16]][int(k)-1]
    yy=268
    for i in use:
        en,zh=vocab[i]
        label(g,2640,yy,en,34,True,'start')
        for row in lines(zh,482,32):
            yy+=52;label(g,2640,yy,row,32,False,'start')
        yy+=83 if k<'03' else 140
    if k<'03':
        path(g,[(2640,yy-32),(3125,yy-32)],BAND,3)
        for n in obj['nodes']:
            if n.get('deck_ann'):
                key=n.get('label','Q₁₋₃')
                label(g,2640,yy+14,key,32,True,'start')
                label(g,2748,yy+14,n['deck_ann'][0],31,False,'start')
                yy+=63
        label(g,2640,yy+21,'≤100 / image',32,False,'start')
    (OUT/'deck'/f'fig{k}_16x9.svg').write_bytes(xml(out))
    return out
