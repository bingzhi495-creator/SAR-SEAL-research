"""Integer composition and infer.py operating points (Fig. 04)."""
from model import FACTS, params

def fig04(f):
    n,g=f.n,f.g
    p=FACTS['models']
    sums=params()
    g('composition',6,12,1782,395,'(a)',stroke='none')
    g('configuration',6,409,1782,990,'(b)',stroke='none')
    def factor(key,x,y,s):
        shape='detector' if key[0]=='D' else 'mask_net'
        role=('large' if key[-1]=='L' else 'main')+('_det' if key[0]=='D' else '_mask')
        n(key,x,y,254,75,f"{s} {p[key]:,}",shape,role,primary=True)
    def sign(x,y,t='+'):
        n('op_%s_%s'%(x,y),x,y,46,51,t,'plain','data',primary=True)
    def total(k,start,y):
        sign(start,y,'=')
        a,b=start+35,1767
        s=[k,f"{sums[k]:,}"]
        n('total_'+k,(a+b)/2,y,b-a,62,' '.join(s),'matrix','data',kind='sum',table=s)

    y=54
    factor('D1',201,y,'D₁')
    sign(362,y)
    factor('M1',523,y,'M₁')
    sign(684,y)
    n('Q',803,y,173,76,'','stack3','query',cards=['Q₁','Q₂','Q₃'])
    n('query_count',979,y,176,57,f"3 × {p['Q1']:,}",'plain','query',primary=True)
    sign(1095,y)
    n('E',1168,y,75,75,'E','small_net','boundary',primary=True)
    n('boundary_count',1269,y,123,59,f"{p['E']:,}",'plain','boundary',primary=True)
    total('mono',1364,y)

    y=148
    n('mono',201,y,254,75,'mono','tag','rule',primary=True)
    sign(362,y)
    factor('D2',523,y,'D₂')
    sign(684,y)
    factor('M2',845,y,'M₂')
    total('pair',1006,y)
    note=f"Δ = {sums['delta']:,} ({sums['delta']/1e6:.2f} M) — main path only"
    n('delta',684,222,576,58,note,'matrix','data',kind='brace',table=[note])

    y=300
    factor('DL',201,y,'Dᴸ')
    sign(362,y)
    factor('ML',523,y,'Mᴸ')
    total('large',684,y)

    combo=(f"speed, native = mono + large = {sums['speed']:,} ({sums['speed']/1e6:.2f} M) · "
           f"extra, full, ref, overlap, filtered = pair + large = {sums['extra']:,} ({sums['extra']/1e6:.2f} M)")
    n('config_totals',921,377,1693,54,combo,'matrix','data',kind='headline',table=[combo])

    header=['name','main recipe','main detection','geometry','large','shore','complete','params']
    rows=[[('—' if v=='off' else v) for v in row] for row in FACTS['runs']]
    assert [r[0] for r in rows]==['speed','native','extra','full','ref','overlap','filtered']
    table=[header]+rows
    visible=[]
    for row in table:
        visible.append(row[0])
        if row[0]=='extra':visible.append('default')
        visible.extend(row[1:])
    n('configurations',921,676,1694,520,' '.join(visible),'matrix','data',
      kind='grid',table=table,columns=[213,303,217,231,184,180,173,193],
      highlight=['speed','extra'],default='extra',badge='default')
    n('off',156,965,169,42,'— = off','plain','data',bold=True)
    n('common',1015,965,1450,41,"all 7: main calibration on · large fusion level 1, boost 0 · route 'extra' (ref: route 'ref')",'plain','data')


def matrix(g,n):
    """Editable arithmetic and tabular typography with source text in the node."""
    from glyphs import box, label, width, path, rect, el, PT, SM, LG, THIN, NORMAL, INK, BAND, STYLE
    l,t,r,b=box(n)
    x,y=n['x'],n['y']
    data=n['table']
    if n['kind']=='sum':
        token,value=data
        label(g,l,y,token,LG,True,'start')
        label(g,r,y,value,LG,True,'end')
        start=l+width(token,LG,True)+20
        end=r-width(value,LG,True)-20
        if end>start:path(g,[(start,y),(end,y)],BAND,THIN)
    elif n['kind']=='brace':
        d=(f'M {l} {t} q 0 8 14 8 H {x-14} q 14 0 14 9 '
           f'q 0 -9 14 -9 H {r-14} q 14 0 14 -8')
        el(g,'path',d=d,fill='none',stroke=INK,stroke_width=THIN)
        label(g,x,t+40,data[0],SM,True)
    elif n['kind']=='headline':
        label(g,x,y,data[0],8*PT,True)
    else:
        assert sum(n['columns'])==n['w']
        h=(b-t)/len(data)
        rect(g,l,t,r-l,h,STYLE['rule'],'none')
        for i,row in enumerate(data):
            top=t+h*i
            if i and row[0] not in n['highlight'] and data[i-1][0] not in n['highlight']:
                path(g,[(l,top),(r,top)],BAND,THIN)
        path(g,[(l,t),(r,t)],INK,NORMAL)
        path(g,[(l,b),(r,b)],INK,NORMAL)
        for i,row in enumerate(data):
            top=t+h*i;cy=top+h/2
            emph=row[0] in n['highlight']
            cellrow=el(g,'g',id='group-row-'+('header' if not i else row[0]))
            if emph:rect(cellrow,l,top,r-l,h,'none',INK,THIN)
            left=l
            for j,(s,w) in enumerate(zip(row,n['columns'])):
                weight=not i or (emph and j==0)
                z=8*PT
                if j==1 and row[0]=='native':z=SM
                assert width(s,z,weight)<w-10,(s,w,width(s,z,weight))
                if j==0:
                    label(cellrow,left+15,cy,s,z,weight,'start')
                    if s==n['default']:
                        badge=n['badge'];bw=width(badge,SM)+18
                        rect(cellrow,left+w-7-bw,cy-20,bw,40,STYLE['rule'],INK,THIN,6)
                        label(cellrow,left+w-7-bw/2,cy,badge)
                elif j==7:
                    label(cellrow,left+w-14,cy,s,z,weight,'end')
                else:
                    label(cellrow,left+w/2,cy,s,z,weight)
                left+=w

