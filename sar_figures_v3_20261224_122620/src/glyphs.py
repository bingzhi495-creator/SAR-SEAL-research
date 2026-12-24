"""Unrasterised construction of module, data and operator symbols."""
from typekit_svg import *
from layout import box
THIN=1.83; NORMAL=2.68; BAND=STYLE['band']; A=18.35
def pts(p):return ' '.join(num(x)+','+num(y) for x,y in p)
def rect(g,x,y,w,h,fill=WHITE,stroke=INK,sw=THIN,r=0,**kw):
    return el(g,'rect',x=x,y=y,width=w,height=h,rx=r,stroke=stroke,stroke_width=sw,fill=fill,**kw)
def path(g,p,stroke=INK,sw=THIN,dash=None,**kw):
    return el(g,'polyline',points=pts(p),fill='none',stroke=stroke,stroke_width=sw,stroke_linejoin='round',stroke_dasharray=dash,**kw)
def poly(g,p,fill=WHITE,stroke=INK,sw=THIN,**kw):
    return el(g,'polygon',points=pts(p),fill=fill,stroke=stroke,stroke_width=sw,stroke_linejoin='round',**kw)
def circ(g,x,y,r,fill=INK,stroke='none',sw=THIN):
    el(g,'circle',cx=x,cy=y,r=r,fill=fill,stroke=stroke,stroke_width=sw)
def arrow(g,p,sw=NORMAL,head=True,dash=None,size=A):
    path(g,p,sw=sw,dash=dash,data_wire='1')
    if head:
        (u,v),(x,y)=p[-2:]
        dx=(x>u)-(x<u);dy=(y>v)-(y<v)
        poly(g,[(x,y),(x-size*dx+size*.36*dy,y-size*dy-size*.36*dx),(x-size*dx-size*.36*dy,y-size*dy+size*.36*dx)],INK,'none',data_head='to')
def vessel(g,l,t,w,h,fill=INK,stroke='none'):
    poly(g,[(l,t+h*.15),(l+w*.77,t),(l+w,t+.5*h),(l+w*.77,t+h),(l,t+h*.85)],fill,stroke)
def sample_grid(g,x,y,z,kind,k=5):
    s=z/k;l=x-z/2;t=y-z/2
    poly(g,[(l+z*.04,t+z*.66),(l+z*.66,t+z*.13),(l+z*.96,t+z*.09),(l+z*.88,t+z*.39),(l+z*.28,t+z*.93)],STYLE['main_mask'],INK)
    for j in range(k+1):
        path(g,[(l+j*s,t),(l+j*s,t+z)],'#8796A1');path(g,[(l,t+j*s),(l+z,t+j*s)],'#8796A1')
    for v in ([True,False] if kind=='both' else [kind=='grid_vertices']):
        for i in range(k+v):
            for j in range(k+v):
                circ(g,l+(i+(.0 if v else .5))*s,t+(j+(.0 if v else .5))*s,s*(.12 if v else .14),INK if v else WHITE,INK)
def rim(g,x,y,z,key):
    s=z/12;l=x-z/2;t=y-z/2
    M={(i,j) for i in range(1,11) for j in range(1,11) if 9<=i+j<=13 and abs(i-j)<=6}
    D={(i+a,j+b) for i,j in M for a in (-1,0,1) for b in (-1,0,1)}
    W=M|{(2,6),(3,5),(4,4),(5,3),(8,6),(9,5),(10,4),(10,3),(10,2),(11,2),(11,1)}
    R=M|(W&D);assert len(M)/len(W)>=.68 and W-D and R-M
    q={'M':M,'W':W,'D':D,'R':R}[key]
    for i,j in q:
        a=l+i*s;b=t+j*s
        rect(g,a,b,s,s,STYLE['large'] if (i,j) not in M else '#71B398','none')
        if key=='R' and (i,j) not in M:
            path(g,[(a,b+s),(a+s,b)])
            path(g,[(a+s/2,b+s),(a+s,b+s/2)])
    for j in range(13):
        path(g,[(l+j*s,t),(l+j*s,t+z)],'#637684');path(g,[(l,t+j*s),(l+z,t+j*s)],'#637684')
def cards(g,l,t,w,h,items,fill):
    horiz=h<100
    for i,s in enumerate(items):
        X=l+(i*.27*w if horiz else 6*i);Y=t+(i*6 if horiz else i*(h-6)/3)
        a=.46*w if horiz else w-12;b=h-12 if horiz else (h-6)/3+6
        rect(g,X,Y,a,b,fill,INK,THIN,4)
        label(g,X+(a*.35 if horiz and i<2 else a/2),Y+(b*.5 if horiz or i==2 else b*.43),s)
def glyph(g,n):
    l,t,r,b=box(n);x,y,w,h=[n[i] for i in 'xywh'];s=n['shape'];role=n['role'];txt=n.get('display',n['label'])
    fill=STYLE[role];cw=w-12;ch=h;cy=y;cx=x
    if n.get('repeat'):
        path(g,[(l,t-4),(l,t-13),(r,t-13),(r,t-4)],dash='9 5')
        label(g,x,t-32,n['repeat'])
    if n.get('bracket'):path(g,[(l,b-7),(l,b),(r,b),(r,b-7)],dash='9 5')
    if s=='dot':return circ(g,x,y,8.4)
    if s=='detector':poly(g,[(l,t),(r,t+h*.155),(r,b-h*.155),(l,b)],fill,INK,NORMAL)
    elif s=='mask_net':poly(g,[(l,t),(x,t+h*.275),(r,t),(r,b),(x,b-h*.275),(l,b)],fill,INK,NORMAL)
    elif s=='plane':
        poly(g,[(l+.10*w,t),(r,t),(r-.1*w,b),(l,b)],fill,INK,NORMAL)
        cw=.86*w-6
    elif s=='diamond':poly(g,[(x,t),(r,y),(x,b),(l,y)],fill);cw=w*.7
    elif s in ('mean_circle','concat') and len(txt)==1:
        el(g,'ellipse',cx=x,cy=y,rx=w/2,ry=h/2,fill=fill,stroke=INK,stroke_width=NORMAL)
        label(g,x,y,txt,LG if w>=43 else SM);return
    elif s=='stack3':return cards(g,l,t,w,h,n['cards'],fill)
    elif s=='rim_grid':return rim(g,x,y,min(w,h),n['variant'])
    elif s in ('grid_cells','grid_vertices'):return sample_grid(g,x,y,min(w,h)-10,s,n.get('k',5))
    elif s in ('tokens','ring'):
        c,d=(9,7) if s=='tokens' else (9,9)
        for i in range(c):
            for j in range(d):
                rect(g,l+i*w/c,t+j*h/d,w/c,h/d,('#B19BCF' if s=='ring' else fill) if (j==0 if s=='tokens' else max(abs(i-4),abs(j-4)) in (2,3)) else WHITE)
        return
    elif s in ('merge','list_concat'):
        rect(g,l,t,w,h,fill,INK,NORMAL);path(g,[(l+7,t),(l+7,b)],sw=NORMAL);cw=w-17;cx=x+3
    elif s=='output_doc':
        poly(g,[(l,t),(r-16,t),(r,t+16),(r,b),(l,b)]);path(g,[(r-16,t),(r-16,t+16),(r,t+16)]);cy+=4
    elif s=='resample':
        rect(g,l,t,w,h,fill);path(g,[(l+6,t+16),(l+6,t+6),(l+16,t+6)],sw=NORMAL)
    elif s in ('vector','box_list','dual_field','instance_list','image_tile','view_stack'):
        off=dict(vector=20,box_list=20,dual_field=30,instance_list=25,image_tile=40,view_stack=30)[s]
        rect(g,l,t,w,h,WHITE,INK,THIN,3)
        a=min(w-16,68);u=x-a/2
        if s=='vector':
            for i in range(4):rect(g,u+i*a/4,t+6,a/4,12,fill)
        if s=='box_list':
            for i in range(3):rect(g,u+i*5,t+4+i*4,a-10,7)
        if s=='dual_field':
            for i in [0,1]:
                X=x-27+i*31
                for j in range(4):
                    path(g,[(X,t+5+7*j),(X+21,t+5+7*j)],'#657786')
                    path(g,[(X+j*7,t+5),(X+j*7,t+26)],'#657786')
                    if i:
                        for k in range(4):circ(g,X+j*7,t+5+k*7,2.3)
        if s=='instance_list':
            for j in range(3):vessel(g,u+5*j,t+4+7*j,a-10,5.5)
        if s=='view_stack':
            for j in range(3):rect(g,x-18+5*j,t+4+4*j,24,18,fill)
        if s=='image_tile':
            rect(g,u,t+6,a,31,STYLE['rule'])
            vessel(g,u+6,t+12,a*.56,7);vessel(g,x-4,t+26,a*.42,6)
        cy+=off/2;ch-=off
    elif s=='plain':cw=w
    elif s in ('tag','note','op','port_tag','small_net','concat'):
        rect(g,l,t,w,h,fill if s!='note' else WHITE,BAND if s=='note' else INK,NORMAL if s=='small_net' else THIN,10 if s in ('op','port_tag','small_net') else 1)
    elif s=='matrix':
        from early_spec import matrix
        return matrix(g,n)
    elif s in ('legend','inset','zoom','bar'):
        from overview import inset
        return inset(g,n)
    else:raise ValueError(s)
    if n.get('label2') and not n.get('drop2'):txt+='\n'+n['label2']
    primary=n.get('primary',False)
    if s in ['plane','vector','tag','small_net','op','port_tag','output_doc','box_list','resample'] and txt and 'pair' not in n:
        first,*rest=txt.split('\n')
        if len(first)<=14 and width(first,LG,True)<cw-3 and ch>37+len(rest)*30 and (not rest or s in ('plane','small_net')):primary=True
    # Keep the hierarchy uniform across equally ranked scales, projections and kernels.
    if re.match(r'^(C[₂₃₄₅] |U[₁₂₃₄₅] |P[₁₂₃] = |(?:Min|Max|Avg)₃ |(?:16×16|24×8|32×4|40×2)²$)',txt):
        primary=False
    block(g,cx,cy,cw,ch,txt,primary,n.get('bold',False))
