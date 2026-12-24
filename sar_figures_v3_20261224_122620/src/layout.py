"""Scale to canvas units. Resolve compulsory waypoints, then route unpinned edges."""
from model import *
import math,heapq,copy
def box(n,pad=0):
    x,y,w,h=(n[i] for i in 'xywh')
    if n['shape']=='dot':pad+=8
    return x-w/2-pad,y-h/2-pad,x+w/2+pad,y+h/2+pad
def hit(a,b,r):
    l,t,u,v=r
    return min(a[0],b[0])<u and max(a[0],b[0])>l and min(a[1],b[1])<v and max(a[1],b[1])>t
def inside(r,x,y):return r[0]<x<r[2] and r[1]<y<r[3]
def port(n,face,via=None):
    s=n['shape'];x,y,w,h=[n[i] for i in 'xywh']
    if s=='dot':return x,y
    l,t,r,b=box(n);xx,yy=via or (x,y)
    if not l<=xx<=r:xx=x
    if not t<=yy<=b:yy=y
    if s in ('mean_circle','diamond','concat_circle','circle'):xx,yy=x,y
    if face in 'EW':
        if s=='plane':l+=(b-yy)/h*w*.10;r-=(yy-t)/h*w*.10
        if s=='detector' and face=='E' and abs(yy-y)>.34*h:yy=y
        return (r if face=='E' else l),yy
    if s=='detector':
        d=.155*h*(xx-l)/w;t+=d;b-=d
    if s=='mask_net':
        d=.275*h*(1-abs(xx-x)*2/w);t+=d;b-=d
    if s=='plane' and abs(xx-x)>.4*w:xx=x
    return xx,(t if face=='N' else b)
def simplify(route):
    p=[]
    for b in route:
        b=tuple(round(t,3) for t in b)
        if p and b==p[-1]:continue
        if len(p)>=2 and any(p[-2][i]==p[-1][i]==b[i] for i in [0,1]):p.pop()
        p.append(b)
    return p
D={'N':(0,-1),'S':(0,1),'W':(-1,0),'E':(1,0)}
def grid(a,b,fp,tp,obs,H):
    """Rectilinear visibility grid A* with clearance and bend penalties."""
    cost=lambda p,q:abs(p[0]-q[0])+abs(p[1]-q[1])
    xs=sorted({6,1794,a[0],b[0],a[0]+D[fp][0]*22,b[0]+D[tp][0]*22,*[v for r in obs for v in (r[0]-6,r[2]+6)]})
    ys=sorted({6,H-6,a[1],b[1],a[1]+D[fp][1]*22,b[1]+D[tp][1]*22,*[v for r in obs for v in (r[1]-6,r[3]+6)]})
    start=(xs.index(a[0]),ys.index(a[1]))
    heap=[(0,0,start,'',[a])];seen=set()
    while heap:
        _,g,ij,prev,path=heapq.heappop(heap)
        if (ij,prev) in seen:continue
        seen.add((ij,prev));p=path[-1]
        if p==b:return simplify(path)
        for d,(dx,dy) in D.items():
            if not prev and fp!=d:continue
            i,j=ij[0]+dx,ij[1]+dy
            if not (0<=i<len(xs) and 0<=j<len(ys)):continue
            q=(xs[i],ys[j])
            if q==b and D[tp]!=(-dx,-dy):continue
            if not 3<=q[0]<=1797 or not 3<=q[1]<=H-3:continue
            if any(hit(p,q,r) for r in obs):continue
            pen=g+cost(p,q)+(42 if prev and d!=prev else 0)
            heapq.heappush(heap,(pen+cost(q,b),pen,(i,j),d,path+[q]))
    return simplify([a,(b[0],a[1]),b])
def place(src):
    obj=copy.deepcopy(src);k=obj['figure'];H=obj['canvas']['height']
    def xy(p):return [round(p[0]*1.8,3),round(p[1]*H*.001,3)]
    N={}
    for n in obj['nodes']:
        n['x'],n['y']=xy([n['x'],n['y']]);n['w'],n['h']=xy([n.get('w',0),n.get('h',0)])
        n.setdefault('role','data');n.setdefault('label','');N[n['id']]=n
    for e in obj['edges']:
        e['via']=[xy(p) for p in e.get('via',[])]
        if 'label_at' in e:e['label_at']=xy(e['label_at'])
    for g in obj['groups']:
        g['bbox']=xy(g['bbox'][:2])+xy(g['bbox'][2:])
        if g.get('label_at'):g['label_at']=xy(g['label_at'])
    if k in ('01','02'):
        from overview import adjust
        adjust(obj,N)
    for e in obj['edges']:
        v=e['via'];a=N[e['from']];b=N[e['to']]
        fp=e.get('from_port','E');tp=e.get('to_port','W')
        start=port(a,fp,v[0] if v else None);end=port(b,tp,v[-1] if v else None)
        obs=[box(n,5) for n in N.values() if n not in (a,b)]
        if not v and (start[0]!=end[0] and start[1]!=end[1] or any(hit(start,end,r) for r in obs)):
            path=grid(start,end,fp,tp,obs,H)
        else:path=simplify([start]+v+[end])
        assert len(path)>=2,(k,e)
        e['path']=path
        if e.get('label') and 'label_at' not in e:
            p,q=max(zip(path,path[1:]),key=lambda u:math.dist(*u))
            e['label_at']=[(p[0]+q[0])/2,(p[1]+q[1])/2]
    return obj
