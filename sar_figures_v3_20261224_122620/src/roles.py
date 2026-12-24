"""Non-colour key for repeated geometric primitives (e.g. a large vs a main detector)."""
from glyphs import *
# Decorations are attached to the contour, never to an edge in the computation graph.
MARKS={'main_det':'dash','main_mask':'pair','mask':'pair','query':'square','boundary':'ring','large':'bar','large_det':'double','large_mask':'double','rule':'none','data':'open','input':'input','output':'fold'}
def mark(g,n):
    role=n['role'];s=n['shape'];l,t,r,b=box(n)
    sig=MARKS[role]
    g.set('data-role-key',sig)
    if s in ('plain','dot','matrix','tag','note','ring','stack3','image_tile','tokens','mean_circle','concat','port_tag','grid_cells','grid_vertices','vector','bar','zoom','legend','inset'):return
    if sig=='double':path(g,[(l+5,t+9),(l+5,b-9)],sw=2.2)
    if s in ('op','resample','plane','small_net'):
        x=(l+r)/2
        if sig=='dash':path(g,[(x-10,t),(x+10,t)],sw=5)
        if sig=='bar':path(g,[(x-12,t),(x+12,t)],sw=7)
        if sig=='pair':
            for a in (-11,3):path(g,[(x+a,t),(x+a+8,t)],sw=5)
        if sig=='square':rect(g,x-4,t-4,8,8,INK,'none')
        if sig=='ring':circ(g,x,t,4.5,WHITE,INK,2.8)
