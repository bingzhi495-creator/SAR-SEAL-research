"""Rebuild vector templates and optional PDFs. All geometry is in mm."""
from pathlib import Path
from xml.sax.saxutils import escape
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
INK, BLUE, TEAL, GOLD, GRAY = "#172941", "#155b9d", "#007565", "#a14d12", "#456071"
HOLES = [(x,y) for x in (122,158) for y in (34,246)] + [(x,y) for x in (34,246) for y in (122,158)]
assert len(set(HOLES)) == 8
def start(w,h,title):
    global S
    S=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}mm" height="{h}mm" viewBox="0 0 {w} {h}"><title>{escape(title)}</title>']
def box(x,y,w,h,c=INK,f='none',lw=.28):
    S.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{f}" stroke="{c}" stroke-width="{lw}"/>')
def line(x,y,u,v,c=INK,lw=.26):
    S.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{c}" stroke-width="{lw}"/>')
def txt(x,y,t,size=3.2,c=INK):
    S.append(f'<text x="{x}" y="{y}" font-family="Arial,Helvetica,sans-serif" font-size="{size}" fill="{c}">{escape(t)}</text>')
def cross(x,y,d,c):
    line(x-d,y,x+d,y,c,.17); line(x,y-d,x,y+d,c,.17)
def hole(x,y):
    S.append(f'<circle cx="{x}" cy="{y}" r="1.75" fill="white" stroke="{BLUE}" stroke-width=".2"/>')
    cross(x,y,3,BLUE)
def save(name):
    data='\n'.join(S+['</svg>',''])
    ET.fromstring(data)
    (ROOT/(name+'.svg')).write_text(data,encoding='utf-8')
    try:
        import fitz
    except ImportError:
        return
    with fitz.open(filetype='svg',stream=data.encode()) as doc:
        pdf = doc.convert_to_pdf()
        (ROOT/(name+'.pdf')).write_bytes(pdf)
    with fitz.open(filetype='pdf',stream=pdf) as out:
        page = out[0]
        svg = ET.fromstring(data)
        for points,axis in [(page.rect.width,'width'),(page.rect.height,'height')]:
            assert abs(points*25.4/72-float(svg.get(axis)[:-2])) < .01
        if name == 'assembly_A4':
            page.get_pixmap(matrix=fitz.Matrix(1.8,1.8)).save(str(ROOT/(name+'.png')))
        else:
            halfpage = name.endswith('_half')
            pts = set()
            for path in page.get_drawings():
                r = path['rect']
                if max(abs(d*25.4/72-3.5) for d in [r.width,r.height]) < .01:
                    x=(r.x0+r.x1)*12.7/72 - (35 if halfpage else 15)
                    y=(r.y0+r.y1)*12.7/72 - 8.5
                    assert abs(x-round(x))<.01 and abs(y-round(y))<.01
                    pts.add((round(x),round(y)))
            if halfpage:
                assert len(pts)==4
                pts |= {(280-x,280-y) for x,y in pts}
            assert pts == set(HOLES), 'Unexpected hole centres in PDF'

def scale(x,y):
    line(x,y,x+100,y)
    for i in range(11):
        h=3 if i%5==0 else 1.5
        line(x+10*i,y,x+10*i,y-h)
    txt(x,y+5,'0'); txt(x+46,y+5,'50'); txt(x+87,y+5,'100 mm')
def half(annotate=True):
    for x,y,w,h in [(110,24,30,20),(110,236,30,20),(24,110,20,60)]:
        box(x,y,w,h,TEAL,'#e6f4f2')
    for x,y in HOLES:
        if x<140: hole(x,y)
    line(110,44,140,44,GOLD,.8); line(110,236,140,236,GOLD,.8); line(44,110,44,170,GOLD,.8)
    for x,y,u,v in [(110,50,140,50),(110,230,140,230),(50,110,50,170)]:
        line(x,y,u,v,GOLD,.35)
    box(105,105,35,70,BLUE,'#eff6fc')
    line(0,0,140,0); line(0,0,0,280); line(0,280,140,280)
    line(133,140,140,140,BLUE); line(140,133,140,147,BLUE)
    for y in [7,91,189,273]:
        line(135,y,140,y,GRAY)
    if not annotate: return
    txt(9,12,'R04   /   280 x 280 x 6   /   TOP',3.5)
    txt(9,19,'mm    +X right    +Y down',3,GRAY)
    txt(22,105,'60 x 20',3.3,TEAL)
    txt(53,134,'LED',3.2,GOLD); txt(53,140,'faces',3.2,GOLD); txt(53,146,'centre',3.2,GOLD)
    txt(110,120,'70 x 70',3.6,BLUE); txt(110,126,'sample',3.1,BLUE)
    txt(10,214,'8 x DIA 3.5 THRU',3.7,BLUE)
    txt(10,222,'Optional screw fixing only',3,GRAY)
    scale(10,259)
def template(single):
    start(210 if single else 420,297,'R04  |  Board drilling and placement template')
    S.append(f'<g transform="translate({35 if single else 15} 8.5)">')
    half()
    if single:
        line(140,0,140,280,INK,.2)
        txt(145,14,'A4    1 : 1',3.7); txt(145,21,'Print twice',3.3)
        txt(145,32,'Trim this',3.2,GOLD); txt(145,38,'edge.',3.2,GOLD)
        txt(145,53,'Rotate',3.2); txt(145,59,'copy 2',3.2); txt(145,65,'by 180 deg.',3.2)
        txt(145,80,'Butt both',3.2); txt(145,86,'cut edges.',3.2)
        txt(145,242,'Check each',3); txt(145,248,'scale first.',3)
    else:
        S.append('<g transform="matrix(-1 0 0 -1 280 280)">')
        half(False)
        S.append('</g>')
        for x,y,l in [(138,15,'N'),(264,142,'E'),(138,269,'S'),(12,142,'W')]:
            txt(x,y,l,5,INK)
        txt(183,17,'Do not cut through the centre.',3,GRAY)
        txt(181,135,'Optical axis',3.3,BLUE)
        txt(181,141,'(140, 140)',3.3,BLUE)
        txt(188,245,'70 mm SAMPLE',3.6,BLUE)
        txt(188,252,'Four inward facing lamps',3.3,TEAL)
        txt(292,12,'R04   /   BUILD TEMPLATE',5.4)
        txt(292,23,'A3    1 : 1    PRINT AT ACTUAL SIZE',3.6,TEAL)
        for j,t in enumerate(['Origin at top left. All dimensions in mm.',
            'Board     280 x 280 x 6','Sample   x 105-175, y 105-175',
            'Centre    (140, 140)','Mounts   60 x 20 x 45 high, four pcs.',
            'Holes     DIA 3.5, eight optional through holes.',
            'N / S       x = 122, 158   y = 34, 246',
            'W / E       x = 34, 246   y = 122, 158',
            'Wood pilot holes: DIA 2 x 12 deep.',
            'Use 3 x 16 pan head screws from below.',
            'Orange bold: mount face toward sample.',
            'Orange thin: nominal diffuser plane.',
            'LED centre height above board = 32.',
            'Check X and Y bars before drilling.']):
            txt(292,40+j*9,t,3.45)
    line(-5,90,-5,190)
    for y in (90,140,190): line(-7,y,-3,y)
    txt(-7,86,'100',3); txt(-7,196,'mm',3)
    S.append('</g>')
    save('template_A4_half' if single else 'template_A3')
def assembly():
    start(297,210,'R04  |  Assembly and optical geometry, not to scale')
    txt(12,15,'R04    /    FOUR-DIRECTION LIGHTING STAGE',6.2)
    txt(12,23,'ASSEMBLY GUIDE     /     DIMENSIONS IN mm     /     NOT TO SCALE     /     UNBUILT DESIGN',3,GRAY)
    line(12,28,285,28,TEAL,.6)
    txt(12,38,'01    PLAN',4.5,TEAL)
    S.append('<g transform="matrix(.44 0 0 .44 12 44)">')
    box(0,0,280,280,INK,'#f4f7fa',.7)
    for i,label in enumerate(['N','E','S','W']):
        S.append(f'<g transform="rotate({90*i} 140 140)">')
        box(110,24,60,20,TEAL,'#dbf2ec',.7)
        line(115,44,165,44,GOLD,2); line(110,50,170,50,GOLD,.9)
        line(140,56,140,88,GOLD,1); line(140,88,135,81,GOLD,1); line(140,88,145,81,GOLD,1)
        S.append('</g>')
    for x,y in HOLES: hole(x,y)
    box(105,105,70,70,BLUE,'#d8eafb',.7)
    txt(118,134,'70 x 70',12,BLUE); txt(117,150,'SAMPLE',10,BLUE)
    for x,y,l in [(136,17,'N'),(259,144,'E'),(136,273,'S'),(8,144,'W')]: txt(x,y,l,11)
    S.append('</g>')
    txt(12,176,'One lamp per frame. Keep camera, sample and',3.6)
    txt(12,182,'exposure fixed. Record a dark frame first.',3.6)
    txt(12,193,'A3 full sheet or 2 x A4 half sheets for layout.',3.3,GRAY)
    txt(149,38,'02    SECTION THROUGH W / E',4.5,TEAL)
    box(149,111,135,3,INK,'#ebf0f7')
    box(199.5,109.5,34,1.5,BLUE,'#d8eafb')
    box(207,44,19,9,INK,'#d8eafb')
    box(213,53,7,4,INK,'#d8eafb')
    line(226,48,280,48,GRAY,1)
    txt(231,45,'External clamp',3.4)
    line(216.5,57,191,109.5,BLUE,.25); line(216.5,57,242,109.5,BLUE,.25)
    line(216.5,57,216.5,109.5,GRAY,.18)
    txt(151,63,'Camera axis vertical',3.3,BLUE); txt(151,70,'Set height by field of view.',3.3)
    for x,d in [(170,1),(263,-1)]:
        box(x-(10 if d==1 else 0),89,10,22,TEAL,'#dbf2ec')
        line(x,93,x,97,GOLD,1.1); line(x+d*3,89,x+d*3,101,GOLD,.45)
        line(x,95,216.5,109.5,GOLD,.35)
    txt(148,121,'LED row 32 high, 96 from centre. Base thickness 6.',3.4)
    txt(149,136,'03    LAMP DETAIL',4.5,TEAL)
    box(150,143,60,45,TEAL,'#e7f4f2')
    box(155,152,50,8,GOLD,'#ffe2c9')
    box(150,144,60,5,GRAY,'#ccd7df')
    box(150,162,60,5,GRAY,'#ccd7df')
    txt(155,157,'5 V    /    50 x 8 LED',3.5,GOLD)
    txt(154,179,'60 x 45   FRONT',3.6,TEAL)
    txt(154,185,'20 deep',3,GRAY)
    for i,t in enumerate(['Two 60 x 5 x 6 spacers support','a 60 x 24 translucent sheet.','Keep its top flush with block.','Route USB cable to the side.','Use an independent switch.','Add feet if screws are fitted.']):
        txt(217,149+7*i,t,3.45)
    save('assembly_A4')
def dxf():
    pairs=[(0,'SECTION'),(2,'HEADER'),(9,'$ACADVER'),(1,'AC1015'),(9,'$INSUNITS'),(70,4),(0,'ENDSEC'),(0,'SECTION'),(2,'ENTITIES')]
    for x,y,u,v in [(0,0,280,0),(280,0,280,280),(280,280,0,280),(0,280,0,0)]:
        pairs += [(0,'LINE'),(100,'AcDbEntity'),(8,'OUTLINE'),(100,'AcDbLine'),(10,x),(20,y),(30,0),(11,u),(21,v),(31,0)]
    for x,y in HOLES:
        pairs += [(0,'CIRCLE'),(100,'AcDbEntity'),(8,'OPTIONAL_HOLES'),(100,'AcDbCircle'),(10,x),(20,280-y),(30,0),(40,1.75)]
    pairs+=[(0,'ENDSEC'),(0,'EOF')]
    (ROOT/'base_mm.dxf').write_text(''.join(f'{k}\n{v}\n' for k,v in pairs),encoding='ascii')
if __name__=='__main__':
    template(False); template(True); assembly(); dxf()
