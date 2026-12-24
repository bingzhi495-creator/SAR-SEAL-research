import sys
from render_svg import *
from runtime import cairosvg
for n in sys.argv[1:]:
    k=n.zfill(2);o=describe(k);validate(o);doc=paper(o)
    print(k,[(g.get('id'),g.get('data-fit')) for g in doc.xpath('//*[@data-fit]')])
    cairosvg.svg2png(bytestring=cairo_source(doc),write_to=str(TMP/(k+'.png')),output_width=1800,output_height=o['canvas']['height'])
    if (ROOT/'src/checks.py').exists():
        from checks import geometry
        print(geometry(k)[0])
