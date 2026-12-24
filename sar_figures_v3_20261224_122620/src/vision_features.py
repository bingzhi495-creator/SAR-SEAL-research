"""Illustrated routes for the encoder, box voting and the three queries.

Photo keys are resolved by the local renderer. Colored outlines and votes
in this module are graphical examples and never read a prediction file.
"""


def _label(v, x, y, s, color=None, big=False):
    v.t(x, y, s, 30 if big else 25.5, big, color or v.ink)


def _cross(v, pts, col, size=16):
    """Separate wires crossing in projection with a white clearance."""
    v.line(pts, v.white, 10)
    v.arrow(pts, col, 3, size=size)


def _cells(v, x, y, dx, dy, colors, vertical=False):
    for i, c in enumerate(colors):
        v.rect(x if vertical else x+i*dx, y+i*dy if vertical else y, dx, dy,
               v.tint(c, .31), c, 2)


def _kernel(v, x, y, n, side, c):
    v.rect(x-side/2, y-side/2, side, side, v.tint(c, .16), c)
    v.grid(x-side/2, y-side/2, side, side, n, n, c, 2)


def fig05(v):
    blue, teal, gold, purple, ink = v.blue, v.teal, v.gold, v.violet, v.ink
    palette = ['#164673', blue, '#126E92', '#415493']
    v.group('input-and-stem')
    v.section(32, 46, '(a)  Encoder at S = 800', blue)
    v.section(596, 46, '(b)  Align to S/4', blue)
    v.section(1032, 46, '(c)  Four-scale competition', blue)
    v.photo('scene', 35, 212, 200)
    v.rect(35, 212, 200, 200, 'none', ink)
    _label(v, 135, 454, 'x = I/255', blue, True)
    _label(v, 135, 490, '1×S²')
    v.line([(235, 312), (266, 312)], ink, 3)
    v.arrow([(266, 312), (266, 155), (306, 155)])
    v.stack(307, 113, 56, 83, blue, 3)
    v.arrow([(363, 155), (406, 155)])
    _label(v, 134, 108, 'ImageNet norm')
    _label(v, 139, 145, '7×7/s2 · BN · ReLU')
    _label(v, 134, 180, 'maxpool/s2')
    v.t(41, 535, 'R50  [3, 4, 6, 3]', 26, True, blue, 'start')
    v.t(41, 569, 'R101  [3, 4, 23, 3]', 26, True, blue, 'start')
    _label(v, 708, 94, '1×1, 3×3 → 96', blue)
    _label(v, 883, 94, '96×200²', blue)

    # Draw all four bypass paths first. Their crossing wires are isolated,
    # while dots at C and Z indicate the only actual branch points.
    ys = [155, 285, 415, 545]
    dims = ['256×200²', '512×100²', '1024×50²', '2048×25²']
    letters = '₁₂₃₄₅'
    for i, (c, y, d) in enumerate(zip(palette, ys, dims)):
        v.group('stage-'+str(i+2))
        cx = 416+39*i
        w = 97-12*i
        v.stack(cx, y-w/2, w, w, c, 3)
        v.t(cx-4 if i<3 else 416, y+w/2+26 if i<3 else y, 'C'+letters[i+1]+'  '+d, 26, True, c)
        joint = cx+w+21
        v.arrow([(cx+w, y), (666, y)], c, 2.8, size=16)
        if i != 3:
            v.circle(joint, y, 7, c)
            v.arrow([(joint, y), (joint, y+67), (cx+39+w-20, y+130-(w-12)/2)], c, 3, size=15)
        _kernel(v, 684, y, 1, 27, c)
        _kernel(v, 733, y, 3, 43, c)
        v.arrow([(755, y), (828, y)], c)
        _label(v, 788, y+51, 'identity' if not i else 'bilinear', v.gray)
        v.stack(832, y-40, 88, 80, c, 3)
        _label(v, 877, y+65, 'Z'+letters[i], c, True)
        # Four offset inlets make the direct terms of the weighted sum visible.
        routes = [
            [(920, y), (1496, y), (1496, 298)],
            [(920, y), (1418, y), (1467, 321)],
            [(920, y), (1418, y), (1467, 348)],
            [(920, y), (1544, y), (1544, 382), (1518, 359)]]
        v.arrow(routes[i], c, 3.2, size=18)

    v.group('scale-gates')
    for i, (c, y) in enumerate(zip(palette, ys)):
        v.circle(990, y, 7.6, c)
        v.arrow([(990, y), (990, y+62), (1030, y+62)], c, size=16)
        _kernel(v, 1047, y+62, 1, 30, c)
        _label(v, 1086, y+25, '1×1→1', c)
        end = 1246-i*31
        _cross(v, [(1063, y+62), (end, y+62), (end, 646)], c)
        v.circle(990, y, 7.6, c)
    _cells(v, 1137.5, 649, 31, 27, list(reversed(palette)))
    v.arrow([(1263, 662), (1300, 662)], blue, size=16)
    v.op(1326, 662, '+', blue, 24)
    v.arrow([(1350, 662), (1496, 662), (1496, 633)], blue, size=18)
    _label(v, 1455, 698, 'softmax', blue, True)
    _label(v, 1455, 731, 'over 4 scales', v.gray)
    v.stack(1456, 566, 80, 66, blue, 4)
    _cross(v, [(1496, 566), (1496, 367)], blue)
    _label(v, 1388, 459, 'α', blue, True)
    _label(v, 1388, 497, '4×200²', blue)
    v.op(1496, 333, 'Σ', ink, 33)
    _label(v, 1295, 114, 'Zⱼ bypass', v.ink, True)
    v.t(1635, 111, 'F = Σⱼ (0.8αⱼ', 28, True, blue)
    v.t(1635, 147, '+ 0.05) Zⱼ', 28, True, blue)
    v.arrow([(1529, 333), (1600, 333)], blue)
    v.stack(1605, 277, 133, 112, blue, 4)
    _label(v, 1671, 242, 'F · 96×200²', blue, True)
    v.arrow([(1671, 389), (1671, 636)], blue)
    v.op(1671, 662, 'C', blue, 25)
    _label(v, 1612, 621, '[T, F]', blue)
    _label(v, 1713, 590, '144', blue, True)
    v.arrow([(1671, 688), (1671, 817)], blue)
    _label(v, 1718, 724, '112', blue)
    _label(v, 1718, 755, 'Mix', blue)
    _label(v, 1718, 786, '96', blue)
    v.stack(1610, 817, 122, 96, blue, 4)
    _label(v, 1670, 943, 'Y · 96×200²', blue, True)

    v.group('texture-stream')
    v.section(303, 625, '(d)  Intensity detail', blue)
    v.arrow([(266, 312), (266, 696), (303, 696)], blue)
    v.circle(266, 312, 7.5, ink)
    for i in range(6):
        v.rect(308+10*i, 674+i*4, 45, 49, v.tint(blue, .08+.06*i), blue, 2)
    v.arrow([(405, 708), (469, 708)], blue)
    for x, side, d in [(475, 58, '32'), (558, 58, '32'), (641, 48, '48')]:
        v.stack(x, 708-side/2, side, side, blue, 2)
        _label(v, x+side/2, 764, d, blue)
        if x != 641:
            v.arrow([(x+side, 708), (x+side+23, 708)], blue, size=13)
    v.arrow([(689, 708), (760, 708)], blue)
    _label(v, 726, 678, 'Mix', blue)
    v.stack(765, 664, 85, 86, blue, 3)
    _label(v, 782, 774, 'T · 48×200²', blue, True)
    v.line([(850, 708), (892, 708)], blue, 3)
    v.arrow([(892, 708), (979, 708)], blue)
    _cells(v, 981, 686, 17, 44, [blue]*4)
    _label(v, 1015, 658, '1×1→4', blue)
    v.arrow([(1049, 708), (1108, 708), (1108, 758), (1326, 758), (1326, 688)], blue)
    v.arrow([(892, 708), (892, 804), (1572, 804), (1572, 662), (1645, 662)], blue)
    v.circle(892, 708, 7.6, blue)
    _label(v, 1218, 784, 'T', blue)
    v.t(43, 648, '6×S²', 28, True, blue, 'start')
    v.t(43, 689, 'x, l, l−a, l−b,', 26, False, v.ink, 'start')
    v.t(43, 724, 'bright, |a−b|', 26, False, v.ink, 'start')
    v.t(43, 774, 'l = ln(1+8x)', 27, False, v.gray, 'start')
    v.line([(34, 827), (1570, 827)], v.light, 2)

    v.group('mix')
    v.section(34, 892, '(e)  Mix(c)', blue)
    _cells(v, 242, 873, 16, 42, [blue]*6)
    v.arrow([(338, 894), (423, 894)], blue)
    v.circle(379, 894, 6.8, blue)
    v.arrow([(379, 894), (379, 846), (1307, 846), (1307, 869)], blue)
    v.t(35, 943, 'CBS = Conv · BN · SiLU', 25.5, False, v.gray, 'start')
    for x, n, lab, end in [(450, 1, 'CBS 1×1→c/2', 563), (593, 3, 'CBS 3×3', 697), (724, 1, '1×1→c', 829)]:
        _kernel(v, x, 894, n, 44, blue)
        _label(v, x, 944, lab, blue)
        v.arrow([(x+22, 894), (end, 894)], blue)
    _label(v, 867, 894, 'BN', blue, True)
    v.arrow([(904, 894), (969, 894)], blue)
    _cells(v, 972, 863, 33, 15, [teal, teal, blue, blue], True)
    _cells(v, 1140, 863, 33, 15, [teal, blue, teal, blue], True)
    for i, j in enumerate([0, 2, 1, 3]):
        v.line([(1005, 870+i*15), (1140, 870+j*15)], teal if i<2 else blue, 2.8)
    _label(v, 1073, 944, 'Shuffle₂', blue)
    v.arrow([(1173, 894), (1282, 894)], blue)
    v.op(1307, 894, '+', blue)
    v.arrow([(1330, 894), (1414, 894)], blue)
    _label(v, 1475, 894, 'SiLU', blue, True)


def _outline(v, x, y, w, h, c, sw=4, dash=None):
    p = [(x,y), (x+w,y), (x+w,y+h), (x,y+h), (x,y)]
    v.line(p, '#132138', sw+2, dash)
    v.line(p, c, sw, dash)


def _vote_photo(v, x, y, side, shift, color, angle=0):
    v.photo('ship', x, y, side, angle=angle)
    # Geometric center proposals illustrate box voting, not decoded detections.
    a, b, w, h = v.bbox(v.hull('ship', x, y, side, angle=angle))
    dx, dy = shift
    _outline(v, a+side*dx, b+side*dy, w, h, color, 3.5)
    return a, b, w, h


def fig06(v):
    blue, teal, gold, purple, ink = v.blue, v.teal, v.gold, v.violet, v.ink
    v.group('foreground')
    v.section(32, 45, '(a)  Foreground feedback', blue)
    v.t(987, 45, 'one grid · stride 4', 27, True, blue, 'end')
    v.line([(1012, 29), (1012, 532)], v.light)
    v.stack(43, 165, 101, 119, blue, 3)
    _label(v, 93, 322, 'Y · 96', blue, True)
    v.arrow([(144, 224), (252, 224)], blue)
    v.circle(175, 224, 7, blue)
    v.arrow([(175, 224), (175, 110), (570, 110), (570, 198)], blue)
    _label(v, 375, 89, 'Y', blue)
    v.stack(254, 167, 106, 115, blue, 4)
    _label(v, 309, 322, 'F₄ logits', blue, True)
    _label(v, 309, 144, '3×3→64 · 1×1→4', blue)
    v.arrow([(360, 224), (439, 224)], blue)
    v.circle(396, 224, 7, blue)
    v.op(464, 224, 'σ', blue, 24)
    v.arrow([(488, 224), (545, 224)], blue)
    v.op(570, 224, 'C', blue, 25)
    _label(v, 570, 283, '100', blue, True)
    v.arrow([(595, 224), (662, 224)], blue)
    v.stack(664, 182, 77, 84, blue, 3)
    _label(v, 695, 304, '96 → 80', blue)
    v.line([(741, 224), (786, 224)], blue, 3)
    v.circle(786, 224, 7, blue)
    for y, color, count, name in [(149, blue, 2, 'o, q_det'), (328, blue, 4, 'δx, δy, t_w, t_h')]:
        v.arrow([(786, 224), (786, y), (852, y)], color)
        v.stack(856, y-41, 91, 81, color, count)
        _label(v, 883, y+68, name, color, True)
    v.group('pixelshuffle')
    v.arrow([(396, 224), (396, 350), (183, 350), (183, 402)], purple)
    cols = [blue, purple, teal, gold]
    for i, col in enumerate(cols):
        _kernel(v, 85+i*65, 435, 2, 52, col)
    _label(v, 183, 498, '4×(S/4)²', purple)
    v.arrow([(316, 435), (527, 435)], purple)
    _label(v, 423, 402, 'PixelShuffle₂', purple)
    for i in range(4):
        for j in range(4):
            c = cols[(j%2)*2+i%2]
            v.rect(534+i*23, 389+j*23, 23, 23, v.tint(c,.32), c, 1.9)
    _label(v, 581, 515, '1×(S/2)²', purple)
    v.t(695, 447, 'auxiliary logits', 28, True, v.gray, 'start')
    v.t(695, 485, 'ignored for boxes', 26, False, v.gray, 'start')

    v.group('local-vote')
    v.section(1036, 45, '(b)  Per-view vote', blue)
    v.t(1768, 45, 'schematic', 26, True, v.gray, 'end')
    v.photo('ship', 1041, 104, 267)
    v.grid(1041, 104, 267, 267, 9, 9, '#91A4AF', 1.8)
    _outline(v, 1130, 193, 89, 89, v.lemon, 4)
    for j in range(3):
        for i in range(3):
            v.circle(1144.8+i*29.666, 207.8+j*29.666, 7 if i==j==1 else 4.5,
                     v.lemon if i==j==1 else v.white, ink, 2)
    v.arrow([(1319, 238), (1464, 238)], blue)
    _label(v, 1391, 171, 'top 192', blue, True)
    _label(v, 1391, 208, 'IoU ≥ 0.45', blue)
    a,b,w,h = _vote_photo(v, 1476, 104, 267, (0,0), v.mint)
    for dx,dy in [(13, -12),(-15, 14)]:
        _outline(v, a+dx, b+dy, w, h, v.lemon, 2.6, '9 7')
    _label(v, 1175, 405, '3×3 max on o', blue, True)
    _label(v, 1175, 443, 'rank · σ(2o) · σ(q_det)')
    _label(v, 1609, 405, '3×3 neighbour vote', blue, True)
    _label(v, 1609, 443, 'σ(o)³ σ(q_det)² IoU²')
    _label(v, 1397, 506, 'score ≥ 0.005 · inverse rotate / rescale → 800²', v.gray)
    v.line([(32, 554), (1768, 554)], v.light)
    v.line([(1012, 576), (1012, 948)], v.light)

    v.group('cross-view')
    v.section(32, 595, '(c)  Cross-view vote', blue)
    v.t(986, 595, 'NMS 0.52 · top 100 / view', 26, True, blue, 'end')
    for i,(angle,dx,dy) in enumerate([(0,-.035,.032),(90,.035,-.02),(180,.012,-.034),(270,-.025,.034)]):
        x=40+i*151
        _vote_photo(v, x, 683, 137, (dx,dy), v.lemon, angle)
        _label(v, x+68, 652, str(angle)+'°', blue)
    v.arrow([(644, 752), (740, 752)], blue)
    a,b,w,h = _vote_photo(v, 751, 646, 210, (0,0), v.mint)
    for d in [-10, 9]:
        _outline(v, a+d, b-d*.6, w, h, v.lemon, 2.3, '8 6')
    _label(v, 358, 865, 'anchors · cross-view NMS 0.48', blue, True)
    _label(v, 366, 915, '≤ 1 vote per view per cluster · coordinates weighted by s^1.5')
    _label(v, 855, 889, 'fuse ≥ 0.005', blue)
    v.t(855, 925, 'merge input ≥ 0.02', 26, True, blue)

    v.group('pair-vote')
    v.section(1036, 595, '(d)  Pair · box merge', blue)
    v.t(1768, 595, 'schematic', 26, True, v.gray, 'end')
    for k, y, shift, col in [(1,641,(-.025,.04),v.mint),(2,799,(.035,-.025),v.lemon)]:
        _label(v, 1072, y+68, 'D'+'₁₂'[k-1], blue, True)
        _vote_photo(v, 1120, y, 140, shift, col)
        v.line([(1260,y+70), (1364,y+70),(1364,790)], blue, 3)
    v.arrow([(1364,790), (1490,790)], blue)
    v.circle(1364,790,6.8,blue)
    _label(v, 1377, 677, 'IoU ≥ 0.53', blue, True)
    _label(v, 1435, 751, 's ≥ 0.02', blue)
    _vote_photo(v, 1505, 640, 245, (0,0), v.mint)
    _label(v, 1628, 922, 'B [N,5] · N ≤ 100', blue, True)
    v.t(1275, 899, '0.8·mean + 0.2·max', 25.5, False, ink, 'start')



def _fleet(v, x, y, s):
    # Adjacent reference centers mirror the labels used for the token diagram;
    # the inputs to the actual query are main detections, never annotations.
    rows = [v.bbox(p) for p in v.neighbors('fleet', x, y, s)]
    u,w,a,b = rows[0]
    cx,cy = u+a/2,w+b/2
    centers = [(r+t/2,l+h/2) for r,l,t,h in rows]
    dist = lambda p: ((p[0]-cx)/a)**2 + ((p[1]-cy)/b)**2
    return [p for p in sorted(centers, key=dist)[:7] if dist(p)<16]


def fig07(v):
    teal, gold, purple, ink = v.teal, v.gold, v.violet, v.ink
    v.group('sampled-query')
    v.section(32, 45, '(a)  Image evidence', purple)
    _label(v, 888, 45, 'B at inference · GT proxy shown', v.gray)
    v.section(1541, 45, '(c)  Mean', purple)
    v.line([(1517, 25), (1517, 941)], v.light)
    x0,y0,size = 36,92,242
    hull = v.photo('sea', x0, y0, size)
    bx,by,bw,bh = v.bbox(hull)
    cx,cy = bx+bw/2,by+bh/2
    _outline(v, bx, by, bw, bh, v.mint, 3)
    for rad in (.76,1.30):
        _outline(v, cx-rad*bw, cy-rad*bh, 2*rad*bw, 2*rad*bh, v.lemon, 2.7)
    _label(v, 158, 368, 'GT box · schematic', v.gray)
    v.arrow([(283, 196), (336, 196)], purple)
    a,b,s = 345,126,144
    v.rect(a, b, s, s, v.white, ink)
    # Normalized annulus drawn from the same Chebyshev radii as the code.
    for right, fill in [(1.30, v.tint(gold,.35)), (.76, v.white)]:
        m=s*right/2.8
        v.rect(a+s/2-m,b+s/2-m,2*m,2*m,fill,gold,2)
    v.grid(a,b,s,s,8,8,v.tint(gold,.66),1.8)
    _label(v, 417, 96, '2.8w × 2.8h', gold, True)
    _label(v, 419, 307, '0.76 ≤ r∞ ≤ 1.30', gold)
    _label(v, 451, 359, 'x · ln(1+8x) · ring-normalised', ink)
    v.arrow([(490,196), (528,196)], purple)
    _label(v, 819, 95, '3×3/s2 · GN4 · SiLU', purple, True)
    for i,(x,side,label,end) in enumerate([(530,100,'3×32²',673),(675,88,'16×16²',802),
                                            (805,75,'24×8²',924),(927,63,'32×4²',1028),
                                            (1031,51,'40×2²',1162)]):
        v.stack(x,196-side/2,side,side,purple,3)
        _label(v, x+side/2, 277, label, purple)
        v.arrow([(x+side,196),(end,196)], purple, size=16)
    _label(v, 1122, 155, '160', purple)
    v.op(1188,196,'C',purple)
    _label(v, 1239, 155, '163', purple, True)
    v.arrow([(1211,196),(1291,196)], purple)
    _cells(v,1295,172,15,48,[purple]*7)
    _label(v, 1347, 121, 'Linear · LN · SiLU', purple)
    _label(v, 1348, 260, 'h · 64', purple, True)
    v.arrow([(1188,310), (1188,220)], teal)
    _label(v, 1028, 337, 'g = [ln(w/28), ln(h/28), logit(d)/3]', teal)
    v.line([(32, 397),(1380,397)],v.light)
    v.group('neighbor-references')
    v.section(32, 440, '(b)  Neighbour attention', purple)
    fx,fy,ss = 34,487,362
    v.photo('fleet',fx,fy,ss)
    centers = _fleet(v,fx,fy,ss)
    colors = [v.lemon,v.mint,'#F993BF','#92B8FF','#F4A261','#D3AEF6','#F0F1A0']
    def marker(x,y,i):
        s=7
        if i in (1,4):
            v.rect(x-s,y-s,2*s,2*s,colors[i],ink,2)
        elif i in (2,5):
            s=9
            v.poly([(x,y-s),(x+s,y),(x,y+s),(x-s,y)],colors[i],ink,2)
        else:
            v.circle(x,y,9.5 if not i else 7.5,colors[i],ink,2)
        if i>=4:
            v.circle(x,y,3.1,ink)
    for i,(x,y) in enumerate(centers):
        marker(x,y,i)
    _label(v, 214, 885, 'GT centres · schematic', v.gray)
    _label(v, 214, 925, 'self + ≤6 neighbours', purple, True)
    # Schematic token matrix. Values are not predictions or feature magnitudes.
    tx,ty,d=473,566,22
    _label(v, tx+99, 509, '7×9 tokens', purple, True)
    _label(v, tx+35, 543, 'g', teal)
    _label(v, tx+134, 543, 'relation', purple)
    v.rect(tx,ty,d*3,d*7,v.tint(teal,.22),'none')
    v.rect(tx+3*d,ty,d*6,d*7,v.tint(purple,.17),'none')
    v.rect(tx+3*d,ty,d*6,d,v.white,'none')
    for i in range(6):
        v.circle(tx+d*(3.5+i),ty+d/2,3.4,v.white,v.gray,2)
    for i in range(len(centers)):
        marker(tx-17,ty+d*(i+.5),i)
    v.grid(tx,ty,d*9,d*7,9,7,ink,1.9)
    v.line([(tx+3*d,ty),(tx+3*d,ty+7*d)],teal,4.3)
    _label(v, 565, 759, 'self relation = 0', v.gray)
    _label(v, 565, 800, 'normalised distance < 4', v.gray)
    v.arrow([(678,643),(763,643)], purple)
    _label(v, 731, 610, 'MLP', purple, True)
    _cells(v, 765, 582, 35, 17.4,[purple,purple,teal,teal,teal,teal,teal],True)
    _label(v, 778, 746, '9→32→48', purple)
    v.line([(800,643),(845,643)],purple,3)
    v.circle(845,643,7,purple)
    for y,lab,c in [(599, 'K · 7×16', purple), (793,'V · 7×32', teal)]:
        v.arrow([(845,643),(845,y),(884,y)],c,size=17)
        _cells(v,886,y-52.5,54,15,[c]*7,True)
        _label(v, 914, y-89 if y<700 else y+89, lab, c, True)
    v.group('weighted-context')
    v.arrow([(1400,196),(1471,196),(1471,479)],purple)
    v.arrow([(1427,196),(1427,369),(1027,369),(1027,469)],purple)
    v.circle(1427,196,7.6,purple)
    _label(v, 926, 444, 'Linear→16', purple)
    _cells(v,989,474,19,31,[purple]*4)
    v.arrow([(1027,505),(1027,572)],purple)
    v.arrow([(940,599),(1001,599)],purple)
    v.op(1027,599,'×',purple,25)
    _label(v, 1027, 658, 'dot / 4', purple, True)
    v.arrow([(1052,599),(1227,599)],purple)
    _label(v, 1137, 545, 'masked', purple)
    _label(v, 1137, 575, 'softmax', purple)
    _cells(v,1231,546.5,50,15,[purple]*7,True)
    _label(v, 1256, 681, 'weights · 7', purple)
    v.arrow([(1281,599),(1344,599),(1344,704)],purple)
    v.arrow([(940,793),(1344,793),(1344,757)],teal)
    v.op(1344,730,'×',purple,25)
    v.arrow([(1370,730),(1443,730)],purple)
    v.op(1471,730,'Σ',purple,25)
    v.arrow([(1471,705),(1471,529)],purple)
    _label(v, 1404, 846, 'context · 32', purple, True)
    v.op(1471,504,'C',purple,24)
    v.arrow([(1447,504),(1194,504)],purple)
    _label(v, 1314, 424, '[h, context] · 96', purple)
    v.op(1166,504,'σ',purple)
    _label(v, 1092, 504, 'p_k', purple, True)
    v.arrow([(1142,504),(1116,504)],purple,size=16)
    _label(v, 1279, 464, 'Linear→48 · SiLU · Linear→1', purple)
    _label(v, 655, 862, 'geometry 3 + relation 6', purple, True)
    _label(v, 701, 914, '|Δx|, |Δy|, ln(w_j/w_i), ln(h_j/h_i), IoU, Δd', purple)
    v.group('probability-mean')
    for i,sub in enumerate('₁₂₃'):
        x,y=1542+10*i,140+86*i
        v.rect(x,y,193,104,v.tint(purple,.07+.07*i),purple,2.5,5)
        _label(v,x+96,y+47,'Q'+sub+'   910'+str(i+1),purple,True)
    v.arrow([(1655,416),(1655,492)],purple)
    v.op(1655,527,'μ',purple,34)
    v.arrow([(1655,562),(1655,658)],purple)
    _cells(v,1585,664,20,39,[purple]*7)
    _label(v,1655,751,'p [N]',purple,True)
    _label(v,1655,829,'scoring only',v.ink,True)
