"""Scale competition, box voting and query panels, in native drawing units."""


def fig05(f):
    n, e, j, g = f.n, f.e, f.dot, f.g
    blue = 'main_det'
    n('x', 108, 440, 180, 115, 'x = I/255 ·\n1×S²', 'plane', blue)
    j('input_fork', 225, 440)
    e('x', 'input_fork', 'EW', style='line')
    n('norm', 108, 263, 192, 119, '3 × (x−mₖ)/sₖ\nImageNet\nmean/std', 'op', blue)
    n('stem', 108, 74, 192, 113, '7×7/s2 · BN ·\nReLU ·\nmaxpool/s2', 'op', blue)
    e('input_fork', 'norm', 'NE', [(225, 263)])
    e('norm', 'stem', 'NS')
    stages = [(335, 74, 182, 110, 'C₂\n256×200²'), (353, 217, 174, 96, 'C₃\n512×100²'),
              (371, 438, 166, 86, 'C₄\n1024×50²'), (389, 576, 158, 79, 'C₅\n2048×25²')]
    for k, (x, y, w, h, label) in enumerate(stages, 1):
        c, p, u, z, fork, d = (a+str(k) for a in ('C', 'project', 'align', 'Z', 'Z_fork', 'gate'))
        n(c, x, y, w, h, label, 'plane', blue)
        if k == 1:
            e('stem', c)
        if k != 4:
            xfork = 447 + 9*(k-1)
            j(c+'_fork', xfork, y)
            e(c, c+'_fork', style='line')
            ymid = (y+stages[k][1])/2
            e(c+'_fork', 'C'+str(k+1), 'SN', [(xfork, ymid), (stages[k][0], ymid)])
        n(p, 555, y, 125, 79, '1×1→96 ·\n3×3→96', 'op', blue)
        n(u, 708, y, 124, 79, 'identity' if k == 1 else 'bilinear\n→ S/4', 'op')
        n(z, 871, y, 146, 89, 'Z'+'₁₂₃₄'[k-1]+'\n96×200²', 'plane', blue)
        e(c+'_fork' if k != 4 else c, p)
        e(p, u)
        e(u, z)
        xgate = 1096 if k in (1, 4) else 1006
        ygate = (146, 277, 381, 507)[k-1]
        j(fork, xgate, y)
        e(z, fork, style='line')
        n(d, xgate, ygate, 102, 50, '1×1→1', 'op', blue)
        e(fork, d, 'SN' if k < 3 else 'NS')
        if k == 1:
            e(d, 'gates', 'SN')
        elif k == 4:
            e(d, 'gates', 'NS')
        else:
            e(d, 'gates', 'SW' if k == 2 else 'NW', [(xgate, 316 if k == 2 else 342)])
        if k < 3:
            e(fork, 'sum', 'EW', [(1368, y)], 'Zⱼ bypass' if k == 1 else '', (1263, 51) if k == 1 else None)
        else:
            e(fork, 'sum', 'ES', [(1552 if k == 3 else 1583, y)])
    n('backbones', 637, 653, 594, 41, 'R50 [3,4,6,3] (D₁, Dᴸ) · R101 [3,4,23,3] (D₂)', 'plain')
    n('gates', 1096, 329, 54, 75, 'ⓒ\n4', 'concat', blue)
    n('bias_add', 1185, 329, 52, 52, '⊕', 'mean_circle', blue)
    e('gates', 'bias_add')
    n('softmax', 1300, 329, 128, 108, 'softmax\nover 4\nscales')
    n('alpha', 1460, 329, 146, 82, 'α ·\n4×200²', 'plane', blue)
    e('bias_add', 'softmax')
    e('softmax', 'alpha')
    n('sum', 1499, 145, 198, 234, 'F = Σⱼ(0.8αⱼ\n+ 0.05)·Zⱼ', 'op', blue)
    e('alpha', 'sum', 'NS', [(1460, 275)])
    n('F', 1696, 145, 154, 90, 'F ·\n96×200²', 'plane', blue)
    e('sum', 'F')
    n('TF', 1696, 329, 160, 90, 'ⓒ\n[T, F] · 144', 'op', blue)
    e('F', 'TF', 'SN')
    n('projection', 1708, 532, 148, 135, '3×3→112 ·\nMix ·\n3×3→96', 'op', blue)
    n('Y', 1708, 692, 158, 108, 'Y ·\n96×200²', 'plane', blue)
    e('TF', 'projection', 'EN', [(1790, 329), (1790, 432), (1708, 432)])
    e('projection', 'Y', 'SN')

    # A matched pair of 1×1→4 tags carries the texture bias into the gate.
    n('texture', 165, 721, 299, 105, '[x, l, l−a, l−b, bright,\n|a−b|]\n6×S²', 'op', blue)
    e('input_fork', 'texture', 'SN', [(225, 640)])
    n('texture_conv', 515, 721, 349, 80, '3×3/s2→32 · 3×3→32 ·\n3×3/s2→48 · Mix', 'op', blue)
    n('T', 812, 721, 193, 85, 'T ·\n48×200²', 'plane', blue)
    e('texture', 'texture_conv')
    e('texture_conv', 'T')
    j('T_fork', 961, 721)
    e('T', 'T_fork', style='line')
    n('bias', 1185, 647, 140, 49, 'T · 1×1→4', 'tag', blue)
    e('T_fork', 'bias', 'NW', [(961, 647)])
    n('bias_port', 1185, 405, 140, 42, 'T · 1×1→4', 'tag', blue)
    e('bias_port', 'bias_add', 'NS')
    e('T_fork', 'TF', 'SS', [(961, 763), (1611, 763), (1611, 411), (1696, 411)])
    n('formula', 406, 889, 766, 142, 'l = ln(1+8x) · a = Avg₁ₓ₉(l) · b = Avg₉ₓ₁(l) ·\nbright = Avg₃(σ(2(l−1)))', 'note')

    g('mix', 814, 795, 1786, 985, 'Mix(c)')
    n('mix_input', 861, 931, 75, 49, 'input', 'plain')
    j('mix_fork', 915, 931)
    e('mix_input', 'mix_fork', style='line')
    chain = [('reduce', 1014, 135, '1×1→c/2'), ('local', 1143, 73, '3×3'),
             ('expand', 1250, 98, '1×1→c'), ('bn', 1355, 61, 'BN'), ('shuffle', 1466, 111, 'Shuffle₂'),
             ('res', 1582, 54, '⊕'), ('act', 1694, 97, 'SiLU')]
    prev = 'mix_fork'
    for name, x, w, label in chain:
        n('mix_'+name, x, 931, w, 54, label, 'mean_circle' if name == 'res' else 'op', blue)
        e(prev, 'mix_'+name)
        prev = 'mix_'+name
    e('mix_fork', 'mix_res', 'NN', [(915, 862), (1582, 862)])


def fig06(f):
    n, e, j, g = f.n, f.e, f.dot, f.g
    blue = 'main_det'
    g('heads', 12, 16, 752, 984, '(a)  heads')
    g('view', 768, 16, 1226, 984, '(b)  per-view decode')
    g('vote', 1242, 16, 1788, 547, '(c)  per-detector fusion')
    g('pair', 1242, 562, 1788, 984, '(d)  pair only')

    n('Y', 111, 251, 163, 113, 'Y ·\n96×(S/4)²', 'plane', blue)
    j('Y_split', 207, 251)
    e('Y', 'Y_split', style='line')
    n('foreground', 302, 251, 125, 98, '3×3→64 ·\n1×1→4', 'op', blue)
    n('F4', 470, 251, 162, 103, 'F₄ logits ·\n4×(S/4)²', 'plane', blue)
    e('Y_split', 'foreground')
    e('foreground', 'F4')
    j('fg_split', 570, 251)
    e('F4', 'fg_split', style='line')
    n('sigmoid', 616, 251, 46, 46, 'σ', 'mean_circle')
    n('cat', 695, 251, 57, 57, 'ⓒ', 'concat', blue)
    e('fg_split', 'sigmoid')
    e('sigmoid', 'cat')
    e('Y_split', 'cat', 'NN', [(207, 121), (695, 121)], 'Y', (450, 96))
    n('ch100', 629, 312, 70, 43, '100', 'plain')
    n('align', 571, 408, 307, 83, '3×3→96 · 3×3→80', 'op', blue)
    e('cat', 'align', 'SN', [(695, 343)])
    j('heads_split', 571, 511)
    e('align', 'heads_split', 'SN', style='line')
    for name, x, width, out, channels in [
            ('centre', 440, 173, 'o, q_det ·\n2×(S/4)²', '2'),
            ('box', 637, 193, 'δx, δy,\nt_w, t_h ·\n4×(S/4)²', '4')]:
        n(name, x, 612, 159, 90, '3×3→64 ·\n1×1→'+channels, 'op', blue)
        e('heads_split', name, 'WN' if name == 'centre' else 'EN', [(x, 511)])
        n(name+'_out', x, 785, width, 139, out, 'plane', blue)
        e(name, name+'_out', 'SN')
    n('shuffle', 177, 407, 228, 82, 'PixelShuffle₂')
    e('fg_split', 'shuffle', 'SN', [(570, 333), (177, 333)])
    n('fg_map', 177, 610, 216, 126, '1×(S/2)²', 'plane', 'rule')
    e('shuffle', 'fg_map', 'SN')
    n('train_note', 177, 785, 285, 133, 'training target only ·\nignored for boxes', 'tag')
    n('stride', 382, 931, 580, 63, 'one detection grid, stride 4', 'plain', blue, primary=True)

    n('repeat', 997, 105, 401, 56, '↻ per view (V views)', 'tag', blue)
    per_view = [('max', 201, 64, '3×3 local max on o'),
                ('top', 310, 62, 'top 192 by σ(2o)·σ(q_det)'),
                ('decode', 440, 106, 'centre = 4(g + 0.5 + δ) ·\nw,h = 28·exp(clip(t, −3, 3.5))'),
                ('vote', 590, 106, '3×3 neighbour vote: IoU ≥ 0.45,\nweight σ(o)³σ(q_det)²IoU²'),
                ('filter', 718, 62, 'score ≥ 0.005'),
                ('restore', 819, 62, 'inverse rotate / rescale → 800²'),
                ('view_nms', 923, 63, 'view NMS 0.52 · top 100')]
    per_detector = [('anchors', 95, 47, 'anchors: cross-view NMS 0.48'),
                    ('select', 165, 47, '≤ 1 vote per view per cluster'),
                    ('coords', 235, 47, 'coordinates weighted by s^1.5'),
                    ('cluster', 318, 76, 'score = (0.8·Σs/V + 0.2·s_anchor)·\n(0.7 + 0.3·IoU_w)'),
                    ('clip', 402, 47, 'x₂, y₂ + 1, clip to 800'),
                    ('cut', 472, 47, 'score ≥ 0.02')]
    for x, width, chain in [(997, 406, per_view), (1515, 491, per_detector)]:
        prev = None
        for name, y, h, text in chain:
            n(name, x, y, width, h, text, 'op', 'rule')
            if prev:
                e(prev, name, 'SN')
            prev = name
    n('note_V', 1515, 520, 510, 40, 'V = number of views (16 for ALL×R4)', 'plain')

    n('D1_list', 1385, 647, 202, 64, 'from D₁', 'box_list', 'data')
    n('D2_list', 1645, 647, 202, 64, 'from D₂', 'box_list', 'data')
    n('merge', 1515, 738, 493, 75, 'box merge: IoU ≥ 0.53 ·\n≤ 1 vote per detector', 'merge')
    for name, x in [('D1_list', 1385), ('D2_list', 1645)]:
        e(name, 'merge', 'SN', [(x, 690)])
    n('score', 1515, 819, 493, 44, 'score = 0.8·mean + 0.2·max')
    e('merge', 'score', 'SN')
    n('score_filter', 1383, 903, 218, 59, 'score ≥ 0.02')
    e('score', 'score_filter', 'SN', [(1383, 856)])
    n('B', 1647, 903, 239, 68, 'B [N,5], N ≤ 100', 'box_list', 'data')
    e('score_filter', 'B')
    n('mono', 1515, 958, 506, 40, 'mono: single list, same 0.02 filter', 'plain')


def fig07(f):
    n, e, j, g = f.n, f.e, f.dot, f.g
    violet = 'query'
    g('image', 11, 13, 1568, 394, '(a)  image branch')
    g('memory', 11, 409, 1568, 983, '(b)  neighbour attention')
    g('ensemble', 1582, 13, 1788, 983, '(c)')
    n('input', 143, 81, 238, 43, 'I + box (w, h, d)', 'plain')
    n('I', 41, 173, 38, 44, 'I', 'port_tag', 'data')
    n('crop', 181, 173, 205, 137, 'crop 2.8w ×\n2.8h · w,h ≥ 2 ·\nbilinear ·\nreflect border', 'op', violet)
    e('I', 'crop', style='port')
    n('image', 368, 173, 121, 126, '3×32²', 'plane', violet)
    e('crop', 'image')
    n('ring', 108, 314, 108, 108, '', 'ring', violet)
    n('ring_fields', 429, 307, 491, 127, 'x · ln(1+8x) · ring-normalised\n0.76 ≤ r∞ ≤ 1.30 · σ = √(var + 0.04)', 'plain')
    n('block', 715, 64, 474, 55, '3×3/s2 · GN4 · SiLU', 'plain', violet, primary=True)
    prev = 'image'
    for i, (x, w, h, label) in enumerate([(517, 130, 119, '16×16²'), (666, 120, 103, '24×8²'),
                                           (805, 111, 87, '32×4²'), (939, 109, 70, '40×2²')], 1):
        name = 'cnn'+str(i)
        n(name, x, 173, w, h, label, 'plane', violet)
        e(prev, name)
        prev = name
    n('flatten', 1066, 173, 99, 82, 'flatten\n160', 'op', violet)
    e(prev, 'flatten')
    n('g', 953, 280, 462, 59, 'g = [ln(w/28), ln(h/28), logit(d)/3]', 'op')
    n('cat', 1169, 173, 55, 55, 'ⓒ', 'concat', violet)
    e('g', 'cat', 'NS', [(1169, 224)])
    e('flatten', 'cat')
    n('channels', 1169, 98, 78, 44, '163', 'plain')
    n('query', 1294, 173, 153, 95, 'Linear→64 ·\nLN · SiLU', 'op', violet)
    n('h', 1436, 173, 92, 94, 'h · 64', 'vector', violet)
    e('cat', 'query')
    e('query', 'h')
    j('h_split', 1502, 173)
    e('h', 'h_split', style='line')

    n('tokens', 182, 636, 253, 197, '', 'tokens', violet)
    n('token_size', 182, 493, 279, 55, '7×9 tokens', 'plain', violet, primary=True)
    n('token_meta', 268, 801, 469, 91, 'self + ≤6 neighbours,\nnormalised centre distance < 4', 'plain')
    n('token_layout', 788, 913, 1492, 104, 'geometry 3 + relation 6: |Δx|, |Δy|, ln(w_j/w_i), ln(h_j/h_i), IoU, Δd ·\nself relation = 0 · invalid masked', 'note')
    n('mlp', 424, 636, 166, 104, 'MLP\n9→32→48', 'op', violet)
    e('tokens', 'mlp')
    j('kv_split', 538, 636)
    e('mlp', 'kv_split', style='line')
    n('K', 669, 578, 165, 82, 'K · 7×16', 'vector', violet)
    n('V', 669, 758, 165, 82, 'V · 7×32', 'vector', violet)
    e('kv_split', 'K', 'NW', [(538, 578)])
    e('kv_split', 'V', 'SW', [(538, 758)])
    n('project', 858, 480, 161, 65, 'Linear→16', 'op', violet)
    e('h_split', 'project', 'SN', [(1502, 354), (858, 354)])
    n('dot', 858, 578, 129, 63, 'dot / 4')
    e('project', 'dot', 'SN')
    e('K', 'dot')
    n('softmax', 1048, 578, 205, 65, 'masked softmax')
    e('dot', 'softmax')
    n('weights', 1258, 578, 167, 81, 'weights · 7', 'vector', violet)
    e('softmax', 'weights')
    n('mul', 1258, 691, 56, 56, '⊗', 'mean_circle', violet)
    e('weights', 'mul', 'SN')
    e('V', 'mul', 'ES', [(1258, 758)])
    n('sum', 1366, 691, 107, 84, 'Σ over\ntokens')
    e('mul', 'sum')
    n('context', 1497, 691, 111, 107, 'context\n· 32', 'vector', violet)
    e('sum', 'context')
    n('cat_head', 1528, 480, 54, 54, 'ⓒ', 'concat', violet)
    e('h_split', 'cat_head', 'EN', [(1528, 173)])
    e('context', 'cat_head', 'NS', [(1528, 552)])
    n('head_ch', 1380, 435, 225, 40, '[h, context] · 96', 'plain')
    n('head', 1323, 489, 306, 66, 'Linear→48 · SiLU ·\nLinear→1', 'op', violet)
    e('cat_head', 'head', 'WE', [(1481, 480)])
    n('sigmoid', 1092, 489, 55, 55, 'σ', 'mean_circle')
    e('head', 'sigmoid', 'WE')
    n('per_model', 997, 489, 78, 51, 'p_k', 'tag', 'data')
    e('sigmoid', 'per_model', 'WE')

    n('independent', 1685, 120, 184, 91, 'independent\nweights', 'plain')
    n('Q', 1685, 279, 175, 180, '', 'stack3', violet, cards=['Q₁ 9101', 'Q₂ 9102', 'Q₃ 9103'])
    n('mean', 1685, 502, 80, 80, 'μ', 'mean_circle', violet)
    e('Q', 'mean', 'SN')
    n('p', 1685, 691, 143, 103, 'p [N]', 'vector', 'data')
    e('mean', 'p', 'SN')
    n('scoring', 1685, 863, 168, 145, 'p →\nscoring only', 'note')

