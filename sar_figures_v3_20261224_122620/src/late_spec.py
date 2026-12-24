"""Editable geometry for the large-ship, rule, supervision and balance sheets.

Coordinates are in the native 1800-unit design space. The spec writer normalises
them before layout. Branch sources and return paths are explicit in the graph.
"""


def fig12(f):
    # Two rows, two shared models. Front and back ports remain independent.
    f.n('I', 58, 400, 86, 110, 'I', 'image_tile', 'input', primary=True)
    f.dot('split', 121, 400)
    f.e('I', 'split', style='line')
    f.n('DL_note', 425, 42, 528, 42,
        'wide · structure = D₁ · own EMA weights', 'plain')
    f.n('ML_note', 1155, 42, 610, 42,
        'longmask · structure = M₁ · own EMA weights', 'plain')
    f.n('DL', 415, 400, 180, 584, 'Dᴸ\n24,831,154', 'detector', 'large_det',
        primary=True, repeat='↻ 8 views per group')
    f.n('ML', 1155, 400, 184, 584, 'Mᴸ\n25,812,231', 'mask_net', 'large_mask',
        primary=True, repeat='↻×4 rot')
    f.n('cat', 1652, 400, 262, 66, 'old + low (list concat)', 'list_concat')
    for key, y, offset, sizes in [('old', 204, -1, '384, 512'), ('low', 596, 1, '256, 320')]:
        view, vote, filt, chip = [a+'_'+key for a in ('views', 'vote', 'filter', 'chip')]
        tag, proj, j, masks = [a+'_'+key for a in ('I', 'proj', 'split', 'masks')]
        f.n(view, 223, y, 146, 150, key.upper() + ' ·\n' + sizes + '\n× R4', 'view_stack', 'large')
        f.n(vote, 610, y, 158, 116, 'lattice +\ncross-view\nvote → 800²', 'op', 'rule')
        f.n(filt, 793, y, 154, 174, 'long box:\nL ≥ 110 and\nbox area\n≥ 5500 ·\ntop 16')
        f.n(tag, 967, y+offset*85, 50, 40, 'I', 'port_tag', 'input')
        f.n(chip, 967, y, 130, 82, '5×160²\nchip', 'resample', 'large')
        f.n(proj, 1356, y, 154, 154, 'σ(A)\nprojected at\n(−½, −½) ·\nU ≥ 0.12')
        f.dot(j, 1453, y)
        f.n(masks, 1716, y, 136, 128, 'd, box, U,\nq₀, Q,\n2 masks', 'tag', 'large')
        f.e('split', view, via=[(121, y)])
        f.e(view, 'DL', via=[(309, y)])
        f.e('DL', vote, via=[(519, y)])
        f.e(vote, filt)
        f.e(filt, chip)
        f.e(tag, chip, 'SN' if offset < 0 else 'NS', style='port')
        f.e(chip, 'ML', via=[(1048, y)])
        f.e('ML', proj, via=[(1262, y)])
        f.e(proj, j, style='line')
        for branch, label, dy in [('main', 'A > 0.28\n→ main', -84), ('alt', 'A > 0.50\n→ alt', 84)]:
            name = branch+'_'+key
            f.n(name, 1545, y+dy, 128, 112, label+'\n≥ 2800 px', 'op', 'large')
            f.e(j, name, via=[(1453, y+dy)])
            f.e(name, masks, via=[(1626, y+dy), (1626, y+dy/2)])
        f.e(masks, 'cat', 'SN' if offset < 0 else 'NS',
            via=[(1716, y-offset*98)], label=key, at=(1750, y-offset*111))
    f.n('isolation', 900, 786, 1720, 46,
        'no CandidateQuery · no Boundary head · no input from main boxes', 'plain')
    f.n('replicates', 900, 845, 1720, 54,
        'repeat runs r1–r3 use separate weights and are evaluated separately (not an ensemble)', 'note')


def fig13(f):
    # The current row chooses a comparison set. The two sets are deliberately
    # exposed, and the alternative path joins only at the final ranking.
    f.n('base', 152, 180, 258, 154,
        'base rows ·\ncalibrated main\n+ alternates', 'instance_list', 'main_mask')
    f.n('large', 123, 560, 206, 148,
        'old + low ·\nlarge candidates', 'instance_list', 'large')
    f.n('area', 340, 560, 170, 152, 'main mask\n(A > 0.28)\narea ≥ 4200', 'op', 'large')
    f.n('side', 544, 560, 168, 152, 'mask bbox\nlong side\n≥ 110', 'op', 'large')
    f.n('agree', 780, 560, 238, 152,
        'J = IoU(mask bbox,\nprompt box)\n≥ 0.25', 'op', 'large')
    f.n('score', 434, 734, 814, 98,
        'sᴸ = min(0.999, d^0.58·q₀^0.34·U^1.25·(0.35 + 0.65Q)·(0.5 + 0.5J))', 'op', 'large')
    f.n('sort', 817, 363, 216, 114, 'sort all rows\nby score ↓', 'merge')
    f.e('base', 'sort', 'EN', [(817, 180)])
    for source, target in [('large', 'area'), ('area', 'side'), ('side', 'agree')]:
        f.e(source, target)
    f.e('agree', 'score', 'SN', [(780, 662)])
    f.e('score', 'sort', 'ES', [(922, 734), (922, 459), (817, 459)])
    f.dot('compare', 982, 363)
    f.e('sort', 'compare', style='line')
    for key, y, d, title, text in [
        ('all', 143, -1, 'kept (all)', 'new large main → compare with\nkept (all)'),
        ('main', 585, 1, 'kept large mains', 'main row → compare with\nkept large mains only')
    ]:
        f.n(key, 1254, y, 238, 88, title, 'instance_list', 'data')
        f.e('compare', key, via=[(982, y)])
        f.n(key+'_note', 1254, y+89*d, 424, 76, text, 'plain')
    f.n('rule', 1254, 363, 245, 126, 'max mask IoU\n> 0.60 → drop', 'op', 'rule')
    f.e('all', 'rule', 'SN')
    f.e('main', 'rule', 'NS')
    f.n('asym', 529, 126, 446, 58, 'no second dedup among main rows', 'note')
    f.dot('accepted', 1432, 363)
    f.e('rule', 'accepted', style='line')
    f.n('alt', 1627, 586, 310, 154,
        'kept large main + distinct\nnon-empty 0.50 mask\n→ alt at 0.07·sᴸ', 'op', 'large')
    f.n('top', 1636, 363, 266, 92, 'sort → top 100', 'op', 'rule', primary=True)
    f.n('result', 1636, 143, 216, 110, 'merged', 'instance_list', 'data', primary=True)
    f.e('accepted', 'top')
    f.e('accepted', 'alt', 'SN', [(1432, 452), (1506, 452)])
    f.e('alt', 'top', 'NS', [(1694, 452)])
    f.e('top', 'result', 'NS')
    f.n('level', 900, 842, 1720, 60, 'level = 1 (0.28 main / 0.50 alt) · boost = 0', 'plain')


def fig14(f):
    # Scores and contour pixels occupy disjoint panels.
    f.g('shore', 12, 12, 1002, 888, '(a)  shore: combined')
    f.g('complete', 1020, 12, 1788, 888, '(b)  complete: large_rim')
    f.n('rows', 235, 87, 254, 48, 'rows sorted by s ↓')
    f.n('eligible', 235, 206, 228, 112, 's ≥ 0.20 ?', 'diamond')
    f.n('skip', 161, 338, 130, 54, 'keep s')
    f.n('tag', 711, 96, 330, 50, 'coverage, not IoU', 'tag', 'large')
    f.n('share', 711, 206, 546, 66, 'r = max |M ∩ Mₖ| / |M| over comparison set')
    f.n('adjust', 711, 300, 466, 54, 'r > 1/3 → s ×= max(0.15, 1 − r)')
    f.n('short', 711, 448, 536, 176, '0.20 ≤ s < 0.50 and\nbox long side < 110 ?', 'diamond')
    f.n('local', 711, 651, 552, 172, 'local gray test\n'
        'enough pixels: σ_bg > 60 and\n'
        '(μ_fg − μ_bg)/(σ_bg + 8) < 0.90 → ×0.85\n'
        'otherwise: < 256 px, σ_fg < 40, long+1\n'
        '< 2·(short+1) of min-area rect → ×0.80', 'op', 'rule', primary=True)
    f.n('qualify', 283, 651, 222, 108, 's ≥ 0.30 ?', 'diamond')
    f.n('add', 381, 771, 310, 46, 'add M to comparison set')
    f.n('next', 125, 771, 134, 46, 'next row')
    f.n('done', 205, 850, 323, 48, 're-sort · no row deleted', 'tag', 'main_mask')
    f.n('modes', 626, 843, 487, 72,
        'overlap mode: coverage step only\nno coast label or land mask is used', 'plain')
    f.e('rows', 'eligible', 'SN')
    f.e('eligible', 'skip', 'SN', [(235, 286), (161, 286)], 'no', (267, 283))
    f.e('eligible', 'share', label='yes', at=(392, 183))
    f.e('share', 'adjust', 'SN')
    f.e('adjust', 'short', 'SN')
    f.e('short', 'local', 'SN', label='yes', at=(752, 546))
    f.e('short', 'qualify', 'WN', [(283, 448)], 'no', (366, 430))
    f.e('local', 'qualify', 'WE')
    f.e('qualify', 'add', 'SN', [(283, 729)], 'yes', (326, 727))
    f.dot('continue', 125, 651)
    f.e('qualify', 'continue', 'WE', label='no', at=(148, 627), style='line')
    f.e('skip', 'continue', 'SN', [(125, 397)], style='line')
    f.e('continue', 'next', 'SN')
    f.e('add', 'next', 'WE')
    f.e('next', 'eligible', 'WW', [(34, 771), (34, 206)])
    f.e('next', 'done', 'SN', [(125, 813)])
    for grid, x, y, desc, cap_y, h in [
        ('M', 1214, 183, 'M (s ≥ 0.30,\narea a ≥ 4200)', 368, 78),
        ('W', 1592, 183, 'W: s < 0.30 · IoU ≥ 0.68 ·\n0.76a ≤ |W| ≤ 1.45a ·\nlargest · |W| > a', 368, 104),
        ('D', 1214, 556, 'Dilate₃ₓ₃(M)', 714, 58),
        ('R', 1592, 556, 'M′ = M ∪ (W ∩ Dilate₃ₓ₃(M))', 714, 58)
    ]:
        f.n(grid, x, y, 240, 240, '', 'rim_grid', 'main_mask', variant=grid)
        f.n(grid+'_desc', x, cap_y, 362, h, desc, 'plain')
    f.n('local_note', 1404, 780, 730, 48,
        'local operator schematic — cell counts are not ship areas', 'plain')
    f.n('parent', 1404, 844, 724, 70,
        "score and order unchanged;\nW need not share M's parent or branch", 'note')


def fig15(f):
    # All links in these five trees denote training supervision, never data flow.
    f.n('only', 900, 44, 1764, 58,
        'training only — not part of online inference', 'tag', 'rule', primary=True)
    f.g('scalenet', 18, 96, 624, 544)
    f.g('candidate', 644, 96, 1122, 544)
    f.g('support', 1142, 96, 1782, 544)
    f.g('boundary', 18, 564, 624, 982)
    f.g('branch', 644, 564, 1782, 982, 'Large branch')
    f.n('D', 321, 162, 360, 86, 'ScaleNet (D₁, D₂)', 'detector', 'main_det', primary=True)
    f.n('d_loss', 321, 298, 558, 106,
        'centre focal + box loc + 0.5·quality BCE\n+ 0.5·(Dice + 5·BCE) [foreground map]')
    f.n('loc', 215, 448, 348, 132,
        'loc = 2(1 − IoU)\n+ 0.7·SmoothL1(offset)\n+ 0.8·SmoothL1(log size)', 'tag')
    f.n('quality', 502, 448, 200, 132, 'quality target\n= stopgrad(IoU)', 'tag')
    f.n('Q', 883, 162, 338, 86, 'CandidateQuery', 'small_net', 'query', primary=True)
    f.n('q_loss', 883, 298, 250, 106, 'BCE, soft label')
    f.n('soft_target', 883, 448, 430, 132,
        'clip((max GT IoU − 0.40)\n/ 0.50, 0, 1)', 'tag')
    f.n('M', 1462, 162, 428, 86, 'Support (M₁, M₂)', 'mask_net', 'main_mask', primary=True)
    f.n('m_loss', 1462, 298, 596, 106,
        '0.58·L_area + 0.42·L_vertex\n+ 0.12·quality BCE + 0.12·presence BCE')
    f.n('grid', 1326, 448, 324, 132,
        'per grid: 4·BCE\n+ Dice (positives)\n+ 0.42·boundary-band BCE', 'tag')
    f.n('bins', 1632, 448, 256, 132,
        'quality bins:\nσ((IoU − cut)/0.038),\ncut = 0.50 … 0.95', 'tag')
    f.n('E', 321, 684, 324, 88, 'Boundary (E)', 'small_net', 'boundary', primary=True)
    f.n('e_loss', 321, 852, 548, 132,
        'Dice + 5·BCE + 0.60·band BCE\n+ 0.32·squared Hellinger\n(edge distribution)')
    f.n('wide', 927, 666, 274, 84, 'wide: from D₁', 'detector', 'large_det', primary=True)
    f.n('d_recipe', 927, 850, 512, 206,
        '1600 steps · batch 8 ·\nsampling large 23% / long 17% /\nwhole image 20% / regular 40%', 'op', 'large')
    f.n('longmask', 1486, 663, 408, 112, 'longmask: from M₁', 'mask_net', 'large_mask', primary=True)
    f.n('m_recipe', 1486, 771, 548, 72,
        '1000 steps · batch 16 ·\nrepeated long positives', 'op', 'large')
    f.n('extra', 1486, 896, 548, 122,
        'extra positive loss: 0.64·asymmetric Tversky\n(miss 0.72 / spill 0.28) + 0.075·two-axis\nmax-projection (under 1 / over 0.42)', 'tag')
    for start, end in [('D', 'd_loss'), ('Q', 'q_loss'), ('M', 'm_loss'), ('E', 'e_loss'),
                       ('q_loss', 'soft_target'), ('wide', 'd_recipe'),
                       ('longmask', 'm_recipe'), ('m_recipe', 'extra')]:
        f.e(start, end, 'SN', style='train')
    for start, end, x in [('d_loss', 'loc', 215), ('d_loss', 'quality', 502),
                          ('m_loss', 'grid', 1326), ('m_loss', 'bins', 1632)]:
        f.e(start, end, 'SN', [(x, 367)], style='train')


def fig16(f):
    # Alternative recipes are configuration rows. The independent branch has
    # its own path into fusion, with no edge from main boxes into that branch.
    entries = [
        ('pair', 'D₁ + D₂', 'ALL×R4', 'M₁ + M₂', 'adapt_diagonal', '171.11 M'),
        ('mono', 'D₁', 'ALL×R4', 'M₁', 'adapt_diagonal', '101.47 M'),
        ('dual2', 'D₁', 'ALL × {0°, 90°}', 'M₁', 'plain', '101.47 M'),
        ('native', 'D₁', '800×R4', 'M₁', 'plain', '101.47 M'),
    ]
    for i, (key, det, views, mask, geometry, size) in enumerate(entries):
        y = 111 + 151*i
        f.g('row_'+key, 18, y-66, 1154, y+66)
        if key == 'pair':
            f.n(key, 104, y-33, 142, 42, key, 'plain', primary=True)
            f.n('pair_ref', 104, y+25, 140, 66, '= extra\nmain path', 'tag')
        else:
            f.n(key, 104, y, 142, 64, key, 'plain', primary=True)
        for kind, cx, shape, role, names in [
                ('detect', 258, 'detector', 'main_det', det),
                ('mask', 626, 'mask_net', 'main_mask', mask)]:
            if not i:
                l, r = names.split(' + ')
                f.n(key+'_'+kind+'1', cx-46, y, 60, 88, l, shape, role, primary=True)
                f.n(key+'_'+kind+'plus', cx, y, 26, 44, '+', 'plain')
                f.n(key+'_'+kind+'2', cx+46, y, 60, 88, r, shape, role, primary=True)
            else:
                f.n(key+'_'+kind, cx, y, 126, 88, names, shape, role, primary=True)
        f.n(key+'_views', 444, y, 204, 60, views, 'plain')
        f.n(key+'_decode', 816, y, 202, 76, geometry)
        f.n(key+'_qe', 1032, y-24, 196, 50, 'Q₁₋₃ + E', 'tag', 'query')
        f.n(key+'_params', 1032, y+31, 196, 48, size, 'plain', primary=True)
    f.n('shared', 579, 679, 960, 54, "main masks ×R4 · route 'extra'", 'plain', primary=True)
    f.n('selector', 1320, 153, 248, 130,
        'main recipe\n(1 of 4)', 'op', 'rule', primary=True)
    f.n('large', 1632, 153, 284, 130,
        'large branch\nOLD+LOW (Dᴸ, Mᴸ)', 'op', 'large', primary=True)
    f.n('combine', 1477, 348, 436, 114,
        'same fusion\n(level 1, boost 0)', 'merge', 'rule', primary=True)
    f.n('out', 1477, 541, 262, 112, 'COCO RLE', 'output_doc', 'output', primary=True)
    f.n('off', 1477, 679, 572, 60, 'shore: off · complete: off (all four)', 'note')
    f.e('selector', 'combine', 'SN', [(1320, 248)])
    f.e('large', 'combine', 'SN', [(1632, 248)])
    f.e('combine', 'out', 'SN')
    f.g('contrasts', 18, 748, 1782, 885)
    f.n('mono_compare', 900, 788, 1700, 52,
        'balance/mono vs speed: same parameters; speed adds combined + large_rim', 'plain')
    f.n('native_compare', 900, 845, 1700, 52,
        'balance/native vs infer.py native: same parameters; infer.py native adds combined + large_rim', 'plain')

