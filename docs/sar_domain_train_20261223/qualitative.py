"""Private same-window SAR instance panels from closed COCO predictions.

The PNG, PDF and case log contain local data. Use a private output directory.
Giving an existing transfer profile as --fit produces a marked preview.
"""
import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pycocotools import mask as mu

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'sar_transfer_20261223'))
import external_test as ext
from assess import area, digest, save

MODELS = ('cat', 'native_base', 'fit')
TITLES = {'ssdd': 'PSeg-SSDD', 'rsdd': 'Instance-RSDD'}
GROUPS = {'inshore': '近岸', 'offshore': '离岸', 'GF-3': 'GF-3', 'TerraSAR-X': 'TerraSAR-X'}
INK, BODY, MUTED = '#102E42', '#264A5E', '#486477'
PAPER, HAIR, TEAL, RED = '#FFFFFF', '#D1E0E5', '#007A6D', '#AF3D2C'
GT, HIT, MISS, SPILL = '#65CEFF', '#26D9A9', '#FF577A', '#FFBE42'
S, W, H = 2, 1590, 1190
LEFT, CW, GAP, VIEW_H = 193, 331, 10, 175
FONT = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts'


def load_fit(file, db):
    sizes = {r['id']: (r['height'], r['width']) for r in db['images']}
    raw = file.read_bytes()
    pred = {}
    for line in raw.splitlines():
        d = json.loads(line)
        i, rows = d['image_id'], d['coco']
        assert i in sizes and i not in pred and len(rows) <= 100
        assert all(x['score'] >= y['score'] for x, y in zip(rows, rows[1:]))
        for r in rows:
            seg = r['segmentation']
            assert r['category_id'] == 1 and r['image_id'] == i and 0 <= r['score'] <= 1
            assert tuple(seg['size']) == sizes[i] and isinstance(seg['counts'], str)
        pred[i] = rows
    assert pred.keys() == sizes.keys()
    return pred, hashlib.sha256(raw).hexdigest()


def stats(gt, rows):
    # This is the exact same sorted, one-to-one assignment as external_test.
    pred, hits, false, missed = ext.instance(gt, rows)
    g, ng = area(gt)
    p, npix = area(pred)
    inter = int(mu.area(mu.merge([g, p], intersect=True))) if ng and npix else 0
    assert ng > 0 and 0 <= inter <= min(ng, npix)
    return dict(TP=len(hits), FP=len(false), FN=len(missed),
                omission=100 * (1-inter/ng), spill=100 * (1-inter/npix) if npix else None,
                fgIoU=100 * inter/(ng+npix-inter),
                f1=200 * len(hits)/(len(gt)+len(pred)))


def choose(db, folder, domain, gt, pred):
    picks = []
    for key, subset in ext.groups(folder, domain, db).items():
        records = []
        for image in subset['images']:
            i = image['id']
            if not gt[i] or not int(mu.area(mu.merge(gt[i]))):
                continue
            values = {k: stats(gt[i], pred[k][i]) for k in MODELS}
            a, b = values['native_base'], values['fit']
            records.append(dict(group=key, id=i, file=image['file_name'], GT=len(gt[i]),
                                width=image['width'], height=image['height'], methods=values,
                                delta=b['fgIoU']-a['fgIoU'], delta_f1=b['f1']-a['f1'],
                                residual=b['FP']+b['FN']))
        assert len(records) >= 2
        # No CAT values used in selection. Favor scenes with both count and
        # coverage improvements. Nearest to the stratum median, not the maximum.
        positive = [r for r in records if r['delta'] > 0]
        improved = [r for r in positive if r['delta_f1'] > 0]
        stable = [r for r in positive if r['delta_f1'] == 0]
        candidates = improved or stable or positive or records
        gain = bool(positive)
        selected = median_case(candidates, 'gain' if gain else 'control',
                               'delta' if gain else 'fit_iou')
        picks.append(selected)
        other = [r for r in records if r['id'] != selected['id']]
        errors = [r for r in other if r['residual'] > 0]
        declining = [r for r in errors if r['delta'] < 0 and r['delta_f1'] <= 0]
        harder = [r for r in declining if r['delta_f1'] < 0]
        hard = harder or declining or errors
        if hard:
            selected = median_case(hard, 'hard', 'delta' if declining else 'fit_iou')
        else:
            selected = min(other, key=lambda r: (r['methods']['fit']['fgIoU'], r['id']))
            selected.update(kind='hard', pool=len(other), criterion='lowest_fit_iou')
        picks.append(selected)
    assert len(picks) == len({r['id'] for r in picks}) == 4
    return picks


def median_case(records, kind, criterion):
    def value(r):
        return r['delta'] if criterion == 'delta' else r['methods']['fit']['fgIoU']
    med = float(np.median([value(r) for r in records]))
    chosen = min(records, key=lambda r: (abs(value(r)-med), r['id']))
    return dict(chosen, kind=kind, pool=len(records), criterion=criterion, median=med)


def window(masks, width, height):
    x, y, w, h = mu.toBbox(mu.merge(masks)).astype(int)
    # Keep *all* pixels of GT and every reportable prediction, including false
    # alarms far from the labeled ships. Allow letterboxing rather than stretch.
    radius = max(10, int(round(max(w, h)*.12)))
    scale = max((w+2*radius)/CW, (h+2*radius)/VIEW_H, 100/CW)
    sx, sy = min(width, round(CW*scale)), min(height, round(VIEW_H*scale))
    left = max(0, min(width-sx, round(x+.5*(w-sx))))
    top = max(0, min(height-sy, round(y+.5*(h-sy))))
    assert left <= x and top <= y and left+sx >= x+w and top+sy >= y+h
    return list(map(int, (left, top, left+sx, top+sy)))


@lru_cache(None)
def font(size, bold=False):
    path = FONT / ('msyhbd.ttc' if bold else 'msyh.ttc')
    if not path.exists():
        path = Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    return ImageFont.truetype(str(path), round(size*S))


def colour(code):
    return np.array(list(bytes.fromhex(code[1:])), dtype='f')


def tint(canvas, region, color, opacity):
    if region.any():
        canvas[region] = np.rint(canvas[region] * (1-opacity) + colour(color) * opacity).astype('u1')


def render(gray, truth, masks, bounds):
    x, y, x2, y2 = bounds
    raw = gray[y:y2, x:x2]
    ratio = min(CW*S/raw.shape[1], VIEW_H*S/raw.shape[0])
    dims = (round(raw.shape[1]*ratio), round(raw.shape[0]*ratio))
    canvas = cv2.cvtColor(cv2.resize(raw, dims, interpolation=cv2.INTER_LINEAR), cv2.COLOR_GRAY2RGB)

    def cropped(m):
        field = mu.decode(m)[y:y2, x:x2]
        assert int(field.sum()) == int(mu.area(m))
        return cv2.resize(field, dims, interpolation=cv2.INTER_NEAREST) != 0

    g = cropped(mu.merge(truth))
    if masks is None:
        tint(canvas, g, GT, .12)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        for m in truth:
            region = cropped(m).astype('u1')
            edge = cv2.dilate(region, kernel) != region
            canvas[edge] = colour(GT)
    else:
        p = cropped(mu.merge(masks)) if masks else np.zeros_like(g)
        tint(canvas, g & p, HIT, .60)
        tint(canvas, g & ~p, MISS, .88)
        tint(canvas, p & ~g, SPILL, .90)
    return Image.fromarray(canvas)


def panel(folder, domain, picks, gt, pred, preview):
    page = Image.new('RGB', (S*W, S*H), PAPER)
    draw = ImageDraw.Draw(page)

    def text(x, y, s, size=14, color=BODY, bold=False, anchor='lm', max_width=None):
        f = font(size, bold)
        if max_width is not None:
            while draw.textlength(s, font=f) > S*max_width:
                size -= .5
                assert size >= 9
                f = font(size, bold)
        draw.text((round(x*S), round(y*S)), s, font=f, fill=color, anchor=anchor)

    def rect(x, y, w, h, color):
        draw.rectangle((int(x*S), int(y*S), int((x+w)*S)-1, int((y+h)*S)-1), fill=color)

    def col(j):
        return LEFT + j*(CW+GAP)

    rect(32, 22, 6, 48, TEAL)
    text(52, 34, TITLES[domain]+'   /   SAR 舰船实例分割', 25, INK, True)
    heading = '排版预览 · 最后一列为替代输入，不能用于实验结论' if preview else '跨域直接推理与目标域微调对比'
    text(52, 63, heading, 15, RED if preview else MUTED, True)
    for j, (label, color) in enumerate([('标注轮廓', GT), ('正确覆盖', HIT), ('分割缺失', MISS), ('掩膜外溢', SPILL)]):
        xx = 1021 + 135*j
        rect(xx, 36, 15, 15, color)
        text(xx+24, 43, label, 15, INK, True)
    rect(32, 85, W-64, 1, HAIR)
    text(37, 108, '场景与样例', 15, INK, True)
    text(37, 131, '同图同一窗口', 13, MUTED)
    heads = [('原始影像与 GT', '人工标注轮廓'), ('CAT Mask R-CNN', 'HRSID 权重 · 未用目标域训练'),
             ('我方 Native', 'HRSID 权重 · 未用目标域训练'),
             ('预览占位' if preview else '我方 Native · 微调', '复用预测 · 仅检查版式' if preview else 'HRSID 初始化 · 使用目标域训练集')]
    for j, (title, detail) in enumerate(heads):
        x = col(j) + CW/2
        text(x, 107, title, 17, TEAL if j == 3 else INK, True, 'mm')
        text(x, 131, detail, 13.5, MUTED, False, 'mm')

    for idx, r in enumerate(picks):
        y = 151 + 236*idx
        i = r['id']
        raw = (folder / 'images' / r['file']).read_bytes()
        gray = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
        assert gray.shape == (r['height'], r['width'])
        masks = [[v['segmentation'] for v in pred[k][i] if v['score'] >= .30] for k in MODELS]
        box = window(gt[i] + sum(masks, []), r['width'], r['height'])
        r.update(crop_xyxy=box, jpg=hashlib.sha256(raw).hexdigest())
        color = RED if r['kind'] == 'hard' else TEAL
        rect(33, y, 145, 3, color)
        label = {'gain': '增益', 'hard': '困难', 'control': '对照'}[r['kind']]
        text(36, y+23, chr(65+idx)+'    '+label, 16, color, True)
        text(36, y+52, GROUPS[r['group']], 20, INK, True)
        text(36, y+79, r['file'], 12.5, MUTED, max_width=140)
        text(36, y+116, '前景 IoU 变化', 13, MUTED)
        change = ('%+.1f' % r['delta']) if not preview else '—'
        text(36, y+144, change, 22, INK, True)
        text(36, y+172, '微调相对直接推理', 12.5, MUTED)
        text(36, y+194, '单位为百分点', 12.5, MUTED)
        for j, m in enumerate([None] + masks):
            xx = col(j)
            im = render(gray, gt[i], m, box)
            rect(xx, y, CW, VIEW_H, '#101B21')
            page.paste(im, (int(xx*S+(CW*S-im.width)/2), int(y*S+(VIEW_H*S-im.height)/2)))
            rect(xx, y+VIEW_H, CW, 49, '#E6F5F2' if j == 3 else '#F1F5F7')
            if j == 0:
                text(xx+CW/2, y+188, '标注舰船  %d 艘' % r['GT'], 14.5, INK, True, 'mm')
                text(xx+CW/2, y+211, '窗口 %d × %d px   /   原图 %d × %d px' %
                     (box[2]-box[0], box[3]-box[1], r['width'], r['height']), 12.5, BODY, False, 'mm')
            else:
                v = r['methods'][MODELS[j-1]]
                text(xx+CW/2, y+188, 'TP  %d      FP  %d      FN  %d' % (v['TP'], v['FP'], v['FN']),
                     14.5, INK, True, 'mm')
                spill = '—' if v['spill'] is None else '%.1f%%' % v['spill']
                text(xx+CW/2, y+211, '缺失  %.1f%%      外溢  %s' % (v['omission'], spill), 13, BODY, False, 'mm')
    rect(32, 1097, W-64, 1, HAIR)
    text(33, 1116, '判读规则', 14, INK, True)
    text(134, 1116, '分数 ≥ 0.30，掩膜 IoU ≥ 0.50，逐实例一对一匹配。TP 为正确检出，FP 为虚警，FN 为漏警。分数尺度因模型而异。', 14)
    text(33, 1143, '像素统计', 14, INK, True)
    text(134, 1143, '按整图前景并集计算。缺失占标注面积，外溢占预测面积。无预测时外溢率记作横线。色块表示像素覆盖，不表示实例匹配结果。', 14)
    text(33, 1170, '样例选择', 14, INK, True)
    text(134, 1170, '各子场景按我方前景 IoU 变化与实例 F1 分层抽取。CAT 不参与选样。窗口保留全部标注与报出掩膜。样例用于误差分析，不代表总体分布。', 14)
    return page


def main(a):
    assert __debug__
    cv2.setNumThreads(1)
    base = a.out / a.domain
    a.out.mkdir(exist_ok=True, parents=True)
    for extn in ['.png', '.pdf', '.json']:
        if base.with_suffix(extn).exists():
            raise FileExistsError(base.with_suffix(extn))
    db, pin, rec, methods = ext.data(a.local, a.domain, profiles=('native',))
    methods['fit'], fit_pin = load_fit(a.fit, db)
    preview = a.preview or any(fit_pin in d['outputs'].values() for d in rec.values())
    gt = ext.gt_table(db)
    folder = a.local / a.domain
    cases = choose(db, folder, a.domain, gt, methods)
    page = panel(folder, a.domain, cases, gt, methods, preview)
    assert digest(a.fit) == fit_pin
    png, pdf = base.with_suffix('.png'), base.with_suffix('.pdf')
    with png.open('xb') as f:
        page.save(f, 'PNG', dpi=(200, 200))
    with pdf.open('xb') as f:
        page.save(f, 'PDF', resolution=200., quality=97, subsampling=0, title=TITLES[a.domain])
    save(base.with_suffix('.json'), dict(
        domain=a.domain, private=True, layout_preview=preview, source=digest(Path(__file__)),
        ground_truth=pin, score=.30, iou=.50, png=digest(png), pdf=digest(pdf),
        predictions=dict(cat=rec['cat']['outputs']['cat'], native_base=rec['native']['outputs']['unit_cal'],
                         fit=fit_pin),
        selection=dict(
            unit='Percentage points. Deltas are fit minus native_base. Only nonempty GT images.',
            gain='Positive pixel-union IoU change, prefer increased instance F1, then unchanged F1. '
                 'If none improve IoU, display a control instead.',
            hard='Other image with residual FP or FN. Prefer reduced IoU and lower F1, then reduced IoU '
                 'and unchanged F1. Fallback to residual errors, then lowest fitted IoU.',
            rank='Nearest to median delta in the preferred stratum. For control or residual-only fallback '
                 'nearest to median fitted IoU. Lowest image ID resolves ties.',
            window='xyxy excludes upper bounds, in original pixels. All GT and predicted masks retained.'),
        cases=cases))
    print('CHECKED', a.domain, 'preview' if preview else 'fit', page.size,
          [(r['group'], r['kind'], r['id'], round(r['delta'], 2)) for r in cases])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('local', 'fit', 'out'):
        p.add_argument('--'+k, type=Path, required=True)
    p.add_argument('--domain', choices=list(TITLES), required=True)
    p.add_argument('--preview', action='store_true')
    main(p.parse_args())
