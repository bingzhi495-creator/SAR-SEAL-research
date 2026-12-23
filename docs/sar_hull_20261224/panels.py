"""Private case figures from closed test predictions. Keep the entire output directory local.

SSDD shows every mask on the image above the fixed threshold. HRSID focuses
on one annotated large vessel per panel after whole-image instance matching.
Only the base and selected predictions determine which images are displayed.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw
from pycocotools import mask as mu

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent
PRIOR = DOCS / 'sar_domain_train_20261223'
sys.path.insert(0, str(PRIOR))
import qualitative as q
from qualitative import GT, HIT, MISS, SPILL, INK, BODY, MUTED, PAPER, HAIR, TEAL, RED
from qualitative import S, W, H, font, digest, save
from data import Archive

LABEL = dict(base='原方案', selected='新方案', dacf='DACF-Net', lfg='LFG-Net')
TAGS = dict(rescue='新增检出', refine='命中且重叠提高', lost='新增漏警',
            decline='命中但重叠降低', missed='均漏警', tie='命中且重叠持平',
            positive='前景重叠提高', negative='前景重叠降低', even='前景重叠持平')
EPS = 1.e-8


def read(file):
    return json.loads(file.read_bytes())


def load(a):
    eff = read(DOCS/'sar_efficiency_20261223/results/test.json')
    if a.data == 'hrs':
        source = a.root/'annotations/test2017.json'
        assert digest(source) == eff['ground_truth']
        db = read(source)
        assert len(db['images']) == 1962 and len(db['annotations']) == 5922
        base_pin = eff['results']['pair_size']['sha256']
        sites = {}
    else:
        source = a.dataset/'test.json'
        pins = read(PRIOR/'results/split_ssdd.json')['splits']['test']
        assert digest(source) == pins['sha256']
        db = read(source)
        pin = sha256()
        for im in db['images']:
            assert Path(im['file_name']).name == im['file_name']
            pin.update(sha256((a.dataset/'images'/im['file_name']).read_bytes()).digest())
        assert pin.hexdigest() == pins['jpg']
        groups = a.groups or a.dataset
        if not a.groups and not (groups/'test_inshore.json').exists():
            groups = a.dataset.resolve().parent.parent/'SAR_transfer_20261223'/'ssdd'
        split = q.ext.groups(groups, 'ssdd', db)
        sites = {r['id']: s for s, part in split.items() for r in part['images']}
        assert len(sites) == len(db['images']) == 232
        base_pin = read(PRIOR/'results/test_ssdd.json')['inputs']['both']['outputs']['cal']
    pred, hashes, titles = {}, {}, {}
    # Only the named historical exports can serve as layout placeholders.
    preview = {eff['results']['native_size']['sha256']: '原尺度单路'}
    for key, label in [('cat', 'CAT Mask R-CNN'), ('maskrcnn', 'Mask R-CNN')]:
        rec = read(DOCS/'sar_repeat_20261223/results'/(key+'_ssdd_0.json'))
        preview[rec['prediction']['outputs'][key+'4']] = label
    for k in LABEL:
        file = getattr(a, k)
        if not file:
            continue
        pred[k], hashes[k] = q.load_fit(file, db)
        if k == 'base':
            assert hashes[k] == base_pin
        elif a.preview:
            assert hashes[k] in preview
        else:
            assert hashes[k] not in preview, 'Layout inputs require --preview'
        titles[k] = preview.get(hashes[k], LABEL[k])
    if not a.preview:
        for k in ('dacf', 'lfg'):
            if k in hashes:
                file = getattr(a, k)
                receipt = read(file.parent/'receipt.json')
                assert file.stem in (k, k+'4') and receipt['outputs'][file.stem] == hashes[k]
                titles[k] += ' · ' + ('四视图' if file.stem.endswith('4') else '单视图')
    return db, sites, pred, hashes, titles, digest(source)


def focus(truth, rows, idx):
    """Select a single mask with global assignment priority, then overlap only."""
    masks, matched, _, _ = q.ext.instance(truth, rows)
    j = next((j for j, g in matched.items() if g == idx), None)
    matched_here = j is not None
    if j is None and masks:
        iou = mu.iou(masks, [truth[idx]], [0])[:, 0]
        if iou.max() > 0:
            j = int(iou.argmax())
    display = [masks[j]] if j is not None else []
    ga = int(mu.area(truth[idx]))
    pa = int(mu.area(display[0])) if display else 0
    both = int(mu.area(mu.merge(display+[truth[idx]], intersect=True))) if display else 0
    assert ga > 0 and 0 <= both <= min(ga, pa)
    return dict(hit=matched_here, index=j, score=float(rows[j]['score']) if display else None,
                fgIoU=100.*both/(pa+ga-both), omission=100.*(ga-both)/ga,
                spill=100.*(pa-both)/pa if pa else None)


def kind_hrs(base, selected, delta):
    if selected['hit'] != base['hit']:
        return 'rescue' if selected['hit'] else 'lost'
    if not selected['hit']:
        return 'missed'
    return 'refine' if delta > EPS else 'decline' if delta < -EPS else 'tie'


def choose(a, db, sites, truth, pred):
    annotations = defaultdict(list)
    for t in db['annotations']:
        annotations[t['image_id']].append(t)
    records = []
    for image in db['images']:
        iid = image['id']
        if not truth[iid]:
            continue
        if a.data == 'hrs':
            indexes = [j for j, t in enumerate(annotations[iid]) if t['area'] >= 9216]
        else:
            indexes = [None] if mu.area(mu.merge(truth[iid])) else []
        for j in indexes:
            measures = {k: (q.stats(truth[iid], rows[iid]) if j is None else
                            focus(truth[iid], rows[iid], j)) for k, rows in pred.items()}
            base, selected = measures['base'], measures['selected']
            delta = selected['fgIoU'] - base['fgIoU']
            if j is not None:
                kind = kind_hrs(base, selected, delta)
                group = image['file_name'].split('_')[0]
            else:
                kind = 'positive' if delta > EPS else 'negative' if delta < -EPS else 'even'
                group = sites[iid]
            records.append(dict(id=iid, filename=image['file_name'], width=image['width'],
                                height=image['height'], group=group, kind=kind, target=j,
                                target_id=annotations[iid][j]['id'] if j is not None else None,
                                delta=delta, methods=measures))
    used = set()

    def take(pool):
        pool = [v for v in pool if v['id'] not in used]
        if not pool:
            return None
        median = float(np.median([v['delta'] for v in pool]))
        r = min(pool, key=lambda v: (abs(v['delta']-median), v['id'], v['target'] or 0))
        used.add(r['id'])
        return dict(r, pool=len(pool), median=median)

    picks = {}
    counts = Counter()
    if a.data == 'hrs':
        assert len(records) == 76
        counts.update(v['kind'] for v in records)
        strata = [('rescue',), ('refine',), ('lost', 'decline'), ('missed',)]
        pools = [[v for v in records if v['kind'] in tags] for tags in strata]
        # Give scarce strata first choice to avoid reusing a single image.
        for j in sorted(range(4), key=lambda k: len({v['id'] for v in pools[k]})):
            picks[j] = take(pools[j])
        for j in range(4):
            if not picks[j]:
                fallback = [v for v in records if not v['methods']['selected']['hit']]
                picks[j] = take(fallback) or take(records)
                picks[j]['fallback'] = True
    else:
        counts.update(v['group']+'_'+v['kind'] for v in records)
        for n, site in enumerate(('inshore', 'offshore')):
            group = [v for v in records if v['group'] == site]
            for j, tag in enumerate(('positive', 'negative')):
                picks[2*n+j] = take([v for v in group if v['kind'] == tag])
            for j in (2*n, 2*n+1):
                if not picks[j]:
                    residual = [v for v in group if v['methods']['selected']['FP'] or
                                v['methods']['selected']['FN']]
                    picks[j] = take(residual) or take(group)
                    picks[j]['fallback'] = True
    assert len(used) == len(picks) == 4
    return [picks[i] for i in range(4)], dict(counts)


def views(a, r, truth, pred, archive, order):
    iid, target, name = r['id'], r['target'], r['filename']
    if archive:
        zipfile, part = archive.db[name]
        raw = zipfile.read(part)
    else:
        raw = (a.dataset/'images'/name).read_bytes()
    gray = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    assert gray.shape == (r['height'], r['width'])
    gt = truth[iid] if target is None else [truth[iid][target]]
    masks = []
    for k in order:
        rows = [u['segmentation'] for u in pred[k][iid] if u['score'] >= .3]
        if target is not None:
            j = r['methods'][k]['index']
            rows = [rows[j]] if j is not None else []
        masks.append(rows)
    bounds = q.window(gt+sum(masks, []), r['width'], r['height'])
    r.update(window=bounds, jpg=sha256(raw).hexdigest(), gt_count=len(gt),
             gt_pixels=int(mu.area(mu.merge(gt))))
    x, y, x2, y2 = bounds
    panels = [q.render(gray, gt, m, bounds) for m in [None]+masks]
    image = cv2.resize(gray[y:y2, x:x2], panels[0].size, interpolation=cv2.INTER_LINEAR)
    assert len({v.size for v in panels}) == 1
    return [Image.fromarray(image).convert('RGB')]+panels


def draw_panel(a, cases, truth, pred, labels, archive):
    hrs = a.data == 'hrs'
    order = ['base', 'selected']+[k for k in ('dacf', 'lfg') if k in labels]
    cols = 2+len(order)
    left, gap, height = 194, 9, 166
    cw = (W-32-left-(cols-1)*gap)//cols
    q.CW, q.VIEW_H = cw, height
    page = Image.new('RGB', (W*S, H*S), PAPER)
    draw = ImageDraw.Draw(page)

    def text(x, y, msg, size=14, color=BODY, bold=False, span=146, anchor='lm'):
        while draw.textlength(msg, font=font(size, bold)) > span*S:
            size -= .5
            assert size >= 9, msg
        at = (round(S*x), round(S*y))
        f = font(size, bold)
        l, t, right, b = draw.textbbox(at, msg, font=f, anchor=anchor)
        assert 0 <= l < right <= W*S and 0 <= t < b <= H*S, msg
        draw.text(at, msg, fill=color, font=f, anchor=anchor)

    def rect(x, y, w, h, color):
        draw.rectangle((S*x, S*y, S*(x+w)-1, S*(y+h)-1), fill=color)

    def center(j, y, msg, size=14, color=INK, bold=False):
        text(left+j*(cw+gap)+cw/2, y, msg, size, color, bold, cw-8, 'mm')

    rect(32, 24, 6, 49, RED if a.preview else TEAL)
    title = 'HRSID   /   大目标船体检出与轮廓' if hrs else 'PSeg-SSDD   /   近岸与离岸舰船分割'
    text(54, 36, title, 24, INK, True, 826)
    subtitle = ('原始标注面积至少 9,216 平方像素    /    每行仅分析一艘大船' if hrs else
                '同图同窗    /    每行保留全部标注和达到报出阈值的实例')
    text(54, 65, '仅作排版预览    /    替代模型数据，不用于比较结论' if a.preview else subtitle,
         14, RED if a.preview else MUTED, True, 830)
    for j, (label, color) in enumerate([('真值轮廓', GT), ('正确覆盖', HIT), ('分割缺失', MISS), ('外溢', SPILL)]):
        x = 1010+j*144
        rect(x, 39, 15, 15, color)
        text(x+23, 46, label, 15, INK, True, 100)
    rect(32, 88, W-64, 1, HAIR)
    text(35, 116, '案例与变化', 15, INK, True)
    for j, label in enumerate(['SAR 原图', '人工标注']+[labels[k] for k in order]):
        center(j, 116, label, 17, TEAL if j == 3 else INK, True)
    for ix, r in enumerate(cases):
        y = 140+232*ix
        frames = views(a, r, truth, pred, archive, order)
        tone = TEAL if r['kind'] in ('positive', 'refine', 'rescue') else (
            INK if r['kind'] in ('even', 'tie') else RED)
        rect(34, y, 144, 3, tone)
        group = '大船 · '+r['group'] if hrs else q.GROUPS[r['group']]
        text(35, y+24, '%02d    %s' % (ix+1, group), 15, INK, True)
        text(35, y+54, TAGS[r['kind']], 16, tone, True)
        text(35, y+81, 'ΔIoU  %+.1f 点' % r['delta'], 15, tone, True)
        text(35, y+119, '图像 ID   %s' % r['id'], 13, BODY)
        text(35, y+142, ('标注 ID   %s' % r['target_id']) if hrs else r['filename'], 13, BODY)
        text(35, y+185, '剩余例中位附近' if r.get('fallback') else '组内差值中位附近', 12, MUTED)
        text(35, y+207, '候选   %d %s' % (r['pool'], '艘' if hrs else '图'), 12, MUTED)
        for j, frame in enumerate(frames):
            x = left+j*(cw+gap)
            rect(x, y, cw, height, '#101B21')
            page.paste(frame, (S*x+(cw*S-frame.width)//2, S*y+(height*S-frame.height)//2))
            rect(x, y+height, cw, 52, '#E4F4F0' if j == 3 else '#EDF3F5')
            if j == 0:
                x0, y0, x1, y1 = r['window']
                top = '原图   %d × %d px' % (r['width'], r['height'])
                bottom = '窗口   %d × %d px' % (x1-x0, y1-y0)
            elif j == 1:
                top = '标注舰船   %d 艘' % r['gt_count']
                bottom = '前景面积   %s 像素' % format(r['gt_pixels'], ',')
            else:
                v = r['methods'][order[j-2]]
                if hrs:
                    score = '—' if v['score'] is None else '%.3f' % v['score']
                    top = '%s    分数 %s    IoU %.1f%%' % (
                        '命中' if v['hit'] else '漏警', score, v['fgIoU'])
                else:
                    top = 'TP %d   FP %d   FN %d   IoU %.1f%%' % (
                        v['TP'], v['FP'], v['FN'], v['fgIoU'])
                spill = '—' if v['spill'] is None else '%.1f%%' % v['spill']
                bottom = '缺失 %.1f%%      外溢 %s' % (v['omission'], spill)
            center(j, y+181, top, 14, INK, True)
            center(j, y+204, bottom, 13, BODY)
    rect(32, 1067, W-64, 1, HAIR)
    if hrs:
        detail = '已检出时显示匹配掩膜。漏警时仅展示与该船交并比最高且有交集的报出掩膜，未必归属该船。无交集时仅显示缺失。'
        selection = '取新增检出、命中改善、退化、均漏警四组中最接近组内差值中位数的实例，每图至多一次。组空时以剩余漏警或其他案例补足。'
    else:
        detail = '图中颜色和前景 IoU 使用整图掩膜并集。TP 为正确检出，FP 为虚警，FN 为漏警。各模型的置信度校准可能不同。'
        selection = '近岸和离岸各按前景 IoU 差值正负分组，取最接近组内中位数的图。无对应样本时补充剩余的困难图或其他图。外部模型不参与选图。'
    diff_label = '第 4 列减第 3 列' if a.preview else '新方案减原方案'
    for row, (label, note) in enumerate([
        ('匹配', '分数 ≥ 0.30，掩膜 IoU ≥ 0.50，整图按分数降序一对一匹配。缺失按标注面积计，外溢按预测面积计。横线表示无适用值。'),
        ('判读', detail), ('选例', selection),
        ('范围', 'ΔIoU 为'+diff_label+'，以百分点表示。结果为历史测试图上的个例，不能用于估计整组收益或替代实例 Mask AP。')]):
        text(34, 1086+row*26, label, 13, INK, True)
        text(116, 1086+row*26, note, 13, BODY, False, W-154)
    return page


def main(a):
    assert __debug__
    cv2.setNumThreads(1)
    stem = a.out/(('preview_' if a.preview else '')+a.data)
    png, pdf, log = [stem.with_suffix(ext) for ext in ('.png', '.pdf', '.json')]
    for path in (png, pdf, log):
        if path.exists():
            raise FileExistsError(path)
    db, sites, pred, pins, labels, source = load(a)
    truth = q.ext.gt_table(db)
    picks, counts = choose(a, db, sites, truth, pred)
    archive = Archive(a.root) if a.data == 'hrs' else None
    try:
        page = draw_panel(a, picks, truth, pred, labels, archive)
    finally:
        if archive:
            archive.close()
    for k in pins:
        assert digest(getattr(a, k)) == pins[k]
    a.out.mkdir(parents=True, exist_ok=True)
    with png.open('xb') as file:
        page.save(file, 'PNG', dpi=(200, 200))
    with pdf.open('xb') as file:
        page.save(file, 'PDF', resolution=200., quality=97, subsampling=0, title=stem.name)
    with Image.open(png) as image:
        assert image.size == page.size and image.mode == 'RGB'
        image.verify()
    save(log, dict(private=True, preview=a.preview, data=a.data, source=digest(Path(__file__)),
                   helpers={p.name: digest(p) for p in [Path(q.__file__), Path(q.ext.__file__),
                            DOCS/'rfdetr_prompt_20261222/data.py', DOCS/'sar_transfer_20261223/assess.py']},
                   score=.30, mask_iou=.50, ground_truth=source, labels=labels,
                   eligible=counts, cases=picks, predictions=pins, png=digest(png), pdf=digest(pdf)))
    print(stem.name, page.size, counts, digest(log))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, choices=['hrs', 'ssdd'])
    for key in ('root', 'dataset', 'groups', 'base', 'selected', 'dacf', 'lfg', 'out'):
        parser.add_argument('--'+key, type=Path, required=key in ('base', 'selected', 'out'))
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    if args.data == 'hrs' and not args.root:
        parser.error('HRSID requires --root')
    if args.data == 'ssdd' and not args.dataset:
        parser.error('SSDD requires --dataset')
    main(args)
