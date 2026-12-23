"""Render one private first-run comparison sheet from two closed COCO JSONL files."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw
from pycocotools import mask as mu

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "sar_domain_train_20261223"
TRANSFER = HERE.parent / "sar_transfer_20261223"
sys.path.insert(0, str(PRIOR))
import qualitative as q
from qualitative import (W, H, S, LEFT, CW, GAP, VIEW_H, GT, HIT, SPILL, MISS, INK,
                         TEAL, PAPER, BODY, MUTED, HAIR, RED, font, digest, save)

TITLES = {"ssdd": "PSeg-SSDD", "rsdd": "Instance-RSDD · 发布版测试集",
          "scene": "Instance-RSDD · 采集景隔离"}
MODELS = ("external", "method")


def read(p):
    return json.loads(p.read_bytes())


def inputs(a):
    # Verify the exact test roster, COCO masks, sample order and image bytes.
    source = HERE if a.domain == "scene" else PRIOR
    pins = read(source/"results"/("split_"+a.domain+".json"))["splits"]["test"]
    db = read(a.data/"test.json")
    assert digest(a.data/"test.json") == pins["sha256"]
    assert digest(a.data/"test_images.json") == pins["roster"]
    assert db["images"] == read(a.data/"test_images.json")
    jpg = sha256()
    for r in db["images"]:
        jpg.update(sha256((a.data/"images"/r["file_name"]).read_bytes()).digest())
    assert jpg.hexdigest() == pins["jpg"]
    group_dir = a.groups or a.data
    if a.domain == "ssdd" and not a.groups and not (group_dir/"test_inshore.json").exists():
        group_dir = Path("C:/SAR_transfer_20261223/ssdd")
    groups = q.ext.groups(group_dir, a.domain, db)
    pred, fingerprints = {}, {}
    for k in MODELS:
        pred[k], fingerprints[k] = q.load_fit(getattr(a, k), db)
    assert fingerprints["external"] != fingerprints["method"]
    if a.domain in ("ssdd", "rsdd"):
        run1 = read(PRIOR/"results"/("test_"+a.domain+".json"))["inputs"]["both"]
        assert fingerprints["method"] == run1["outputs"]["cal"], "Expected first native run"
    else:
        assert a.method.parent.name == "scene_test_both" and a.method.name == "cal.jsonl"
    frozen = {read(TRANSFER/"results"/("lock_"+d+".json"))["cat"] for d in ("ssdd", "rsdd")}
    preview = fingerprints["external"] in frozen
    if preview:
        assert a.preview, "Frozen CAT is for layout QA only. Explicitly use --preview."
        assert a.domain in ("ssdd", "rsdd")
        assert fingerprints["external"] == read(TRANSFER/"results"/("lock_"+a.domain+".json"))["cat"]
    else:
        assert not a.preview, "--preview is reserved for verified frozen CAT files"
        assert a.external.parent.name == "cat_"+a.domain+"_test" and a.external.name == "cat4.jsonl", (
            "Use four-view CAT predictions from the first run")
    return db, groups, pred, fingerprints, pins, preview


def representative(rows, sign):
    # A better union IoU and a nondecreasing instance F1 are preferred symmetrically.
    direction = [r for r in rows if sign*r["delta"] > 1.e-9]
    improve = [r for r in direction if sign*r["delta_f1"] > 1.e-9]
    tie = [r for r in direction if abs(r["delta_f1"]) <= 1.e-9]
    if direction:
        choices = improve or tie or direction
        kind = "method" if sign > 0 else "external"
        criterion = "higher_f1" if improve else "equal_f1" if tie else "iou_only"
        key = "delta"
    else:
        # If one direction does not exist, illustrate a residual error, with no winner.
        residual = [r for r in rows if r["errors"]]
        choices = residual or rows
        kind = "hard" if residual else "control"
        criterion = "at_least_one_error" if residual else "other"
        key = "mean_iou"
    med = float(np.median([r[key] for r in choices]))
    row = min(choices, key=lambda r: (abs(r[key]-med), r["id"]))
    return dict(row, kind=kind, criterion=criterion, pool=len(choices), median=med, median_key=key)


def choose(groups, gt, pred):
    picks, counts = [], {}
    for group, subset in groups.items():
        records = []
        for r in subset["images"]:
            i = r["id"]
            if not gt[i] or not int(mu.area(mu.merge(gt[i]))):
                continue
            values = {k: q.stats(gt[i], pred[k][i]) for k in MODELS}
            cat, our = (values[k] for k in MODELS)
            records.append(dict(group=group, id=i, file=r["file_name"], GT=len(gt[i]),
                                width=r["width"], height=r["height"], methods=values,
                                delta=our["fgIoU"]-cat["fgIoU"], delta_f1=our["f1"]-cat["f1"],
                                mean_iou=(our["fgIoU"]+cat["fgIoU"])/2,
                                errors=sum(v["FP"]+v["FN"] for v in values.values())))
        pos = sum(r["delta"] > 1.e-9 for r in records)
        neg = sum(r["delta"] < -1.e-9 for r in records)
        counts[group] = dict(total=len(subset["images"]), eligible=len(records),
                             positive=pos, negative=neg, tied=len(records)-pos-neg)
        assert len(records) >= 2
        # Reserve the first available direction before selecting a fallback.
        order = [1,-1] if pos else [-1,1]
        pair = {}
        for sign in order:
            pick = representative(records, sign)
            records = [r for r in records if r["id"] != pick["id"]]
            pair[sign] = pick
        picks.extend([pair[1], pair[-1]])
    assert len(picks) == len({r["id"] for r in picks}) == 4
    return picks, counts


def raw_crop(gray, window):
    x, y, x2, y2 = window
    roi = gray[y:y2, x:x2]
    ratio = min(CW*S/roi.shape[1], VIEW_H*S/roi.shape[0])
    dims = (round(roi.shape[1]*ratio), round(roi.shape[0]*ratio))
    return Image.fromarray(cv2.resize(roi, dims, interpolation=cv2.INTER_LINEAR)).convert("RGB")


def panel(a, picks, gt, pred, preview):
    page = Image.new("RGB", (S*W, S*H), PAPER)
    draw = ImageDraw.Draw(page)

    def text(x, y, label, size=14, color=BODY, bold=False, anchor="lm", limit=None):
        f = font(size, bold)
        if limit is not None:
            while draw.textlength(label, font=f) > S*limit:
                size -= .5
                assert size >= 9, label
                f = font(size, bold)
        xy = (round(x*S), round(y*S))
        l, t, r, b = draw.textbbox(xy, label, font=f, anchor=anchor)
        assert 0 <= l < r <= W*S and 0 <= t < b <= H*S
        draw.text(xy, label, font=f, fill=color, anchor=anchor)

    def rect(x, y, w, h, color):
        draw.rectangle((int(x*S), int(y*S), int((x+w)*S)-1, int((y+h)*S)-1), fill=color)

    def col(j):
        return LEFT + j*(CW+GAP)

    def center(j, y, s, sz=13, color=BODY, bold=False):
        text(col(j)+CW/2, y, s, sz, color, bold, "mm", CW-14)

    rect(32, 22, 6, 48, RED if preview else TEAL)
    text(52, 34, TITLES[a.domain]+"   /   SAR 舰船实例分割", 25, INK, True, limit=944)
    heading = ("仅检查排版   /   CAT 为冻结权重，禁止据此比较微调结果" if preview else
               "目标域微调   /   固定首组训练种子，按同一窗口比较两种模型")
    text(52, 63, heading, 15, RED if preview else MUTED, True)
    for j, (label, color) in enumerate([("标注轮廓", GT), ("正确覆盖", HIT), ("分割缺失", MISS), ("掩膜外溢", SPILL)]):
        xx = 1021 + 135*j
        rect(xx, 36, 15, 15, color)
        text(xx+24, 43, label, 15, INK, True)
    rect(32, 85, W-64, 1, HAIR)
    text(37, 108, "场景与样例", 15, INK, True)
    text(37, 131, "同图同一窗口", 13, MUTED)
    heads = [("SAR 原图", "原始灰度 · 局部窗口"), ("人工标注 GT", "逐实例蓝色轮廓"),
             ("CAT Mask R-CNN", "冻结权重 · 仅预览" if preview else "目标域微调 · 四旋转视图"),
             ("我方 Native", "已微调 · 仅预览" if preview else "目标域微调 · 四旋转视图")]
    for j, (title, subtitle) in enumerate(heads):
        center(j, 107, title, 17, INK, True)
        center(j, 131, subtitle, 13.5, RED if preview and j>1 else MUTED, preview and j>1)
    for idx, r in enumerate(picks):
        y = 151+236*idx
        i = r["id"]
        raw = (a.data/"images"/r["file"]).read_bytes()
        gray = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
        assert gray.shape == (r["height"], r["width"])
        masks = [[v["segmentation"] for v in pred[k][i] if v["score"] >= .30] for k in MODELS]
        box = q.window(gt[i]+sum(masks, []), r["width"], r["height"])
        r.update(crop_xyxy=box, jpg=sha256(raw).hexdigest())
        color = RED if preview else TEAL if r["kind"] == "method" else INK
        label = "仅预览" if preview else {"method":"我方 IoU 高", "external":"CAT IoU 高",
                                       "hard":"困难", "control":"对照"}[r["kind"]]
        rect(33, y, 145, 3, color)
        text(36, y+23, chr(65+idx)+"   "+label, 15.5, color, True, limit=140)
        text(36, y+52, q.GROUPS[r["group"]], 20, INK, True)
        text(36, y+79, r["file"], 12.5, MUTED, limit=140)
        text(36, y+116, "前景 IoU 差值", 13, MUTED)
        change = "—" if preview else "%+.2f" % r["delta"]
        text(36, y+144, change, 22, INK, True)
        text(36, y+172, "排版检查" if preview else "我方减 CAT", 12.5, MUTED)
        text(36, y+194, "禁止用作结论" if preview else "单位为百分点", 12.5, MUTED)

        views = [raw_crop(gray, box), q.render(gray, gt[i], None, box)]
        views.extend(q.render(gray, gt[i], m, box) for m in masks)
        assert len({im.size for im in views}) == 1
        for j, im in enumerate(views):
            xx = col(j)
            rect(xx, y, CW, VIEW_H, "#101B21")
            page.paste(im, (int(xx*S+(CW*S-im.width)/2), int(y*S+(VIEW_H*S-im.height)/2)))
            rect(xx, y+VIEW_H, CW, 49, "#EDF4F6" if j < 2 else "#EAF5F4")
            if j == 0:
                center(j, y+188, "原图  %d × %d px" % (r["width"],r["height"]), 14, INK, True)
                center(j, y+211, "窗口  %d × %d px" % (box[2]-box[0],box[3]-box[1]))
            elif j == 1:
                center(j, y+188, "标注舰船  %d 艘" % r["GT"], 14, INK, True)
                area = int(mu.area(mu.merge(gt[i])))
                center(j, y+211, "前景面积  %s 像素" % format(area,","))
            else:
                v = r["methods"][MODELS[j-2]]
                center(j, y+188, "TP  %d      FP  %d      FN  %d" % (v["TP"],v["FP"],v["FN"]), 14, INK, True)
                spill = "—" if v["spill"] is None else "%.1f%%" % v["spill"]
                center(j, y+211, "IoU %.1f%%    缺失 %.1f%%    外溢 %s" % (v["fgIoU"],v["omission"],spill))
    rect(32, 1097, W-64, 1, HAIR)
    for y,label,note in (
            (1116, "判读规则", "分数 ≥ 0.30，掩膜 IoU ≥ 0.50，按分数降序逐实例一对一匹配。TP 为正确检出，FP 为虚警，FN 为漏警。两模型的分数校准可能不同。"),
            (1143, "像素统计", "色块与前景 IoU 按整图掩膜并集计算。缺失占标注面积，外溢占预测面积。无预测面积时外溢率记为横线。像素覆盖与实例匹配是两个指标。"),
            (1170, "样例选择", "每组按前景 IoU 差值方向分层，优先取实例 F1 变化同向的样本，再取接近层内中位数的图。保留全部标注与报出掩膜。个例仅用于分析误差。")):
        text(33, y, label, 14, INK, True)
        text(134, y, note, 14, limit=W-168)
    return page


def main(a):
    assert __debug__, "Run without -O"
    cv2.setNumThreads(1)
    db, groups, pred, fingerprints, pins, preview = inputs(a)
    base = a.out/(("preview_" if preview else "")+a.domain)
    a.out.mkdir(exist_ok=True, parents=True)
    png, pdf, log = (base.with_suffix(x) for x in (".png", ".pdf", ".json"))
    for f in (png, pdf, log):
        if f.exists():
            raise FileExistsError(f)
    gt = q.ext.gt_table(db)
    cases, counts = choose(groups, gt, pred)
    page = panel(a, cases, gt, pred, preview)
    for k in MODELS:
        assert digest(getattr(a, k)) == fingerprints[k]
    with png.open("xb") as f:
        page.save(f, "PNG", dpi=(200,200))
    with pdf.open("xb") as f:
        page.save(f, "PDF", resolution=200., quality=97, subsampling=0,
                  title=("LAYOUT PREVIEW ONLY - " if preview else "")+TITLES[a.domain])
    with Image.open(png) as im:
        assert im.size == page.size and im.mode == "RGB"
        im.verify()
    save(log, dict(domain=a.domain, private=True, layout_preview=preview,
                   first_training_pair=not preview, source=digest(Path(__file__)),
                   helpers={p.name:digest(p) for p in (Path(q.__file__),Path(q.ext.__file__),TRANSFER/"assess.py")},
                   score=.30, iou=.50, ground_truth=pins["sha256"], roster=pins["roster"],
                   jpg=pins["jpg"], predictions=fingerprints, png=digest(png), pdf=digest(pdf),
                   eligible_by_group=counts, cases=cases, selection=dict(
                       unit="Percentage points. Delta = method minus external. Nonempty GT only.",
                       direction="Split by sign of foreground IoU difference, prefer F1 difference of same sign, then F1 tie.",
                       fallback="Where a direction is absent, prefer any remaining example with FP or FN, then any other.",
                       rank="Nearest to median delta per stratum, median mean IoU for fallback. Lower ID breaks ties.",
                       crop="Shared xyxy in source pixels, upper bounds exclusive. Includes all GT and scored predictions.")))
    print("PREVIEW ONLY" if preview else "FIRST RUN", a.domain, page.size, counts, digest(log))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data","method","external","out"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--groups", type=Path, help="Directory with PSeg-SSDD test_inshore and test_offshore JSONs")
    p.add_argument("--preview", action="store_true", help="Required only for a frozen CAT layout check")
    p.add_argument("--domain", choices=list(TITLES), required=True)
    main(p.parse_args())

