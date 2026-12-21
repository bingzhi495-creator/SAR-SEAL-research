"""Typeset the Chinese captions inside four previously verified NORA panels.

Usage: python localize_panels.py --baseline path/to/previous/review --output out
A directory containing figures/ may be passed directly for public-only rendering.
Pass --author as well for the locally authorized author sources in paper_author/.
"""
import argparse
import io
from pathlib import Path

import fitz
from fontTools import subset
from fontTools.ttLib import TTFont


INK, GREEN, RED = "473830", "477163", "a14a44"
MUTED, ORANGE, WHITE = "6f635c", "a95b36", "ffffff"


def readout(native):
    return [
        ("Boundary context" if native else "Observed GT footprint",
         "船舶边界" if native else "标注船体", 62.5, 12, 11, INK, 'c', True),
        ("Polygon coverage", "多边形覆盖率", 230, 12, 11, GREEN, 'c', True),
        ("Decoder readout", "解码器响应", 401, 12, 11, RED, 'c', True),
        ("SAR + GT outline" if native else "Instance-RSDD · 8 × 8 bins",
         "SAR 影像与标注轮廓" if native else "Instance-RSDD · 8×8 分箱", 62.5, 138, 8.8, INK, 'c', False),
        ("Target   qᵢ = 0.50", "监督目标", 213, 138, 9.1, GREEN, 'r', True),
        ("Four samples", "四邻点插值", 413, 138, 9.1, RED, 'r', True),
        ("Illustrative geometry · same native cell center",
         "覆盖率与中心响应取自同一个原生像素（示意）", 312, 153.2, 8.5, INK, 'c', False),
    ]


def placement(native):
    rows=[
        ("Shared endpoints and signed counts", "相同候选像素与增删数量下的三种选择规则", 10, 11, 10.6, INK, 'l', True),
        ("Worked example · 2 add / 2 remove", "示例 · 新增 2 个，移除 2 个", 506, 11, 8.4, MUTED, 'r', False),
        ("Native mask", "原始掩膜", 51, 36, 8.8, INK, 'c', True),
        ("F  Distance-first", "F  距离优先配对", 183, 36, 8.8, INK, 'c', True),
        ("L  Bounded re-pairing", "L  有界重配对", 305, 36, 8.8, INK, 'c', True),
        ("I  Independent ranking", "I  独立排序", 428, 36, 8.8, INK, 'c', True),
        (" and ", "与", 50.6, 124.9, 7.7, MUTED, 'c', False),
        ("Sets", "确定上限", 177.4, 138, 7.6, MUTED, 'r', False),
        ("Uses F limit", "沿用上限", 312, 138, 7.6, MUTED, 'r', False),
        ("No pair edges", "两侧分别选取", 428, 138, 7.6, MUTED, 'c', False),
        ("Added", "新增", 30, 143.5, 7.6, MUTED, 'l', False),
        ("Removed", "移除", 81, 143.5, 7.6, MUTED, 'l', False),
        ("Observed gain case", "同一检测实例的细化结果", 10, 167, 9.5, INK, 'l', True),
        ("Instance-RSDD · D-FINE · 4 add / 4 remove", "Instance-RSDD · D-FINE · 新增 4 个，移除 4 个",
         506, 167, 8.4, MUTED, 'r', False),
        ("GT outline" if native else "GT coverage", "标注轮廓" if native else "标注覆盖率", 51, 178, 7.8, INK, 'c', True),
    ]
    if not native:
        rows.append(("8×8 pooled", "8×8 池化", 51, 245.2, 7.5, MUTED, 'c', False))
    return rows


def allocation(native):
    return [
        ("Same support · same dual scores · four flips", "相同候选像素与双输出评分下的固定总量分配示例", 230, 12, 9.6, INK, 'r', True),
        ("Equal split", "等量增删", 12, 38, 9.4, INK, 'l', True),
        ("Variable split", "自适应分配", 265, 38, 9.4, INK, 'l', True),
        ("+2 added", "新增 2 个像素", 103, 64.3, 8.8, GREEN, 'l', True),
        ("−2 removed", "移除 2 个像素", 103, 83.3, 8.8, RED, 'l', True),
        ("+3 added", "新增 3 个像素", 356, 64.3, 8.8, GREEN, 'l', True),
        ("−1 removed", "移除 1 个像素", 356, 83.3, 8.8, RED, 'l', True),
        ("Area: 15 → 15 cells", "前景面积  15 → 15 像素", 103, 104.3, 8.8, INK, 'l', True),
        ("Area: 15 → 17 cells", "前景面积  15 → 17 像素", 356, 104.3, 8.8, INK, 'l', True),
        ("Δarea = 0 cells", "面积变化  0 像素", 103, 122.6, 8.6, ORANGE, 'l', False),
        ("Δarea = 2 cells", "面积变化  +2 像素", 356, 122.6, 8.6, ORANGE, 'l', False),
        ("Common objective:", "共同优化目标", 246, 156, 9.6, INK, 'r', True),
        ("Observed counts", "实测增删总数", 8, 185.5, 9.1, INK, 'l', True),
        ("183 SSDD images · first dual ROH fit · 115,384 flips", "SSDD 开发集 183 幅图像 · 双输出 ROH 首次拟合 · 共修改 115,384 个像素",
         509, 185.5, 8.1, INK, 'r', False),
        ("Equal", "等量增删", 8, 204.3, 8.2, INK, 'l', True),
        ("Variable", "自适应分配", 8, 225.3, 8.2, INK, 'l', True),
        ("57,692 added", "新增 57,692", 188, 204.7, 8.3, WHITE, 'c', True),
        ("57,692 removed", "移除 57,692", 398, 204.7, 8.3, WHITE, 'c', True),
        ("67,777 added", "新增 67,777", 206, 225.7, 8.3, WHITE, 'c', True),
        ("47,607 removed", "移除 47,607", 416, 225.7, 8.3, WHITE, 'c', True),
    ]


def effect(native):
    return [
        ("(a)  Variable − equal split", "(a)  自适应分配相对等量增删的增益", 82, 24.2, 9.2, INK, 'l', True),
        ("(b)  Change in IoU", "(b)  交并比变化的分解", 320.5, 24.2, 9.2, INK, 'l', True),
        ("Raster IoU (points)", "栅格 IoU 增益（百分点）", 158.2, 145, 8.3, INK, 'c', False),
        ("AP (pts)", "AP（百分点）", 267.3, 30.8, 7.7, INK, 'c', False),
        ("Contribution (points)", "对 IoU 的贡献（百分点）", 409.8, 145, 8.3, INK, 'c', False),
        ("Intersection term", "交集变化项", 363, 163, 8.2, INK, 'l', False),
        ("Area term", "面积变化项", 452, 163, 8.2, INK, 'l', False),
    ]


LAYOUTS=dict(readout=readout, placement=placement, allocation=allocation, effect=effect)


def font_subset(labels):
    font=TTFont(io.BytesIO(fitz.Font("cjk").buffer))
    all_text="".join(r[1] for r in labels)
    assert set(map(ord, all_text)) <= set(font.getBestCmap())
    builder=subset.Subsetter()
    builder.populate(text=all_text)
    builder.subset(font)
    stream=io.BytesIO()
    font.save(stream)
    return stream.getvalue()


def render(source, output, native):
    labels=LAYOUTS[output.stem](native)
    with fitz.open(source) as pdf:
        page=pdf[0]
        for original, new, x, y, size, ink, align, bold in labels:
            matches=page.search_for(original)
            if not matches:
                raise ValueError(f"{source.name}: label missing {original}")
            box=min(matches,key=lambda rect:abs((rect.y0+rect.y1)/2-y))
            assert abs((box.y0+box.y1)/2-y)<2, (original,box,y)
            page.add_redact_annot(box+(0.35,1.1,-0.35,-1.1), fill=False, cross_out=False)
        page.apply_redactions(images=0, graphics=0, text=0)
        if output.stem=="readout":
            # Keep the typeset subscript and the half-coverage example intact.
            equation=fitz.Rect(215,132,264,145)
            with fitz.open(source) as original:
                page.show_pdf_page(equation, original, 0, clip=equation)
        face=fitz.Font(fontbuffer=font_subset(labels))
        page.insert_font(fontname="NoraCJK",fontbuffer=face.buffer)
        for _, new, x, y, size, ink, align, bold in labels:
            width=face.text_length(new,fontsize=size)
            left=x-width*dict(l=0,c=.5,r=1)[align]
            assert 0 < left < left+width < page.rect.width
            color=tuple(c/255 for c in bytes.fromhex(ink))
            page.insert_text((left,y+.36*size),new,fontsize=size,fontname="NoraCJK",
                             color=color,fill=color,render_mode=2 if bold else 0,
                             border_width=.025)
        if not native:
            assert not page.get_image_info()
        output.parent.mkdir(parents=True,exist_ok=True)
        pdf.save(output,garbage=4,deflate=True,no_new_id=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--author",action="store_true")
    args=parser.parse_args()
    public=args.baseline/"paper_public"
    if not public.exists():
        public=args.baseline
    figures=public/"figures"
    for edition in (["public","author"] if args.author else ["public"]):
        native=edition=="author"
        folder=args.baseline/"paper_author"/"local_observed_figures" if native else figures/"observed_methods_20261127"
        for name in LAYOUTS:
            src=folder/f"observed_{name}.pdf"
            if name=="effect":
                src=figures/"journal_20261126"/"dual_reference_budget_effect.pdf"
            render(src,args.output/edition/(name+".pdf"),native)


if __name__=="__main__":
    main()

