"""Reproduce the two Chinese NORA diagrams from the published core figure generator.

Use --figures for paper_public/figures. Optionally supply --author-figures
with the admitted local method PDFs for the separate author rendition.
"""
import argparse
import json
import runpy
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
import numpy as np
import pymupdf as fitz

LABELS = {
    "Frozen prediction": "冻结检测器",
    "Native boundary": "原生网格采样",
    "Occupancy": "占据率预测",
    "Mask update": "掩膜更新",
    "SAR crop": "SAR 影像裁片",
    "or D-FINE": "或 D-FINE",
    "Frozen decoder": "冻结解码器",
    r"$M,B$  inner/outer rings": r"$M,B$  内外两圈",
    r"$p_i$  uncertainty order": r"$p_i$  按不确定性排序",
    r"$S_+,S_-$  up to 32 / side": r"$S_+,S_-$  每侧最多 32 格",
    "14 → 28 inputs": "14 维 → 28 维",
    "Scalar scores": "标量占据率",
    "Dual scores": "双参考前景概率",
    "ID · class · box · confidence": "实例编号 · 类别 · 检测框 · 置信度",
    r"Binary mask $M$": r"二值掩膜 $M$",
    "Image appearance": "局部灰度特征",
    "Scalar fit": "标量头训练",
    r"Polygon $G$": r"标注多边形 $G$",
    "BCE → scalar ROH": "二值交叉熵 → 标量 ROH",
    "Dual fit": "双输出头训练",
    "PSeg COCO raster + SPSD panoptic": "PSeg 栅格标注 + SPSD 实例掩膜",
    "BCE → dual ROH": "二值交叉熵 → 双输出 ROH",
    r"One endpoint $i$": r"单个候选像素 $i$",
    "Mask / response": "掩膜与响应",
    "Position": "相对位置",
    "Candidate": "实例属性",
    "Appearance": "局部灰度",
    "Same endpoint duplicated": "拼接同一像素的两份特征向量",
    "Scalar ROH": "标量 ROH",
    "Dual ROH": "双输出 ROH",
    "1,321 parameters": "1,321 个参数",
    "1,346 parameters": "1,346 个参数",
    "Scalar target": "标量监督",
    r"$q_i$: polygon–cell area fraction": r"$q_i$  标注多边形在像素内的面积占比",
    "Dual targets": "双参考监督",
    r"$y_{i1}$: PSeg COCO raster": r"$y_{i1}$  PSeg 的 COCO 栅格标注",
    r"$y_{i2}$: SPSD panoptic mask": r"$y_{i2}$  SPSD 全景图中的实例掩膜",
    "Both binary (0 / 1)": "两个标签均取 0 或 1",
    "Matrices: output × input": "矩阵维度  输出 × 输入",
}


def localized_core(figures, output, author_pdf, regular, bold):
    source = figures / "revision_20261126_02" / "draw_core_revision.py"
    old_argv = sys.argv
    try:
        sys.argv = [str(source), "--output", str(output)]
        if author_pdf:
            sys.argv.extend(["--author-scene", str(author_pdf)])
        module = runpy.run_path(str(source))
    finally:
        sys.argv = old_argv
    ns = module["overview"].__globals__
    native_text = ns["t"]
    fonts = [FontProperties(fname=font) for font in (regular, bold)]
    translated = set()

    def chinese_text(ax, x, y, s, fs=8, c=ns["INK"], b=False, ha="left"):
        if s not in LABELS:
            return native_text(ax, x, y, s, fs, c, b, ha)
        translated.add(s)
        label = LABELS[s]
        if s == r"Polygon $G$":
            x = 80
        if s == "PSeg COCO raster + SPSD panoptic":
            x = 80
        if s == "14 → 28 inputs":
            fs = 7.4
        font = fonts[int(b)].copy()
        font.set_size(fs)
        text = ax.text(x, y, label, color=c, va="center", ha=ha,
                       fontproperties=font, zorder=15)
        return text

    def native_input(ax, bounds):
        # The source PDF stores the raster orientation in its placement matrix.
        with fitz.open(author_pdf) as admitted:
            info, = admitted[0].get_image_info(xrefs=True)
            assert tuple(info["bbox"]) == bounds
            pm = fitz.Pixmap(admitted, info["xref"])
            from PIL import Image
            from io import BytesIO
            rgb = np.asarray(Image.open(BytesIO(pm.tobytes("png"))).convert("RGB"))
        x, y, right, bottom = bounds
        orientation = "lower" if info["transform"][3] < 0 else "upper"
        ax.imshow(rgb, extent=(x, right, bottom, y), origin=orientation,
                  interpolation="none", aspect="auto", zorder=4)
        ax.add_patch(ns["Rectangle"]((x, y), right-x, bottom-y, fill=False,
                                     edgecolor=ns["GRAY"], lw=.6, zorder=5))

    def export(fig, basename):
        name = {"nora_network_overview": "overview", "nora_roh_architecture": "roh"}[basename]
        fig.canvas.draw()
        for obj in fig.axes[0].texts:
            bbox = obj.get_window_extent(fig.canvas.get_renderer())
            assert (bbox.x0 >= 0 and bbox.y0 >= 0 and bbox.x1 <= fig.bbox.x1
                    and bbox.y1 <= fig.bbox.y1), obj.get_text()
        fig.savefig(output / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
        # SVG text needs an explicit font family as file paths only affect PDF embedding.
        for obj in fig.axes[0].texts:
            font = obj.get_fontproperties()
            if font.get_file() in (regular, bold):
                obj.set_fontfamily(font.get_name())
                if font.get_file() == bold and regular != bold:
                    obj.set_fontweight("bold")
        fig.savefig(output / (name + ".svg"), metadata={"Date": None})
        plt.close(fig)

    ns["t"] = chinese_text
    ns["save"] = export
    if author_pdf:
        ns["render_input"] = native_input
    module["overview"]()
    module["roh"]()
    expected = set(LABELS)
    if not author_pdf:
        expected.remove("SAR crop")
    assert not expected - translated, expected - translated


def check(path, reference, author, name):
    with fitz.open(path) as output, fitz.open(reference) as source:
        pg, ref = output[0], source[0]
        assert pg.rect == ref.rect
        assert len(pg.get_images()) == int(author and name == "overview")
        assert len(pg.get_drawings()) == len(ref.get_drawings())
        chart = pg.get_text().replace(" ", "")
        for word in (["冻结检测器", "掩膜更新", "标量占据率", "双参考前景概率"]
                     if name == "overview" else ["掩膜与响应", "双参考监督", "1,321", "1,346"]):
            assert word in chart, word
        result = {"name":name, "size_pt":list(pg.rect)[2:],
                  "image_count": len(pg.get_images()), "paths": len(pg.get_drawings())}
        if name == "overview":
            crop = fitz.Rect(8, 41, 104, 137)
            a, b = [p.get_pixmap(matrix=fitz.Matrix(4,4), clip=crop).samples for p in (pg, ref)]
            result["same_sar_display"] = a == b
            assert a == b, float(np.mean(np.abs(np.frombuffer(a, np.uint8).astype(float)
                                                - np.frombuffer(b, np.uint8).astype(float))))
        return result


def font_path(value, bold):
    if value:
        return str(value)
    for name in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "SimHei"):
        try:
            return findfont(FontProperties(family=name, weight="bold" if bold else "normal"),
                            fallback_to_default=False)
        except ValueError:
            pass
    raise RuntimeError("Pass a Chinese font file with --regular and --bold.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures",type=Path,required=True)
    parser.add_argument("--author-figures",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--regular",type=Path)
    parser.add_argument("--bold",type=Path)
    args = parser.parse_args()
    regular = font_path(args.regular, False)
    bold = font_path(args.bold, True)
    stats = {}
    sources = {"public":args.figures / "method_atlas_20261126"}
    if args.author_figures:
        sources["author"] = args.author_figures
    for kind, source in sources.items():
        output = args.output / kind
        output.mkdir(exist_ok=True, parents=True)
        overview = source / "nora_network_overview.pdf"
        localized_core(args.figures,output,overview if kind == "author" else None,regular,bold)
        stats[kind] = [check(output / (name+".pdf"), reference, kind == "author", name)
                       for name,reference in (("overview",overview),
                                              ("roh",source / "nora_roh_architecture.pdf"))]
    print(json.dumps(stats,indent=2))


if __name__ == "__main__":
    main()
