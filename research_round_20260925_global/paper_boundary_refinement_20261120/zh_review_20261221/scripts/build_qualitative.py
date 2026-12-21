"""Compose the two matched NORA examples using the previously released case plates.

Public reproduction:
    python build_qualitative.py --source ../figures/observed_cases_20261127 --out public
A second, local-only run can use --author and --source pointing at the approved
review plates. The optional --data argument supplies the public case_aggregates.json.
Dependencies: Matplotlib, PyMuPDF, and an installed Chinese font.
"""
from argparse import ArgumentParser
from io import BytesIO
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import fitz
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

W, H = 445, 293
INK, MUTED, GREEN, RUST = "#42362e", "#675b50", "#39745c", "#ac542c"
PAPER, BAND, RULE = "#fffcf6", "#f2ede4", "#b7ac9e"
SVG = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG)
ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")

# The four views share a single rectangular viewport on the original 516 x 306 pt plate.
CROP = fitz.Rect(6.5, 50.5, 380.5, 136.5)
SCALE = 0.847
LEFT = 6
CASE_DATA = [
    ("rsdd", 0, "rsdd74_equal_placement", "(a)  Instance-RSDD 预留集 · D-FINE", 25, 44),
    ("gf3", 1, "gf3_matched_ranking", "(b)  高分三号 · RF-DETR B", 268, 425),
]


def choose_font():
    names = {font.name for font in font_manager.fontManager.ttflist}
    for name in ["Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "SimHei"]:
        if name in names:
            return name
    raise RuntimeError("A Chinese font is required, e.g. Noto Sans CJK SC.")


def observed_row(path, author):
    """Keep the original first-row graphics at their native PDF coordinates."""
    doc = fitz.open(path)
    page = doc[0]
    if page.rect != fitz.Rect(0, 0, 516, 306):
        raise ValueError(f"Unexpected source viewport: {path.name}")
    if bool(page.get_image_info()) != author:
        raise ValueError(f"Source type disagrees with output selection: {path.name}")
    # This is the second row's first panel in the archived Matplotlib stream.
    marker = b"Q q\n7 47 m\n92 47 l\n92 132 l\n7 132 l"
    content = page.read_contents()
    if content.count(marker) != 1:
        raise ValueError("Use the original issued PDF pair for this reproduction.")
    stream = content.partition(marker)[0] + b"Q\n"
    page.clean_contents()
    doc.update_stream(page.get_contents()[0], stream)
    page.clean_contents()
    page.set_cropbox(CROP)
    assert not page.get_text().strip()
    assert len(page.get_image_info()) == (3 if author else 0)
    return doc


def labels(data, author):
    matplotlib.rcParams.update({"font.family": choose_font(), "svg.fonttype": "none",
                                "svg.hashsalt": "nora-zh-qualitative", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(W/72, H/72), facecolor=PAPER)
    artists = []

    def text(x, y, value, align="left", size=8.5, color=INK, bold=False):
        artists.append(fig.text(x/W, 1-y/H, value, ha=align, va="center", color=color,
                                fontsize=size, weight="bold" if bold else "normal"))

    def box(x, y, width, height, fill):
        fig.add_artist(Rectangle((x/W, 1-(y+height)/H), width/W, height/H,
                                 facecolor=fill, linewidth=0, transform=fig.transFigure))

    def line(x, x_end, y):
        fig.add_artist(Line2D([x/W, x_end/W], [1-y/H]*2, color=RULE, linewidth=0.5,
                              transform=fig.transFigure))

    for row, (key, idx, _, title, gains, total) in enumerate(CASE_DATA):
        case = data[key][idx]
        swaps = case["swaps"]
        before, after = case["iou"][-2:]
        add = case["addition_contribution"]
        remove = case["removal_contribution"]
        net = case["delta_intersection"]
        assert abs(add + remove - net) < 0.0001
        assert abs(after - before - case["delta_iou_points"]) < 0.0001
        assert (swaps, round(after - before, 2)) == [(4, .18), (8, .70)][row]
        y = 3 + 137*row
        box(3, y, W-6, 17, BAND)
        text(7, y+8.6, title, size=9.1, bold=True)
        text(236, y+8.6, f"每种方法增、删各 {swaps} 个像素", "center", 8.4)
        text(438, y+8.6, f"IoU 提高的实例  {gains}/{total}", "right", 8.4, GREEN, True)
        headers = ["SAR 与标注轮廓" if author else "标注覆盖率",
                   "有界重配对（L）" if row == 0 else "动态空间吸引",
                   "独立排序（I）" if row == 0 else "ROH 排序",
                   "前景差异" if row == 0 else "交集变化"]
        footers = ["原生裁片" if author else "8 × 8 网格",
                   f"IoU  {before:.2f}", f"IoU  {after:.2f}", "框内局部放大"]
        for col, (header, footer) in enumerate(zip(headers, footers)):
            x = LEFT + (43 + 96*col)*SCALE
            text(x, y+25.8, header, "center", 8.7, bold=True)
            text(x, y+114, footer, "center", 8.4, MUTED)
        text(385, y+25.8, "整船交集变化", "center", 8.7, bold=True)
        for index, (label, amount) in enumerate([("新增贡献", add), ("移除贡献", remove), ("合计", net)]):
            v = y + 44 + 17*index
            text(335, v, label, size=8.6)
            text(437, v, f"{amount:+.3f}".replace("-", "−"), "right", 8.8,
                 GREEN if index == 2 else INK, index == 2)
        line(335, 437, y+69.5)
        text(335, y+96, "IoU 变化", size=8.7, bold=True)
        text(437, y+96, f"{case['delta_iou_points']:+.2f} 点", "right", 9.0, GREEN, True)
        text(7, y+127, "虚线表示标注轮廓，实线表示预测边界" if author
             else "深绿表示覆盖率高，虚线为 50% 标注等值线", size=8.1, color=MUTED)
        labels = ("仅 I 判为前景", "仅 L 判为前景") if row == 0 else ("新增交集", "减少交集")
        for x, color, label in zip((239, 345), (GREEN, RUST), labels):
            box(x, y+124, 6, 6, color)
            text(x+10, y+127, label, size=8.3)
    line(6, 439, 275)
    text(222.5, 283.5, "交集变化以原生像素面积为单位，IoU 差值由舍入前的数值计算。",
         "center", 8.2, MUTED)
    fig.canvas.draw()
    bounds = [obj.get_window_extent(fig.canvas.get_renderer()) for obj in artists]
    for j, rect in enumerate(bounds):
        assert fig.bbox.contains(*rect.p0) and fig.bbox.contains(*rect.p1)
        for k, other in enumerate(bounds[:j]):
            if rect.overlaps(other):
                raise ValueError(f"Label collision: {artists[j].get_text()} and {artists[k].get_text()}")
    pdf, svg = BytesIO(), BytesIO()
    fig.savefig(pdf, format="pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(svg, format="svg", metadata={"Date": None})
    plt.close(fig)
    return fitz.open(stream=pdf.getvalue(), filetype="pdf"), ET.fromstring(svg.getvalue())


def add_vector_layer(svg, page, row, y):
    markup = page.get_svg_image(text_as_path=False)
    item = ET.fromstring(markup)
    # References and clip paths are local to each Matplotlib panel.
    prefix = f"case{row}-"
    layer = ET.SubElement(svg, f"{{{SVG}}}g", {"id": "observed-case-" + str(row),
                        "transform": f"translate({LEFT} {y}) scale({SCALE})"})
    for node in item.iter():
        if node.get("id"):
            node.set("id", prefix + node.get("id"))
        for key, val in node.attrib.items():
            if val.startswith("url(#"):
                node.set(key, val.replace("url(#", "url(#" + prefix))
            if key.endswith("href") and val.startswith("#"):
                node.set(key, "#" + prefix + val[1:])
    layer.extend(item)


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--data", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--author", action="store_true")
    args = ap.parse_args()
    data = json.loads((args.data or args.source/"case_aggregates.json").read_text(encoding="utf-8"))
    dest, svg = labels(data, args.author)
    for row, (_, _, stem, _, _, _) in enumerate(CASE_DATA):
        y = 36 + 137*row
        with observed_row(args.source/(stem+".pdf"), args.author) as plate:
            rect = fitz.Rect(LEFT, y, LEFT+CROP.width*SCALE, y+CROP.height*SCALE)
            dest[0].show_pdf_page(rect, plate, 0)
            add_vector_layer(svg, plate[0], row, y)
    args.out.mkdir(exist_ok=True, parents=True)
    dest.save(args.out/"qualitative.pdf", garbage=4, deflate=True)
    ET.ElementTree(svg).write(args.out/"qualitative.svg", encoding="utf-8", xml_declaration=True)
    dest.close()


if __name__ == "__main__":
    main()
