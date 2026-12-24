"""从论文源码生成三张独立对比表和带正文编号的文献表。

在本文源稿目录执行 python table_refs.py，随后对 tables_only.tex 运行两遍 XeLaTeX。
本脚本仅读取现有 LaTeX 和方法参数，不需要图像、训练权重、预测结果或网络连接。
"""
from pathlib import Path
import csv
import re

ROOT = Path(__file__).resolve().parent
CITE = re.compile(r"\\cite\{([^}]+)\}")
BIB = re.compile(r"\\bibitem\{([^}]+)\}")
URL = re.compile(r"\\href\{([^}]+)\}\{([^}]+)\}")


def get(name):
    return (ROOT / (name + ".tex")).read_text(encoding="utf8")


def cited(s):
    return [key for m in CITE.findall(s) for key in m.split(",")]


def bibliography():
    return {BIB.match(line).group(1): line for line in get("references").splitlines() if line.strip()}


def cells(tex):
    for line in tex.splitlines():
        if line.count("&") == 13 and not line.startswith("方法"):
            yield [v.strip() for v in line.rstrip("%\\").split("&")]


def reference_columns(tex, dataset, numbers):
    """方法来源与报告该数值的文献分开，复评结果不填写外部数值来源。"""
    def ids(keys):
        return "[" + ", ".join(str(numbers[k]) for k in keys) + "]" if keys else ""
    out = []
    for row in cells(tex):
        name, data = row[:2]
        methods = cited(name)
        reports = cited(data)
        assert bool(methods) == (not name.startswith("TG-ShipNet")), row
        assert bool(reports) == data.startswith("文献"), row
        if reports:
            assert reports == (["exdacf"] if name.startswith("DACF-Net") else ["exlfg"])
        out.append([ids(methods), ids(reports)])
    assert sum(bool(m) for m, _ in out) == {"HRSID":28, "PSeg-SSDD":11, "Instance-RSDD":11}[dataset]
    return out


def build():
    bib = bibliography()
    pre = get("main").split(r"\begin{document}")[0]
    pre = re.sub(r"pdftitle=\{[^}]+\}", "pdftitle={TG-ShipNet 对比实验与方法文献}", pre)
    pre = pre.replace("top=25mm,bottom=24mm", "top=19mm,bottom=19mm")
    body = get("external") + "\n" + get("domains")
    tables = re.findall(r"\\begin\{table\}\[H\].*?\\end\{table\}", body, re.S)
    assert len(tables) == 3
    defs = get("domains").split(r"\subsection")[0]
    refs = set(cited("\n".join(tables) + get("domain_metrics")))
    assert refs <= set(bib)
    # 只收入表中引用的条目，保留它们在全文的数字编号。
    lines = []
    metadata = []
    for n, (key, line) in enumerate(bib.items(), 1):
        if key not in refs:
            continue
        lines.append(line.replace(r"\bibitem{", r"\bibitem[" + str(n) + "]{", 1))
        sources = URL.findall(line)
        title = URL.sub(lambda x: x.group(2), BIB.sub("", line)).strip().replace("--", "–")
        metadata.append([f"[{n}]", key, title, sources[0][0], " | ".join(p[0] for p in sources[1:])])
    footer = [
        "测试行使用同一套标注复评。星号表示 LFG-Net 增强版，双剑号表示 DACF-Net 采用 EdgeNeXt-B 与 Soft-NMS。各模型的训练条件和计时样本不同。",
        "CAT 指增强版 CAT Mask R-CNN。TG-ShipNet-G 为单主路，迁移指直接使用 HRSID 权重。各训练方法的初始化、预算和输入尺度不同。",
        "CAT 为增强版 CAT Mask R-CNN。限时训练的计算预算按对应微调组确定。隔离测试以采集景为单位，不能直接解释为港口隔离。",
    ]
    doc = [pre, r"\begin{document}", defs, r"\setcounter{table}{2}"]
    for t, note in zip(tables, footer):
        doc.extend([t, r"\noindent{\fontsize{9pt}{11pt}\selectfont " + note + r"\par}", r"\clearpage"])
    doc.extend([r"\renewcommand{\refname}{对比方法参考文献（保留原稿编号）}",
                r"\begingroup\fontsize{10.3pt}{14pt}\selectfont\raggedright",
                r"\begin{thebibliography}{99}", r"\setlength{\itemsep}{.4em}",
                *lines, r"\end{thebibliography}", r"\endgroup", r"\end{document}"])
    (ROOT / "tables_only.tex").write_bytes(("\n".join(doc) + "\n").encode("utf8"))
    (ROOT / "tables").mkdir(exist_ok=True)
    with (ROOT / "tables" / "references.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["正文编号", "引用键", "参考文献", "文献链接", "补充链接"])
        w.writerows(metadata)
    print("表中引文条目", len(metadata))


if __name__ == "__main__":
    build()
