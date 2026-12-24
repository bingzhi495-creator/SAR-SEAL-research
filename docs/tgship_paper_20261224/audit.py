"""核对 LaTeX、编译日志、对照表、引用和定性图，输出独立 CSV 表及汇总。

用法：python audit.py 含main.pdf的目录 输出目录
公开仓库不提供含原始切片的插图。此脚本面向具备完整素材的本地版本。
"""
from pathlib import Path
import csv
import hashlib
import json
import re
import sys
import fitz

sys.path.insert(0, str(Path(__file__).resolve().parent))
from table_refs import reference_columns, cited

HERE = Path(__file__).resolve().parent


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def rows(tex, dataset):
    section = ""
    groups = []
    for line in tex.splitlines():
        if line.startswith(r"\multicolumn{14}"):
            z = line.split(r"\heiti ")[-1].split("}")[0]
            section = z.strip()
        elif line.count("&") == 13 and not line.startswith("方法"):
            values = [x.strip() for x in line.rstrip("%\\").split("&")]
            assert section and len(values) == 14
            values = [re.sub(r"\\cite\{[^}]+\}", "", t).replace("~", "").replace("$", "").replace("^{*}", "*")
                      .replace(r"^{\ddagger}", "‡").replace(r"^{\ast}", "*")
                      .replace(r"\pm", "±").replace("--", "") for t in values]
            groups.append([dataset, section] + values)
    return groups


def main(work, out):
    if not __debug__:
        raise RuntimeError("请勿用 -O 禁用核查")
    out.mkdir(parents=True, exist_ok=True)
    def tex(k):
        f = HERE / (k + ".tex")
        assert f.read_bytes() == (work / f.name).read_bytes(), f
        return f.read_text(encoding="utf8")
    src = tex("main")
    body = "\n".join(tex(n) for n in re.findall(r"\\input\{([^}]+)\}", src) + ["overview", "domain_metrics"])
    labels = re.findall(r"\\label\{([^}]+)\}", body)
    refs = re.findall(r"\\(?:eqref|ref)\{([^}]+)\}", body)
    assert len(labels) == len(set(labels)) and set(refs) <= set(labels)
    keys = list(dict.fromkeys(k for m in re.findall(r"\\cite\{([^}]+)\}", body) for k in m.split(",")))
    assert keys == re.findall(r"\\bibitem\{([^}]+)\}", tex("references"))
    assert not re.search(r"\\(?:color|textcolor|rowcolor|cellcolor|columncolor|pagecolor)\b", body + src)
    log = (work / "main.log").read_text(encoding="utf8", errors="replace")
    for flag in ("Overfull", "Missing character", "undefined references", "multiply defined",
                 "LaTeX Error", "Rerun to get", "undefined on input line"):
        assert flag not in log, flag
    figures = work / "figures"
    read = lambda f: json.loads((figures / f).read_bytes())
    trace = read("figure_trace.json")
    rsdd = read("rsdd_trace.json")
    assert trace["source"] == rsdd["drawing"] == sha(HERE / "qualitative.py")
    assert rsdd["source"] == sha(HERE / "rsdd_qual.py")
    for grp in ["general", "special", "ssdd", "ablate", "rsdd"]:
        data = rsdd if grp == "rsdd" else trace[grp]
        assert data["png"] == sha(figures / f"qual_{grp}.png") and len(data["images"]) == 4
    for img in re.findall(r"\\includegraphics\[[^\]]+\]\{(.*?)\}", body):
        assert (work / img).is_file()
    doc = fitz.open(work / "main.pdf")
    colored, panels = [], []
    for page in doc:
        n = page.number + 1
        if page.get_images():
            panels.append(n)
        text = page.get_text()
        assert "??" not in text and len(text) > 140, n
        # 非黑文字只允许落在插入的五幅结构图内部。
        bounds = {4:(70,274), 5:(497,697), 6:(507,704), 7:(451,643), 9:(211,405)}
        rects = [fitz.Rect(71, bounds[n][0], 524, bounds[n][1])] if page.get_xobjects() else []
        for b in page.get_text("dict", flags=0)["blocks"]:
            for line in b.get("lines", []):
                for t in line["spans"]:
                    x, y, w, h = t["bbox"]
                    assert 0 <= x < w <= page.rect.width and 0 <= y < h <= page.rect.height, (n, t)
                    if t["color"]:
                        assert any(fitz.Point((x+w)/2, (y+h)/2) in r for r in rects), (n, t)
                        colored.append(n)
        if not rects:
            for path in page.get_drawings():
                for c in [path.get("color"), path.get("fill")]:
                    assert c is None or max(c) == min(c), (n, c)
    assert len(set(colored)) == 5 and len(panels) == 5
    ssdd, rsdd = tex("domain_metrics").split(r"\newcommand{\RSDDrows}")
    tables = {}
    for dataset, s, count, i, test in [
        ("HRSID", tex("external"), 36, 15, ("Mask R-CNN", "64.818", "65.318")),
        ("PSeg-SSDD", ssdd, 21, 17, ("60.187", "66.143", "61.341")),
        ("Instance-RSDD", rsdd, 19, 18, ("55.057", "71.485", "70.519")),
    ]:
        r = rows(s, dataset)
        citations = reference_columns(s, dataset, {key:n for n,key in enumerate(keys,1)})
        assert len(citations) == len(r)
        # 按 PDF 内部目标逐条核对，不能只检查是否存在方括号。
        expected = cited(s.split(r"\begin{tabular*}")[-1].split(r"\end{tabular*}")[0])
        found = [link["nameddest"][5:] for link in doc[i-1].get_links()
                 if link.get("nameddest","").startswith("cite.") and link.get("page",-1) >= 0]
        assert sorted(found) == sorted(expected), (dataset, found, expected)
        assert len(r) == count, (dataset, len(r))
        assert all(t in doc[i-1].get_text() for t in test), dataset
        assert all(all(v in doc[i-1].get_text() for v in re.findall(r"\d+\.\d+", " ".join(row[4:]))) for row in r)
        head = ["数据集", "分组", "方法", "划分" if dataset == "HRSID" else "整图视图数", "参数量_M",
                "AP", "AP50", "AP75", "AP_S", "AP_M", "AP_L", "虚警", "漏警", "缺失率_%", "外溢率_%", "FPS"]
        with (out / (dataset + ".csv")).open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(head + ["方法或基础架构文献", "数值来源文献"])
            writer.writerows(a + b for a, b in zip(r, citations))
        tables[dataset] = dict(rows=count, page=i, cited_methods=sum(bool(x) for x,_ in citations),
                               cited_results=sum(bool(y) for _,y in citations))
    result = dict(pages=len(doc), tables=body.count(r"\begin{table}"), figures=body.count(r"\begin{figure}"),
                  references=len(keys), comparisons=tables, vector_pages=sorted(set(colored)),
                  qualitative_pages=panels)
    numbers = {int(m) for page in doc for m in re.findall(r"(?m)^\((\d+)\)\s*$", page.get_text())}
    assert numbers == set(range(1, 32)), numbers
    result["equations"] = len(numbers)
    print(result)
    (out/"audit.json").write_bytes((json.dumps(result, ensure_ascii=False, indent=2)+"\n").encode("utf8"))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:3]))
