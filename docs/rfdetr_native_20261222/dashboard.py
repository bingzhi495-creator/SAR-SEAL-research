"""Build a standalone Chinese evaluation dashboard from public aggregate JSON only."""
import argparse
from hashlib import sha256
from html import escape
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent / "results"
STAGES = {"screen": "局部边界头", "spin": "局部方向增强", "consensus": "双供体一致修正",
          "views": "多视角融合", "registration": "视角配准", "extended": "扩展视角"}
VIEWS = {"two": 2, "four": 4, "six": 6, "eight": 8, "square": 8, "all": 16}
SEEDS = ("5202", "5203")
SCORES = ("AP", "AP50", "AP75", "AP90", "APs", "APm", "APl", "AR100")


def read(path):
    return json.loads(path.read_bytes())


def fmt(value):
    return "—" if value is None else f"{value:.3f}"


def signed(value):
    if abs(value) < 1e-10:
        return "0.000"
    cls = "up" if value > 0 else "down"
    return f'<b class="{cls}">{value:+.3f}</b>'


def interval(pair):
    if not pair:
        return "—"
    return f"[{pair['lo']:+.3f}, {pair['hi']:+.3f}]"


def table(labels, rows):
    headers = "".join(f"<th>{name}</th>" for name in labels)
    body = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{headers}</tr></thead><tbody>{body}</tbody></table></div>'


def passes(name, stage):
    if name == "stock":
        return 0
    if name.endswith("_rot"):
        return 4
    if name.endswith(("_wider", "_force", "_dihedral", "_tight")) or (
            stage == "spin" and name.endswith("_swap")):
        return 8
    return 1


def fusion_cost(name, sources):
    if name.startswith("agree_"):
        return 6, 0
    prefix = max((s for s in sources if name.startswith(s + "_")), key=len)
    source = sources[prefix]
    if "scheme" in source:
        return len(source["inputs"]), passes(source["source"], "spin")
    # One export directory may include both a smaller and a larger set of views.
    scheme = name[len(prefix) + 1:].split("_")[0]
    arm = next(iter(source["inputs"].values()))["arm"]
    return VIEWS[scheme], passes(arm, "spin")


def load():
    unique, all_rows = {}, []
    references, samples = {}, set()
    for stage in STAGES:
        path = ROOT / stage / "summary.json"
        if stage == "extended" and not path.is_file():
            continue
        data = read(path)
        if (data["split"], data["images"], data["annotations"], data["groups"], data["draws"]) != (
                "DEV705", 705, 1782, 28, 1000):
            raise ValueError("Unexpected evaluation split in " + stage)
        single = "cases" in data
        samples.add(data["weights_i32le_sha256" if single else "weights"])
        if len(samples) > 1:
            raise ValueError("Mismatched resampling weights")
        records = data["cases"] if single else data["results"]
        for name, record in records.items():
            if single:
                seeds = record["seeds"]
                if set(seeds) != set(SEEDS) or data["ref"] != "stock":
                    raise ValueError("Expected paired 5202 and 5203 singles")
                identity = tuple(seeds[s]["sha256"] for s in SEEDS)
                per_seed = [seeds[s]["metrics"]["AP"] for s in SEEDS]
                scores = record["mean"]
                pair = record["vs_ref"]["paired_mean"]["AP"]
                calls, heads = 1, passes(name, stage)
            else:
                identity = (record["sha256"],)
                per_seed = []
                scores = record["metrics"]
                pair = record["comparisons"].get("agree_base", {}).get("AP")
                calls, heads = fusion_cost(name, data["sources"])
            if name in ("stock", "agree_base") and references.setdefault(name, identity) != identity:
                raise ValueError("Reference predictions changed in " + stage)
            row = dict(name=name, stage=stage, metrics=scores, pair=pair, calls=calls,
                       heads=heads, per_seed=per_seed, identity=identity, aliases=[])
            all_rows.append(row)
            if identity in unique:
                original = unique[identity]
                if original["metrics"] != scores:
                    raise ValueError("Scores differ for identical predictions")
                if name != original["name"] and name not in original["aliases"]:
                    original["aliases"].append(name)
            else:
                unique[identity] = row
    return list(unique.values()), all_rows


def winners(rows):
    return max(rows, key=lambda r: r["metrics"]["AP"])


def cost(row):
    return f'{row["calls"]} / {row["heads"]}'


def losses(row, reference):
    scores = row["metrics"]
    old = reference["metrics"]
    drops = [f"{k} {signed(scores[k]-old[k])}" for k in SCORES
             if scores.get(k) is not None and old.get(k) is not None and scores[k] < old[k] - 1.e-9]
    return "、".join(drops) if drops else "所列指标无回落"


def metrics_table(rows, reference, compact=False):
    headers = ["配置", "检测 / 局部", "AP", "ΔAP", "配对 95% 区间", "AP50", "AP75", "AP90", "APs"]
    if not compact:
        headers += ["APm", "APl", "AR100"]
    body = []
    for r in rows:
        m = r["metrics"]
        diff = m["AP"] - reference["metrics"]["AP"]
        if r["pair"] and abs(r["pair"]["delta"] - diff) > 1e-8:
            raise ValueError("Unexpected paired reference for " + r["name"])
        title = f'<code>{escape(r["name"])}</code>'
        if r["per_seed"]:
            title += "<small>5202 / 5203　" + " / ".join(map(fmt, r["per_seed"])) + "</small>"
        if r["aliases"] and not compact:
            title += "<small>同一导出　" + escape("、".join(r["aliases"])) + "</small>"
        same = r["identity"] == reference["identity"]
        body.append([title, cost(r), "<b>" + fmt(m["AP"]) + "</b>", signed(diff),
                     "参照" if same else interval(r["pair"])] +
                    [fmt(m.get(k)) for k in SCORES[1:5 if compact else None]])
    return table(headers, body)


def dev_section(title, rows, reference, picks, note):
    display = [reference] + [r for r in picks if r["identity"] != reference["identity"]]
    text = f"<section><h2>{title}</h2><p>{note}</p>" + metrics_table(display, reference, True)
    peaks = []
    for k in ("AP75", "AP90"):
        top = max(rows, key=lambda r: r["metrics"][k])
        peaks.append(f'{k} {fmt(top["metrics"][k])} <code>{escape(top["name"])}</code>')
    text += '<p class="foot">本组最高　' + '　·　'.join(peaks) + '</p>'
    for r in display[1:]:
        text += f'<p class="foot"><code>{escape(r["name"])}</code> 相对参照　{losses(r, reference)}</p>'
    for key, label in STAGES.items():
        candidates = sorted((r for r in rows if r["stage"] == key), key=lambda r: -r["metrics"]["AP"])
        if candidates:
            text += f"<details><summary>{label} · {len(candidates)} 项</summary>"
            text += metrics_table(candidates, reference) + "</details>"
    return text + "</section>"


def official(rows):
    plan_path, report_path = ROOT / "plan.json", ROOT / "official.json"
    text = '<section class="official"><h2>HRSID 官方 PNG 测试划分</h2>'
    text += '<p>项目历史上已接触该测试集并用于选型。本轮只报告预先锁定的方案，不能视作首次盲测。</p>'
    if not plan_path.is_file():
        return text + "<p>尚未载入锁定方案，暂不展示测试分数。</p></section>"
    plan = read(plan_path)
    fusion = plan["fusion"]
    names = [plan["primary_single"], plan["patch_tta"], fusion["candidate"]]
    roles = ["单次主方案", "局部八方向", f'融合方案（检测 {VIEWS[fusion["views"]]} 次）']
    text += "<p>锁定方案　" + "　·　".join(
        f"{role} <code>{escape(name)}</code>" for role, name in zip(roles, names)) + "</p>"
    matches = [r for r in rows if r["name"] == fusion["candidate"]]
    if matches and any(r["identity"] != (fusion["reference"],) for r in matches):
        raise ValueError("Fusion DEV digest differs from plan")
    if not matches:
        text += "<p>当前 DEV 汇总未包含锁定融合方案，无法核对它的预测摘要。</p>"
    for name in plan["single"]:
        identity = tuple(plan["dev"][s]["id"][name] for s in SEEDS)
        if not any(r["name"] == name and r["identity"] == identity for r in rows):
            raise ValueError("Single DEV digest differs from plan for " + name)
    if not report_path.is_file():
        return text + "<p>尚未载入官方评估结果。</p></section>"
    report = read(report_path)
    if (report["split"], report["images"], report["annotations"]) != ("HRSID official PNG TEST", 1962, 5922):
        raise ValueError("Unexpected official test population")
    if report["selection_sha256"] != sha256(plan_path.read_bytes()).hexdigest():
        raise ValueError("official.json does not match the selected plan")
    if ({k: v["members"] for k, v in report["groups"].items()} !=
            {k: [k + "_" + s for s in SEEDS] for k in plan["single"]}):
        raise ValueError("Different locked single models")
    text += (f'<p>{report["images"]:,} 张图像 · {report["annotations"]:,} 个标注。'
             '单模型行是两份基座成绩的平均，融合行只有一份预测。ΔAP 仅与本测试划分的 stock 比较。</p>')

    def scores(view):
        base = report["groups"]["stock"][view]
        data = []
        for name in ["stock", *names]:
            if name == fusion["candidate"]:
                m = report["arms"]["fusion"][view]["metrics"]
                suffix = "融合导出"
            else:
                g = report["groups"][name]
                m = g[view]
                suffix = " / ".join(fmt(report["arms"][a][view]["metrics"]["AP"]) for a in g["members"])
            data.append([f"<code>{escape(name)}</code><small>{suffix}</small>", fmt(m["AP"]),
                         signed(m["AP"] - base["AP"]), *[fmt(m[k]) for k in ("AP50", "AP75", "AP90", "APs")]])
        return table(["配置", "AP", "ΔAP", "AP50", "AP75", "AP90", "APs"], data)
    text += scores("official")
    for key, label in (("empty_raster_sensitivity", "排除空栅格"), ("image_identity_sensitivity", "按图像身份筛选")):
        if key in report["views"]:
            v = report["views"][key]
            text += f'<details><summary>敏感性分析 · {label} · {v["images"]} 张 / {v["annotations"]} 个标注</summary>{scores(key)}</details>'
    return text + "</section>"


STYLE = """
:root{color:#183039;background:#f3f6f5;font:15px/1.65 "Segoe UI","Microsoft YaHei",sans-serif}
body{margin:auto;padding:28px 20px;max-width:1190px;font-variant-numeric:tabular-nums}
h1,h2,h3,p{margin:0 0 .6rem}h1{font-size:clamp(24px,4vw,34px)}h2{font-size:21px}h3{font-size:16px}
header{padding:10px 2px}.eyebrow{font-weight:700;color:#097566;letter-spacing:.09em}
section,article{background:white;border:1px solid #dae5e1;border-radius:14px;padding:20px}
section{margin:16px 0}.official{border-top:5px solid #405f92}
.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:13px}
article{border-top:4px solid #168674}strong{display:block;font-size:33px}
p,small{color:#526b70}code{font:600 14px/1.6 Consolas,monospace;color:#213d50;overflow-wrap:anywhere}
.up{color:#03725f}.down{color:#b23825}.foot,footer{font-size:14px}.foot{margin:.45em 0}
.scroll{overflow:auto;margin:.6em 0}table{width:100%;border-collapse:collapse;white-space:nowrap;text-align:right;font-size:14px}
th,td{padding:9px 11px;border-bottom:1px solid #e5edea}th{background:#edf4f2;color:#405a5c}
td:first-child,th:first-child{text-align:left}td small{display:block}tr:hover{background:#f0f9f6}
details{border-top:1px solid #dae5e1;margin-top:10px}summary{color:#155d5a;font-weight:600;padding:10px 0;cursor:pointer}
@media(max-width:750px){body{padding:14px 9px}.cards{grid-template-columns:1fr}section,article{padding:13px}strong{font-size:27px}}
"""


def card(label, row, reference):
    score = row["metrics"]["AP"]
    return (f'<article><h3>{label}</h3><code>{escape(row["name"])}</code><strong>{fmt(score)}</strong>'
            f'{signed(score - reference["metrics"]["AP"])}　相对 {fmt(reference["metrics"]["AP"])}'
            f'<br>配对区间　{interval(row["pair"])}</article>')


def page():
    rows, raw = load()
    singles = [r for r in rows if r["per_seed"]]
    fused = [r for r in rows if not r["per_seed"]]
    stock = next(r for r in singles if r["name"] == "stock")
    prior = next(r for r in fused if r["name"] == "agree_base")
    one, eight = [winners(r for r in singles if r["heads"] == n) for n in (1, 8)]
    best = winners(fused)
    text = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RF-DETR 原图边界与多视角融合</title><style>{STYLE}</style></head><body>
<header><div class="eyebrow">HRSID　/　DEV 705　/　实例分割</div>
<h1>RF-DETR 原图边界与多视角融合</h1>
<p>各预算下的最高 AP。单模型与上轮单模型比较，融合与上轮六次前向比较。DEV 用于选型。</p></header>
<div class="cards">"""
    text += card("检测 1 次 · 局部头 1 次", one, stock)
    text += card("检测 1 次 · 局部头 8 次", eight, stock)
    text += card(f'多视角融合 · 检测 {best["calls"]} 次', best, prior)
    text += """</div><section><b>如何读表</b>
<p class="foot">检测 / 局部表示检测器总前向次数与每个视角的局部头调用次数。AP 使用 COCO 掩膜评估，每图最多 100 个预测，差值为百分点。</p>
<p class="foot">705 张图像，1,782 个标注。按文件名前缀划分的 28 组做 1,000 次配对重采样，列出 ΔAP 的 95% 分位区间。区间只反映固定预测下的样本波动，未校正多次选型或训练随机性。</p></section>"""
    text += dev_section("单模型 · 一次检测器前向", singles, stock, [one, eight],
                        "两份基座分别推理，表中 AP 取等权均值。配置下方按 5202、5203 列出各自 AP。"
                        "局部头多方向增强复用检测结果。")
    highlights = []
    for key in STAGES:
        subset = [r for r in fused if r["stage"] == key and r is not prior]
        if subset:
            highlights.append(winners(subset))
    text += dev_section("融合 · 每种配置一份导出", fused, prior, highlights,
                        "各阶段列出新增候选中 AP 最高的一项，供体一致修正沿用上轮六次前向的候选。"
                        "融合结果含跨基座或跨视角信息，计算量不同。")
    text += official(raw)
    text += (f'<footer>数据来自同目录 results 下的聚合结果。DEV 共 {len(raw)} 条记录，'
             f'按预测摘要合并为 {len(rows)} 项。折叠表按 AP 降序显示，同一导出的异名保留在首条记录下。'
             '“—”表示无对应报告值。</footer></body></html>')
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    dest = parser.parse_args().out
    if dest.suffix.lower() not in {".html", ".htm"}:
        parser.error("--out requires a new .html or .htm file")
    html = page()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x", encoding="utf-8") as stream:
        stream.write(html)
