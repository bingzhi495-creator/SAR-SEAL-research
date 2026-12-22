"""Build a compact standalone overview from the published numeric summaries."""
import argparse
from html import escape
import json
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parent / "results"
STAGES = {
    "final": "DINO 联合训练",
    "boundary": "边界监督",
    "readout": "冻结读出",
    "tuned": "读出调节",
    "controls": "匹配对照",
    "long": "完整 FIT 对照",
    "finish": "最终复验",
}
ROSTER = ("5202", "5203")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load(folder):
    cases = read(folder / "summary.json")["cases"]
    external = read(folder / "reserve.json")["results"]
    rows = []
    for key, case in cases.items():
        seeds = tuple(sorted(case["seeds"]))
        if not seeds or not set(seeds).issubset(ROSTER):
            raise ValueError("未知基座种子 " + key)
        ext = external.get(key, {})
        ap = mean(ext[s]["metrics"]["AP"] for s in seeds) if all(s in ext for s in seeds) else None
        per = {s: case["seeds"][s]["metrics"]["AP"] for s in seeds}
        rows.append(dict(name=key, seeds=seeds, per=per, ext=ap, **case["mean"]))
    return sorted(rows, key=lambda r: -r["AP"])


def threshold(name):
    if name.endswith("_wide"):
        return "−0.50"
    if name.endswith("_lower"):
        return "−0.25"
    if name.endswith("_higher"):
        return "+0.25"
    if name.endswith("_cut_low"):
        return "−0.30"
    if name.endswith("_cut_high"):
        return "+0.30"
    return "0"


def num(v):
    return "—" if v is None else f"{v:.3f}"


def delta(v):
    cls = "pos" if v > 0 else "neg" if v < 0 else ""
    return f'<b class="{cls}">{v:+.3f}</b>' if v else "0.000"


def table(headers, rows):
    header = "".join(f"<th>{t}</th>" for t in headers)
    body = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>'


def single(rows, ref, stages=False):
    headers = (["实验阶段"] if stages else []) + [
        "配置", "阈值", "5202 AP", "5203 AP", "DEV AP", "ΔAP", "AP75", "AP90", "外部 AP"]
    body = []
    for r in rows:
        # A one-seed configuration is compared only to its own baseline checkpoint.
        diff = mean(r["per"][s] - ref["per"][s] for s in r["seeds"])
        row = [STAGES[r["stage"]]] if stages else []
        row += ["<code>" + escape(r["name"]) + "</code>", threshold(r["name"])]
        row += [num(r["per"].get(s)) for s in ROSTER]
        row += ["<strong>" + num(r["AP"]) + "</strong>", delta(diff),
                num(r["AP75"]), num(r["AP90"]), num(r["ext"])]
        body.append(row)
    return table(headers, body)


def ensemble(path):
    if not path.is_file():
        return ""
    data = read(path)["cases"]
    extra=path.with_name("ensemble_long.json")
    if extra.is_file():
        for key,item in read(extra)["cases"].items():
            if key in data and item["sha256"]!=data[key]["sha256"]:
                raise ValueError("融合重算摘要不一致")
            data.setdefault(key,item)
    ref = data["prior"]["metrics"]["AP"]
    ranked = sorted(data, key=lambda name: -data[name]["metrics"]["AP"])
    top = ranked[0]
    ap = data[top]["metrics"]["AP"]
    body = []
    for name in ranked:
        row = data[name]
        scores = row["metrics"]
        effect = row["comparisons"].get("prior", {}).get("AP")
        interval = f"[{effect['lo']:+.3f}, {effect['hi']:+.3f}]" if effect else "—"
        body.append(["<code>" + escape(name) + "</code>", num(scores["AP"]),
                     delta(scores["AP"] - ref), interval, num(scores["AP75"]),
                     num(scores["AP90"]), f"{row['moved']:,}"])
    detail = table(["重排配置", "DEV AP", "ΔAP", "配对 95% 区间", "AP75", "AP90", "排名变化数"], body)
    return f"""
    <section class="fusion">
    <h2>六次前向 · 固定掩膜重排</h2>
    <p>每个方案只有一份融合导出。候选掩膜保持不变，增量只与历史融合结果 prior 比较。没有外部子集评分。</p>
    <div class="score"><span>prior　{num(ref)}</span><span>最高　{escape(top)}　<strong>{num(ap)}</strong></span>
    <span>ΔAP　{delta(ap-ref)}</span></div>
    <details><summary>查看 {len(body)} 份导出的重排结果</summary>{detail}</details></section>"""


def report():
    groups = {}
    for key in STAGES:
        folder = ROOT / key
        if key in ("controls", "long", "finish") and not (folder / "summary.json").exists():
            continue
        groups[key] = load(folder)
    ref = next(r for r in groups["tuned"] if r["name"] == "best")
    if ref["seeds"] != ROSTER:
        raise ValueError("双基座历史对照缺失")
    winners, panels = [], []
    for key, rows in groups.items():
        both = [r for r in rows if r["seeds"] == ROSTER]
        if both:
            winners.append(dict(both[0], stage=key))
        content = ""
        for seeds in (ROSTER, ("5202",), ("5203",)):
            selected = [r for r in rows if r["seeds"] == seeds]
            if selected:
                group = "双基座均值" if seeds == ROSTER else "单基座 " + seeds[0]
                content += f"<h3>{group} · {len(selected)} 项</h3>" + single(selected, ref)
        panels.append(f'<details><summary>{STAGES[key]}　<small>{key} · {len(rows)} 项</small></summary>{content}</details>')
    peak = max(winners, key=lambda r: r["AP"])
    tuned = {r["name"]: r for r in groups["tuned"] if r["seeds"] == ROSTER}
    pairs = []
    for tag in ("stock", "lower"):
        a, b = tuned["g576_" + tag], tuned["g624_" + tag]
        pairs.append([threshold(a["name"]), num(a["AP"]), num(b["AP"]), delta(b["AP"]-a["AP"]),
                      delta(b["AP75"]-a["AP75"]), delta(b["AP90"]-a["AP90"]), num(a["ext"]), num(b["ext"])])
    scale = table(["阈值", "576 AP", "624 AP", "ΔAP", "ΔAP75", "ΔAP90", "576 外部", "624 外部"], pairs)
    return STYLE + f"""
    <main><header>RF-DETR SEG NANO　 /　 HRSID DEV705　 /　 实例分割</header>
    <h1>算子接入实验概览</h1>
    <p>705 张开发集图像，1,782 个标注。AP 按 COCO 掩膜规则计算，增量单位为 AP 点。</p>
    <section><h2>单次前向 · 双基座平均</h2>
    <div class="score"><span>历史对照 best　<strong>{num(ref["AP"])}</strong></span>
    <span>最高　{escape(peak["name"])}　<strong>{num(peak["AP"])}</strong></span>
    <span>ΔAP　{delta(peak["AP"]-ref["AP"])}</span></div>
    <p>每阶段取表内双基座平均 AP 最高的一行，含复用对照。不同阶段有重合候选，不能把行数当作独立实验次数。</p>
    {single(winners,ref,True)}
    <p>阈值为二值化前的掩膜 logit 截点。lower 取 −0.25，wide 取 −0.50。boost 将细节残差乘 1.5，默认质量权重为 65%。cs、cp 为 96 步的第 9 块 SAR、普通分支，cf、cn 为 735 步的第 9 块 SAR、无分支。</p>
    </section>
    <section><h2>624 与 576 · 冻结权重对照</h2>
    <p>比较 g624 和 g576 的相同读出设置。以下差值为 624 减 576，检测输入与细节读出网格一起改变。</p>{scale}</section>
    <section><h2>浏览单次前向配置</h2>
    <p>各组按 DEV AP 降序显示。单基座行只减去 best 对应种子的 AP。外部 AP 来自 Instance-RSDD 作者训练子集 74 张图像，按本行相同基座汇总。</p>
    {''.join(panels)}</section>
    {ensemble(ROOT / 'ensemble.json')}
    <footer>开发集用于选型。最高值仅描述本轮筛选，不能据此推断独立测试收益。配对区间按图像来源重采样，未计入重新训练和多配置筛选的不确定性。</footer>
    </main></body></html>"""


STYLE = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RF-DETR 算子接入实验概览</title><style>
*{box-sizing:border-box}
body{margin:0;background:#f2f6f8;color:#193246;font:14px/1.65 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1230px;margin:auto;padding:28px clamp(12px,3vw,38px)}
header{color:#007367;letter-spacing:1.4px;font-size:12px;font-weight:bold}
h1,h2,h3{margin:0}h1{font-size:clamp(25px,3vw,34px)}h2{font-size:19px}h3{font-size:14px;margin:10px 0}
p,footer,small{color:#506978}p{margin:5px 0 10px}footer{font-size:13px}
section{background:white;border:1px solid #dbe5e9;border-radius:12px;margin:16px 0;padding:17px clamp(12px,2vw,24px)}
.score{display:flex;align-items:center;flex-wrap:wrap;gap:6px 34px;background:#eaf6f2;padding:12px 16px;margin:12px 0;border-radius:8px}
.score strong,.score b{font-size:21px}.score span{overflow-wrap:anywhere}
.fusion{border-top:3px solid #526491}.fusion .score{background:#eef1fc}
.pos{color:#006c5c}.neg{color:#a23821}
.scroll{overflow:auto;max-height:65vh}
table{width:100%;border-spacing:0;white-space:nowrap;font-size:13px}
td,th{text-align:right;padding:9px 11px;border-bottom:1px solid #e4ecf0}
th{background:#eff4f7;color:#455e70;position:sticky;top:0;z-index:1}
td:first-child,th:first-child{text-align:left;position:sticky;left:0}
th:first-child{z-index:2}td:first-child{background:white}
code{color:#124760;font-weight:bold}
tr:hover td{background:#eef9f6}
details{border-top:1px solid #dce6ea}
summary{cursor:pointer;padding:10px 0;color:#0c5267;font-weight:bold}
summary:hover{color:#007568}small{font-weight:400}
@media(max-width:650px){.score{flex-direction:column;align-items:start}.score strong,.score b{font-size:18px}td,th{padding:7px}main{padding-top:16px}}
</style></head><body>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    dest = parser.parse_args().out
    if dest.suffix.lower() not in (".html", ".htm"):
        parser.error("--out 应为 HTML 文件")
    page = report()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(page, encoding="utf-8")
