"""Render an offline report from public aggregate JSON. No predictions or weights."""
import argparse
from hashlib import sha256
from html import escape
import json
import math
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parent / "results"
METRICS = ("AP", "AP50", "AP75", "AP90", "AP95")
SYSTEMS = {"own": "自研检测器", "extended": "自研检测器 + RF-DETR"}
SPLITS = {"val": (552, 1912, 20), "test": (1962, 5922, 136)}
DESCRIPTIONS = {
    "coarse": "双栅格基线", "coarse_one": "基线去除备选",
    "main": "原像素修正", "main_one": "修正后去除备选",
    "main_quality": "调整质量与检测权重", "main_certainty": "检测与确定性排序",
    "main_raw": "仅检测分排序", "grid": "修正后的面积场",
    "integer": "整数轮廓投票", "afix": "只修正面积场", "vfix": "只修正轮廓场",
}
EXTRA = ("cnn_sweep", "cnn_refine", "cnn_detail_grid", "rf_detail", "duo_detail",
         "scalezoom_detail", "tight_detail")


def check(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def score_file(path, split):
    doc = read(path)
    check(doc["split"] == split and (doc["images"], doc["annotations"], doc["groups"]) == SPLITS[split],
          "Wrong split or counts in " + path.name)
    check(doc["metric"] == "COCO segm" and doc["units"] == "percent" and doc["max_dets"] == [1, 10, 100],
          "Wrong evaluation protocol in " + path.name)
    for name, item in doc["results"].items():
        check(re.fullmatch(r"[a-zA-Z0-9_.-]+", name) and
              all(number(item["metrics"][m]) and 0 <= item["metrics"][m] <= 100.000001 for m in METRICS),
              "Invalid arm or metric in " + path.name)
    return doc


def load(root=ROOT):
    plan = read(root / "plan.json")
    pin = digest(root / "plan.json")
    check(set(plan["systems"]) == set(SYSTEMS), "Unexpected systems")
    seal = root / "test_predictions.json"
    proof = read(seal) if seal.is_file() else None
    if proof is not None:
        check(proof["pin"] == pin, "TEST predictions refer to another plan")
    data = {"val": {}, "test": {}, "speed": {}, "extra": {}, "verified": set(), "pin": pin}
    for system, cfg in plan["systems"].items():
        primary, arms, tag = cfg["primary"], cfg["arms"], cfg["outputs"]
        check(primary in arms and "coarse" in arms and len(set(arms)) == len(arms), "Invalid arm roster")
        check(re.fullmatch("[a-zA-Z0-9_-]+", tag), "Expected a validation summary stem")
        p = root / (tag + ".json")
        check(digest(p) == plan["val_pins"][tag], "Validation summary differs from frozen plan")
        val = score_file(p, "val")
        for arm in arms:
            check(abs(val["results"][arm]["metrics"]["AP"] - cfg["validation"][arm]["AP"]) < 1.e-9,
                  "Frozen validation AP mismatch")
        data["val"][system] = val
        testfile = root / ("test_" + system + ".json")
        if testfile.is_file():
            test = score_file(testfile, "test")
            check(set(test["results"]) == set(arms) and test["base"] == "coarse", "Unexpected TEST controls")
            for arm, entry in test["results"].items():
                if proof is not None:
                    rec = proof["systems"][system]["outputs"][arm]
                    check(entry["sha256"] == rec["sha256"] and rec["config"] == cfg["validation"][arm]["config"],
                          "TEST prediction digest or configuration mismatch")
                for field, interval in entry.get("vs_base", {}).items():
                    diff = entry["metrics"][field] - test["results"]["coarse"]["metrics"][field]
                    check(abs(diff - interval["delta"]) < 1.e-9 and interval["lo"] <= interval["hi"],
                          "Broken paired comparison")
            data["test"][system] = test
            verify = root / ("verify_" + system + ".json")
            if verify.is_file():
                other = read(verify)
                record = test["results"][primary]
                check(other["name"] == primary and other["split"] == "test"
                      and other["sha256"] == record["sha256"] and other["exact_detections_and_order"]
                      and all(abs(other["metrics"][m] - record["metrics"][m]) < 1.e-9 for m in METRICS),
                      "Primary readback mismatch")
                data["verified"].add(system)
        speed = root / ("speed_" + system + ".json")
        if speed.is_file():
            row = read(speed)
            check((row["system"], row["primary"], row["split"]) == (system, primary, "val")
                  and row["total_parameters"] == sum(row["parameters"].values())
                  and all(number(row[k]) and row[k] > 0 for k in
                          ("mean_ms", "median_ms", "p95_ms", "fps", "batch", "images"))
                  and abs(row["fps"] * row["mean_ms"] - 1000) < .1, "Inconsistent speed record")
            data["speed"][system] = row
    for tag in EXTRA:
        p = root / (tag + ".json")
        if p.is_file():
            data["extra"][tag] = score_file(p, "val")
    paired = root / "paired_val.json"
    if paired.is_file():
        record = read(paired)
        check(record["split"] == "val" and record["draws"] > 0 and
              (record["images"], record["annotations"], record["groups"]) == SPLITS["val"],
              "Unexpected validation bootstrap")
        docs = dict(data["extra"])
        docs.update({cfg["outputs"]: data["val"][key] for key, cfg in plan["systems"].items()})
        lookup = {tag + "." + arm: item for tag, doc in docs.items() for arm, item in doc["results"].items()}
        data["pairs"] = []
        data["draws"] = record["draws"]
        for pair in record["pairs"]:
            left, right = pair["reference"], pair["candidate"]
            if left not in lookup or right not in lookup:
                continue
            check(all(lookup[k]["sha256"] == record["prediction_sha256"][k] for k in (left, right)),
                  "Validation bootstrap prediction mismatch")
            for field, interval in pair["paired"].items():
                diff = lookup[right]["metrics"][field] - lookup[left]["metrics"][field]
                check(abs(diff - interval["delta"]) < 1.e-9 and interval["lo"] <= interval["hi"],
                      "Broken validation comparison")
            data["pairs"].append(pair)
            if left == right.split(".")[0] + ".coarse":
                lookup[right]["vs_base"] = pair["paired"]
    return plan["systems"], data


def fmt(x):
    return f"{x:.3f}"


def signed(x):
    return f"{x:+.3f}" if abs(x) >= .0005 else "0.000"


def table(headers, rows):
    h = "".join("<th scope='col'>" + x + "</th>" for x in headers)
    return "<div class='scroll'><table><thead><tr>" + h + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"


def summary(entry, primary, title, status=""):
    ref = entry["results"]["coarse"]["metrics"]
    row = entry["results"][primary]
    scores = row["metrics"]
    difference = scores["AP"] - ref["AP"]
    info = row.get("vs_base", {}).get("AP")
    note = ""
    if info:
        note = f"　配对 95% 区间 [{signed(info['lo'])}, {signed(info['hi'])}]"
    detail = "".join(f"<div>{m}<strong>{fmt(scores[m])}</strong></div>" for m in METRICS[1:])
    return f"""<article><div class="kicker">{title}　<span>已冻结</span></div>
<h3>{escape(primary)}</h3><div class="hero">{fmt(scores['AP'])} <small>mask AP</small></div>
<div class="strip">{detail}</div><p>相对本系统 coarse　<b>{signed(difference)}</b>{note}</p>{status}</article>"""


def metric_table(doc, names, primary=None):
    results = doc["results"]
    rows = []
    for name in names:
        rec = results[name]
        role = "主配置" if name == primary else "对照" if primary else "探索"
        comment = DESCRIPTIONS.get(name, "") if primary else ""
        cols = "".join(f"<td>{fmt(rec['metrics'][m])}</td>" for m in METRICS)
        attr = " class='primary'" if name == primary else ""
        if primary:
            base = results["coarse"]["metrics"]
            numbers = " ".join(str(rec["metrics"][m] - base[m]) for m in METRICS)
            attr += f" data-deltas='{numbers}'"
            cols += f"<td class='change'>{signed(rec['metrics']['AP'] - base['AP'])}</td>"
        rows.append(f"<tr{attr}><th scope='row'><code>{escape(name)}</code> <span>{role}</span>"
                    f"<small>{comment}</small></th>{cols}</tr>")
    headers = ["读出配置", *METRICS]
    if primary:
        headers.append("<span class='measure'>ΔAP</span>")
    return table(headers, rows)


def intervals(pairs):
    rows = []
    for pair in pairs:
        cells = ""
        for field in METRICS[:3]:
            ci = pair["paired"][field]
            cells += (f"<td>{signed(ci['delta'])}"
                      f"<small>[{signed(ci['lo'])}, {signed(ci['hi'])}]</small></td>")
        rows.append(f"<tr><th scope='row'><code>{escape(pair['reference'])}</code></th>"
                    f"<td><code>{escape(pair['candidate'])}</code></td>{cells}</tr>")
    return table(["参照", "候选", "ΔAP", "ΔAP50", "ΔAP75"], rows)


def panel(split, systems, data):
    img, gt, groups = SPLITS[split]
    label = "历史测试" if split == "test" else "开发验证"
    title = "官方测试划分" if split == "test" else "验证划分"
    lead = ("原始标注全部保留。该划分在项目历史上已被使用，与训练集有图像重复。仅报告预先锁定的配置。"
            if split == "test" else "使用 3,090 张训练图以外的 20 个场景选型。相同预测可产生多个读出，不能按独立训练次数解释。")
    html = f"""<section class="panel" id="{split}"><div class="kicker">{label}　/　{img:,} 图　·　{gt:,} 个标注　·　{groups} 个来源前缀</div>
<h2>{title}</h2><p>{lead}</p><div class="pair">"""
    for system, label in SYSTEMS.items():
        doc = data[split].get(system)
        primary = systems[system]["primary"]
        if doc:
            note = ""
            if split == "test" and system in data["verified"]:
                note = "<small>已核对交付的 COCO 数组及五项分数</small>"
            html += summary(doc, primary, label, note)
        else:
            html += f"<article><div class='kicker'>{label}</div><h3>{escape(primary)}</h3><p>本次报告未载入该项测试分数。</p></article>"
    html += "</div>"
    if not data[split]:
        return html + "</section>"
    if split == "test":
        draws = {entry.get("draws", 0) for entry in data[split].values()}
        if len(draws) == 1 and min(draws) > 0:
            html += f"<p>区间采用 {min(draws):,} 次配对来源重采样，仅描述固定预测下的样本波动。参照为同一系统的 coarse。</p>"
    elif data.get("pairs"):
        html += (f"<p>按场景前缀配对重采样 {data['draws']:,} 次，给出固定预测下的 95% 百分位区间。"
                 "验证集用于选型，区间未校正多重比较，也未覆盖重新训练的波动。</p>"
                 "<details class='sheet'><summary>验证集配对差值与区间</summary>"
                 "<p>候选减去参照，单位为百分点。scale_detail 为自研系统，hybrid_detail 为扩展系统。</p>"
                 + intervals(data["pairs"]) + "</details>")
    html += """<section class="sheet"><div class="row"><h3>读出对照</h3>
<div class="tools"><label>差值指标 <select class="metric">""" + "".join(
        f"<option>{m}</option>" for m in METRICS) + """</select></label>
<label>显示 <select class="mode"><option value="all">全部对照</option>
<option value="primary">主配置与基线</option></select></label></div></div>
<p>差值按未舍入数据计算，单位为百分点。左侧为下降，右侧为提高。选择指标只改变差值列与图形。</p>"""
    for system, doc in data[split].items():
        cfg = systems[system]
        names = [cfg["primary"], "coarse"] + [n for n in cfg["arms"] if n not in (cfg["primary"], "coarse")]
        html += f"<h4>{SYSTEMS[system]}</h4>" + metric_table(doc, names, cfg["primary"])
        if split == "val":
            additional = [key for key in doc["results"] if key not in names]
            if additional:
                html += (f"<details><summary>该系统仅在验证集探索的其他配置 · {len(additional)} 项</summary>"
                         + metric_table(doc, additional) + "</details>")
    html += """<p>coarse 与 main 对比原像素修正。后缀 one 表示关闭低分备选。main_quality 与 main_certainty 采用不同的排序权重，两套系统的主配置分别锁定。横向差异还包含检测输入与筛选阈值的变化。</p></section>"""
    if split == "val" and data["extra"]:
        html += """<details class="sheet"><summary>更多验证探索</summary><p>下列读出使用不同的检测来源或推理设置。相同名称只在同一份汇总内解释，不含真值框诊断。</p>"""
        for tag, doc in data["extra"].items():
            html += (f"<details><summary>{escape(tag)} · {len(doc['results'])} 项</summary>" +
                     metric_table(doc, list(doc["results"])) + "</details>")
        html += "</details>"
    return html + "</section>"


def timing(systems, data):
    rows = []
    for key, title in SYSTEMS.items():
        item = data["speed"].get(key)
        header = f"<th scope='row'>{title}<small>{escape(systems[key]['primary'])}</small></th>"
        if item:
            values = [f"{item['fps']:.2f}", f"{item['mean_ms']:.2f}", f"{item['median_ms']:.2f}",
                      f"{item['p95_ms']:.2f}", f"{item['total_parameters']/1e6:.2f}",
                      f"{item['peak_mib']:,}", f"{item['images']} / {item['warmup']}"]
            body = "".join(f"<td>{x}</td>" for x in values)
        else:
            body = "<td colspan='7'>尚无完整系统计时</td>"
        rows.append("<tr>" + header + body + "</tr>")
    devices = sorted({f"{row['gpu']} · PyTorch {row['torch']} · 批量 {row['batch']}"
                      for row in data["speed"].values()})
    return ("""<section class="sheet"><div class="kicker">推理预算　/　验证集采样</div><h2>冻结主配置的速度</h2>
<p>从解码后的图像计时至 COCO 掩膜编码，包含检测、提示、修正、排序和去重。排除 JPEG 解码、模型加载、写盘和其他消融。速度只对应所列配置。</p>"""
            + table(["系统", "帧/秒", "平均 ms", "中位 ms", "P95 ms", "参数量 M", "峰值预留 MiB", "计时 / 预热"], rows)
            + f"<p>{escape('　'.join(devices))}</p></section>")


CSS = """
:root{font:15px/1.65 "Segoe UI","Microsoft YaHei",sans-serif;color:#163249;background:#f0f4f6;font-variant-numeric:tabular-nums}
*{box-sizing:border-box}body{margin:0}main{max-width:1170px;margin:auto;padding:32px 24px 44px}
h1,h2,h3,h4,p{margin:0 0 .5em}h1{font-size:clamp(26px,4vw,42px);letter-spacing:-.025em}
h2{font-size:24px}h3{font-size:19px}h4{font-size:16px;margin-top:1.4em}
p,small,footer{color:#4c6271;font-size:14px}small{display:block;font-weight:400}
.kicker{color:#006958;font-weight:650;letter-spacing:.045em;font-size:13px;margin-bottom:5px}
header{padding:4px 0 10px}nav,.tools,.row{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
nav{margin:10px 0 22px}.row{justify-content:space-between}.panel{margin:16px 0}
button,select{font:inherit;background:white;border:1px solid #bfd1db;border-radius:8px;color:#163249;cursor:pointer;padding:6px 14px}
button[aria-pressed=true]{background:#173e5a;border-color:#173e5a;color:#fff}button:focus-visible,select:focus-visible,summary:focus-visible{outline:3px solid #da8229}
label{font-size:13px;color:#415c6d}.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;margin-top:16px}
article,.sheet{border-radius:14px;border:1px solid #dbe4e9;background:white;padding:22px}
article{border-top:4px solid #167a71}article+article{border-top-color:#546aab}article+article .kicker{color:#445795}
.sheet{margin:18px 0}.hero{font-size:43px;font-weight:700;letter-spacing:-.025em;line-height:1.4}
.hero small{display:inline;font-size:17px;letter-spacing:0}.strip{display:grid;grid-template-columns:repeat(4,1fr);gap:6px;padding:14px 0;color:#557184;font-size:13px}
.strip strong{display:block;font-size:20px;color:#163249}.scroll{overflow:auto;border-radius:8px;margin:12px 0}
table{width:100%;border-collapse:collapse;text-align:right;white-space:nowrap;font-size:14px}
td,th{padding:8px 11px;border-bottom:1px solid #e6edf0}th:first-child{text-align:left}thead{background:#eff4f8}
th small{font-size:12px}th span{font-size:11px;color:#516b7d}.primary{background:#e6f6f0;font-weight:700}
.primary th span{background:#006b59;color:white;padding:2px 6px;border-radius:4px}code{font:600 14px Consolas,monospace}
tbody tr:hover{background:#edf3ff}.change{width:236px}.meter{display:inline-block;height:11px;width:124px;background:linear-gradient(to right,#edf1f4 49.5%,#7991a0 49.5% 50.5%,#edf1f4 50.5%);vertical-align:middle;margin-right:10px;position:relative}
.meter i{position:absolute;height:100%;border-radius:2px}.change b{display:inline-block;width:64px}
summary{cursor:pointer;color:#036756;font-weight:600;padding:7px 0}details details{border-top:1px solid #dbe4e9}
footer{padding-top:12px;overflow-wrap:anywhere}footer code{font-size:12px}
@media(max-width:760px){main{padding:16px 10px}.pair{grid-template-columns:1fr}article,.sheet{padding:14px}.strip strong{font-size:17px}.hero{font-size:36px}th,td{padding:7px 9px}}
@media print{nav,.tools{display:none!important}section[hidden],tr[hidden]{display:revert!important}.scroll{overflow:visible}table{font-size:10px}td,th{padding:3px}.meter{display:none}article,tr{break-inside:avoid}}
"""


SCRIPT = """
const panels = [...document.querySelectorAll('.panel')];
const buttons = [...document.querySelectorAll('nav button')];
function show(id) {
  panels.forEach(p => p.hidden = p.id !== id);
  buttons.forEach(b => b.setAttribute('aria-pressed', b.dataset.panel === id ? 'true' : 'false'));
}
buttons.forEach(b => b.addEventListener('click', () => show(b.dataset.panel)));
show(panels[0].id);
for (const panel of panels) {
  const metric = panel.querySelector('.metric');
  if (!metric) continue;
  const mode = panel.querySelector('.mode');
  const rows = [...panel.querySelectorAll('[data-deltas]')];
  function update() {
    const values = rows.map(row => Number(row.dataset.deltas.split(' ')[metric.selectedIndex]));
    const scale = Math.max(0.001, ...values.map(Math.abs));
    panel.querySelectorAll('.measure').forEach(el => el.textContent = 'Δ' + metric.value + ' 对 coarse');
    rows.forEach((row, i) => {
      row.hidden = mode.value === 'primary' && !row.classList.contains('primary') && row.querySelector('code').textContent !== 'coarse';
      const x = values[i], cell = row.querySelector('.change');
      const color = x < 0 ? '#aa4931' : x > 0 ? '#007463' : '#536c7b';
      const meter = document.createElement('span'), bar = document.createElement('i');
      meter.className = 'meter'; meter.setAttribute('aria-hidden', 'true');
      bar.style.left = (50 + Math.min(x, 0) / scale * 50) + '%';
      bar.style.width = (Math.abs(x) / scale * 50) + '%'; bar.style.background = color;
      meter.appendChild(bar);
      const number = document.createElement('b');
      number.textContent = Math.abs(x) < 0.0005 ? '0.000' : (x > 0 ? '+' : '') + x.toFixed(3);
      number.style.color = color; cell.replaceChildren(meter, number);
    });
  }
  metric.addEventListener('change', update); mode.addEventListener('change', update); update();
}
"""


def render(systems, data):
    first = "test" if data["test"] else "val"
    order = (first, "val" if first == "test" else "test")
    buttons = "".join(f'<button type="button" data-panel="{k}" aria-controls="{k}">{title}</button>'
                      for k, title in (("val", "验证集 · 552 图"), ("test", "历史测试集 · 1,962 图")))
    overview = "".join(panel(k, systems, data) for k in order)
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'">
<title>HRSID 舰船掩膜精度与推理速度</title><style>{CSS}</style></head>
<body><main><header><div class="kicker">HRSID　/　SAR 舰船实例分割　/　JPG</div>
<h1>掩膜精度与推理速度</h1>
<p>主结果按测试前冻结的两套配置分别报告。即使某个对照得分更高，也不据此更换主配置。扩展系统加入从 COCO 权重迁移的 RF-DETR 检测分支。</p>
<p>COCO 掩膜 AP 按 IoU 0.50 至 0.95 的十个阈值平均，每图最多 100 个实例。AP50 等表示单一阈值分数。表内分数以百分制展示。</p>
</header><nav aria-label="选择数据划分">{buttons}</nav>{overview}{timing(systems, data)}
<footer>仅使用本轮公开汇总生成。未载入的评测和计时不以零分显示。<br>冻结方案 SHA256　<code>{data['pin']}</code></footer>
</main><script>{SCRIPT}</script></body></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    check(args.out.suffix.lower() in (".htm", ".html"), "Expect an HTML output")
    systems, data = load()
    html = render(systems, data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as stream:
        stream.write(html)
    print("VAL", len(data["val"]), "TEST", len(data["test"]), "speed", len(data["speed"]))
