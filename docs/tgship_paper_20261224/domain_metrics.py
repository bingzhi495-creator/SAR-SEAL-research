"""由汇总记录生成 PSeg-SSDD 与 Instance-RSDD 的两张跨方法比较表。

在项目 docs/tgship_paper_20261224 内运行 python domain_metrics.py 可重新生成
domain_metrics.tex。只读取相邻目录的汇总 JSON，不读取影像、权重或单图预测。
"""
import json
from pathlib import Path
from statistics import mean, median, stdev

HERE = Path(__file__).resolve().parent
RUN = HERE.parent / "sar_domain_train_20261223" / "results"
REPEAT = HERE.parent / "sar_repeat_20261223" / "results"
HULL = HERE.parent / "sar_hull_20261224" / "results"
FIELDS = ("AP", "AP50", "AP75", "APs", "APm", "APl", "FP", "FN", "omission", "spill")
G = "TG-ShipNet-G"
G_MULTI = G + " 多尺度"
G_WEAK = G + " 弱对比"


def read(folder, name):
    return json.loads((folder / (name + ".json")).read_text(encoding="utf-8"))


def group(title):
    return r"\midrule" + "\n" + r"\multicolumn{14}{@{}l}{\heiti " + title + r"}\\"


def row(name, views, parameters, metrics, n=1, *, fps=None):
    # 架构出处随方法名重复标注，各行指标由本项目在相应划分复评。
    sources = {
        "Mask R-CNN": "exmask", "CAT": "exmask,excat",
        "CAT 完整遍历": "exmask,excat", "DACF-Net": "exdacf", "LFG-Net": "exlfg",
    }
    if not name.startswith(G):
        name += r"~\cite{" + sources[name] + "}"
    cells = [name, str(views), f"{parameters / 1e6:.2f}"]
    for key in FIELDS:
        x = metrics.get(key)
        if x is None:
            # 只有缺少大目标、或两种专用网络的逐轮验证仅保存两项 AP 时可缺项。
            assert key == "APl" or set(metrics) == {"AP", "AP75"}
            cells.append("--")
            continue
        if isinstance(x, dict):
            assert len(x["values"]) == n
            assert abs(x["mean"] - mean(x["values"])) < 1e-8
            if n > 1:
                assert abs(x["sd"] - stdev(x["values"])) < 1e-8
                if key == "AP":
                    cells.append(r"$%.3f\pm%.3f$" % (x["mean"], x["sd"]))
                    continue
            x = x["mean"]
        digits = 3 if key == "AP" else 2
        if key in ("FP", "FN"):
            digits = 1 if n > 1 else 0
        cells.append(f"{x:.{digits}f}")
    # 同模型跨次计时受运行负载影响，三次独立训练各自的 FPS 取中位数。
    # 没有匹配计时的行保留横线，不直接借用同架构其他权重的速度。
    if fps is None:
        cells.append("--")
    else:
        speeds = fps if isinstance(fps, list) else [fps]
        assert len(speeds) == n and all(f > 0 for f in speeds)
        cells.append(f"{median(speeds):.2f}")
    assert len(cells) == 14
    return " & ".join(cells) + r" \\"


def make_table(which):
    ssdd = which == "ssdd"
    val = read(RUN, "val_" + which + "_multi")["systems"]
    trial = read(RUN, "test_" + which + "_multi")
    test = trial["systems"]
    bench = read(REPEAT, "bench_" + which)["results"]
    count = bench["ours"]["params"]
    assert count == 50830736
    for key in FIELDS:
        assert test["both"]["metrics"][key] == bench["ours"]["metrics"][key]["values"][0]
        assert test["source"]["metrics"][key] == bench["frozen"]["metrics"][key]["values"][0]

    # 验证集均为首组。两套外部网络的最优轮次须按单视图验证 AP 确定。
    rows = [group("验证集（160 图，351 艘）" if ssdd else "公开划分验证集（74 图，81 艘）")]
    if ssdd:
        # 这两项速度来自同一批 64 张验证图的交替计时，只列入验证栏。
        speed = read(HULL, "speed_ssdd")
        assert speed["input"] == which and speed["paired_images"] == 64
        assert speed["batch"] == 1 and speed["warmup"] == 8
        assert read(HULL, "lock")["ssdd_selected"] == "weak_base"
        for item in speed["results"].values():
            assert item["params"] == count
            assert abs(item["fps"] * item["seconds"] - 64) < 1e-7
        external = [(read(HULL, key), key, name)
                    for key, name in (("dacf", "DACF-Net"), ("lfg", "LFG-Net"))]
        for rec, key, name in external:
            best = max(rec["schedule"], key=lambda item: item["val_AP"])
            assert best["epoch"] == rec["best_epoch"] == 12
            rows.append(row(name, 1, rec["parameters"], {"AP": best["val_AP"], "AP75": best["val_AP75"]}))
    for key, name, views in (("source", G + " 迁移", 4), ("both", G + " 常规", 4), ("both_mono", G_MULTI, 16)):
        fps = speed["results"]["base"]["fps"] if ssdd and key == "both" else None
        rows.append(row(name, views, count, val[key]["metrics"], fps=fps))
    if ssdd:
        selected = read(HULL, "ssdd_val")["results"]
        assert selected["base"]["metrics"]["AP"] == val["both"]["metrics"]["AP"]
        rows.append(row(G_WEAK, 4, count, selected["weak_base"]["metrics"],
                        fps=speed["results"]["chosen"]["fps"]))

    rows.append(group(("测试集" if ssdd else "公开测试集") + "，直接使用 HRSID 权重"))
    rows.append(row("CAT", 1, bench["cat"]["params"], test["cat"]["metrics"]))
    rows.append(row(G, 4, count, test["source"]["metrics"]))
    if ssdd:
        rows.append(group("测试集（232 图，546 艘），目标域训练"))
        for rec, key, name in external:
            assert rec["receipt"]["images"] == 232
            for suffix, v in (("", 1), ("4", 4)):
                rows.append(row(name, v, rec["parameters"], rec["scores"][key + suffix]["metrics"],
                                fps=rec["receipt"]["fps"][key + suffix]))
    else:
        rows.append(group("公开测试集（740 图，872 艘），目标域训练"))

    def standard(results):
        for key, name in (("maskrcnn", "Mask R-CNN"), ("cat", "CAT")):
            for suffix, v in (("", 1), ("4", 4)):
                obj = results[key + suffix]
                rows.append(row(name, v, obj["params"], obj["metrics"], obj["n"], fps=obj["fps"]))
        obj = results["ours"]
        rows.append(row(G + " 常规", 4, obj["params"], obj["metrics"], obj["n"], fps=obj["fps"]))

    standard(bench)
    for key, name, views in (("both", G + " 常规首组", 4), ("both_mono", G_MULTI, 16)):
        timing = trial["inputs"][key]
        assert timing["images"] == (232 if ssdd else 740)
        assert timing["split"] == "test" and timing["domain"] == which
        if key == "both":
            assert timing["fps"] == bench["ours"]["fps"][0]
        rows.append(row(name, views, count, test[key]["metrics"], fps=timing["fps"]))
    if ssdd:
        first = read(HULL, "ssdd_test")["results"]["weak_base"]["metrics"]
        repeated = read(HULL, "repeat_ssdd")["results"]["weak_base"]
        for key in FIELDS:
            assert first[key] == repeated[key]["values"][0]
        rows.append(row(G_WEAK + "首组", 4, count, first))
        rows.append(row(G_WEAK, 4, count, repeated, 3))
    else:
        scene = read(REPEAT, "bench_scene")["results"]
        rows.append(group("按景隔离测试集（781 图，899 艘），目标域重新训练"))
        standard(scene)
        extra = read(REPEAT, "coverage")
        assert extra["receipt"]["images"] == 781
        for key, v in (("cat", 1), ("cat4", 4)):
            rows.append(row("CAT 完整遍历", v, scene[key]["params"], extra["scores"][key]["metrics"],
                            fps=extra["receipt"]["fps"][key]))
    command = "SSDDrows" if ssdd else "RSDDrows"
    return "\\newcommand{\\" + command + "}{%\n" + "\n".join(rows) + "%\n}\n"


if __name__ == "__main__":
    output = make_table("ssdd") + "\n" + make_table("rsdd")
    (HERE / "domain_metrics.tex").write_bytes(output.encode("utf-8"))
