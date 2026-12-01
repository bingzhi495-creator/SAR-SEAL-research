"""Regenerate the two-panel Denmark figure from the three adjacent public summaries."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PAPER = "#FBF9F4"
INK = "#2F302D"
MUTED = "#605C55"
RULE = "#D8D2C8"
EMPTY = "#E5E0D7"
COLORS = {"rd": "#B45D2F", "focused": "#587761", "permuted_rd": "#736C64"}
LABELS = {"rd": "实测 RD", "focused": "聚焦 VH", "permuted_rd": "打乱 RD"}


def read_public(relative_path):
    return json.loads((ROOT / relative_path).read_text(encoding="utf-8"))


def read_counts():
    signal = read_public("denmark_iw3_repeat/results.json")
    search = read_public("denmark_rd_blind_search/blind_search.json")
    matched = read_public("denmark_rd_blind_search/results.json")
    center = signal["first_evaluable_per_unique_candidate"]["centre"]
    known_n = center["evaluable"]
    assert search["uses_broadcast"] is False and search["groups"] == signal["iw3_groups"]
    known = {}
    for kind in ("rd", "focused"):
        assert center[kind]["evaluable"] == known_n
        known[kind] = center[kind]["at_or_above_p95"]

    ref_n = matched["unique_evaluable_references"]
    found, unassociated = {}, {}
    caps = set()
    for kind in LABELS:
        outcome = matched["outcomes"][kind]["one_per_100"]
        alarms = outcome["alarms"]
        caps.add(alarms)
        assert search["counts"][kind]["settings"]["one_per_100"]["alarms"] == alarms
        association = outcome["within_240m"]
        found[kind] = association["reference_matches"]
        unassociated[kind] = association["unassociated_alerts"]
        assert found[kind] + unassociated[kind] == alarms
        assert found[kind] + association["unmatched_evaluable_references"] == ref_n
    assert len(caps) == 1
    return (
        known, known_n, center["high_at_both"], found, ref_n, unassociated,
        caps.pop(), search["combined_exposure_km2"], len(search["groups"]),
    )


def choose_font():
    for name in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC"):
        try:
            font_manager.findfont(name, fallback_to_default=False)
        except ValueError:
            continue
        return name
    raise RuntimeError("Install Microsoft YaHei, Noto Sans CJK SC, or Source Han Sans SC.")


def main():
    known, known_n, both, found, ref_n, unassociated, budget, area, groups = read_counts()
    font = choose_font()
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [font, "sans-serif"],
        "svg.fonttype": "none", "svg.hashsalt": "public-denmark-iw3",
    })
    fig = plt.figure(figsize=(12, 6.35), facecolor=PAPER, layout=None)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1200), ylim=(635, 0))
    ax.axis("off")

    def label(x, y, value, size, color=INK, bold=False, right=False):
        return ax.text(x, y, value, fontsize=size, color=color, va="center",
                       ha="right" if right else "left", weight="bold" if bold else "normal")

    def rule(x1, x2, y):
        ax.plot([x1, x2], [y, y], lw=0.8, color=RULE, solid_capstyle="butt")

    def count_bar(x, y, kind, hits, denominator):
        # A track always spans the complete local denominator. The blocks encode counts only.
        width = 505
        pitch = width / denominator
        label(x, y, LABELS[kind], 12, bold=True)
        label(x + width, y, f"{hits} / {denominator}", 14, right=True, bold=True)
        for i in range(denominator):
            ax.add_patch(Rectangle(
                (x + i * pitch, y + 18), pitch - 1.8, 13, linewidth=0,
                facecolor=COLORS[kind] if i < hits else EMPTY,
            ))

    left, right = 52, 644
    label(left, 43, f"丹麦海域  ·  2024 年 4 月 3 日  ·  Sentinel-1A 同次过境的 {groups} 段回波", 11, MUTED)
    label(left, 89, "从已知船位的强回波，到整片海面的盲搜", 24, bold=True)
    rule(left, 1149, 128)
    ax.plot([600, 600], [156, 496], color=RULE, lw=0.8)

    label(left, 173, "已知船在哪，那里有多亮？", 17, bold=True)
    label(left, 210, f"对 {known_n} 个已知船位，各取最近的海面网格，", 11.5, MUTED)
    label(left, 237, "看该格强度是否进入周围海面的前 5%。", 11.5, MUTED)
    label(right, 173, "先搜索海面，能找回几艘？", 17, bold=True)
    label(right, 210, f"在 {area:,.0f} km² 海域中，每种输入各报 {budget} 个位置，", 11.5, MUTED)
    label(right, 237, f"再与 {ref_n} 个民船广播位置在 240 米内一对一匹配。", 11.5, MUTED)
    for y, kind in zip((288, 362), known):
        count_bar(left, y, kind, known[kind], known_n)
    for y, kind in zip((288, 362, 436), found):
        count_bar(right, y, kind, found[kind], ref_n)
    label(left, 449, f"其中 {both} 个船位在两种图上都进入前 5%。", 11, MUTED)

    rule(left, 1149, 507)
    uncertain = "、".join(str(unassociated[k]) for k in LABELS)
    label(left, 542, f"实测 RD、聚焦 VH、打乱 RD 分别有 {uncertain} 个报警未关联到广播，其真实身份未知。", 11.2)
    label(left, 576, "整海域查准率（P）、召回率（R）和虚警密度（D）的联合目标仍待验收。", 11.2, bold=True)
    label(left, 609, "RD 为距离–多普勒功率的地面投影。三种盲搜输入使用相同 VH 极化、海面网格和报警预算。", 9.4, MUTED)

    svg = HERE / "denmark_comparison.svg"
    fig.savefig(svg, format="svg", facecolor=PAPER, metadata={"Date": None,
                "Title": "同次丹麦过境的已知船位强度和整海域盲搜"})
    # Matplotlib emits the rendering host's chosen CJK family. Supply compatible live
    # text fallbacks for readers opening the SVG on a different operating system.
    text = svg.read_text(encoding="utf-8")
    text = text.replace(f"'{font}', sans-serif",
                        "'Microsoft YaHei', 'Noto Sans CJK SC', 'Source Han Sans SC', sans-serif")
    svg.write_text(text, encoding="utf-8")
    fig.savefig(HERE / "denmark_comparison.png", dpi=160, facecolor=PAPER)
    plt.close(fig)


if __name__ == "__main__":
    main()
