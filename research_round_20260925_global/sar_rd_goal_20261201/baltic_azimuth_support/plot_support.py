"""Make editable, anonymous plots from aggregate-only Baltic azimuth receipts."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
CREAM = "#fbf8f0"
INK = "#3d342c"
TAUPE = "#82776e"
ORANGE = "#bd6335"
GREEN = "#49735d"


def style():
    plt.rcParams.update({"figure.facecolor": CREAM, "axes.facecolor": CREAM, "axes.edgecolor": TAUPE,
                         "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
                         "font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none"})


def fig_area(receipt):
    windows = (32, 64, 96, 128)
    fig, axes = plt.subplots(1, 2, figsize=(9.1, 4.15), sharey=True)
    fig.subplots_adjust(left=.095, bottom=.24, right=.975, top=.88, wspace=.12)
    series = [("nominal_tops", "Nominal TOPS common illumination", GREEN),
              ("zero_doppler", "Window centred on zero Doppler", ORANGE)]
    for ax, target in zip(axes, ("3000", "3600"), strict=True):
        plan = receipt["fixed_range_plans"][target]
        a = plan["unique_polish_sea_area_km2"]
        ax.axhline(a["range_only"], color=TAUPE, linestyle="--", label="Range-only geometry")
        for method, name, c in series:
            points = [a[f"range_wet_{method}_{n}_pulses"] for n in windows]
            ax.plot(windows, points, marker="o", linewidth=2, label=name, color=c)
        ax.set_title(f"{plan['range_read_compressed_bytes']/1e6:.2f} MB acquisition plan", loc="left", fontsize=11)
        ax.set_xlabel("Consecutive pulses in the window")
        ax.set_xticks(windows)
        ax.set_ylim(-130, 4130)
        ax.grid(axis="y", alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Nominal marine support (km²)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .025), ncol=3, frameon=False, fontsize=8.5)
    fig.savefig(HERE / "azimuth_support.svg", metadata={"Date": None})
    plt.close(fig)


def fig_validity(receipt):
    fig, ax = plt.subplots(figsize=(7.7, 2.65), layout="constrained")
    successful = [row for row in receipt["runs"] if row["state"] == "verified_adjacent_raw_blocks"]
    labels = []
    for y, row in enumerate(successful):
        q = row["rd_power_db_relative_to_local_median_percentiles_5_25_50_75_95"]
        color = (GREEN, ORANGE)[y]
        labels.append(f"VV group {row['group']}")
        ax.hlines(y, q[0], q[4], color=color, linewidth=1.5)
        ax.hlines(y, q[1], q[3], color=color, linewidth=7)
        ax.scatter(q[2], y, s=26, color=CREAM, edgecolor=INK, linewidth=.9, zorder=3)
        n = row["all_128_pulses_supported_at_range_columns"]
        ax.text(9, y, f"{n}/512 fully supported", color=INK, va="center", fontsize=9)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Native RD power relative to the local median (dB)")
    ax.set_xlim(-14, 17)
    ax.set_ylim(-.65, 1.65)
    ax.grid(axis="x", alpha=.24)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", left=False)
    fig.savefig(HERE / "adjacent_echo_validity.svg", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    style()
    fig_area(json.loads((HERE / "azimuth_support.json").read_bytes()))
    fig_validity(json.loads((HERE / "adjacent_echo.json").read_bytes()))
