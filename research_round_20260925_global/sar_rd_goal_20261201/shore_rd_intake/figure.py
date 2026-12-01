"""Show only two aggregate peak frequencies per public environmental observation."""
from pathlib import Path
import json
import matplotlib as mpl
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent


def main():
    data = json.loads((OUT / "measurements.json").read_text(encoding="utf8"))["files"]
    data = sorted(data, key=lambda f: f["site_clock"])
    with mpl.rc_context({
            "svg.fonttype": "none",
            "svg.hashsalt": "shore-bragg",
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#A8A097",
            "axes.labelcolor": "#42382F",
            "text.color": "#42382F",
            "xtick.color": "#42382F",
            "ytick.color": "#42382F"
    }):
        fig, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
        ax.axvspan(-1.1, -.9, color="#DCE8DA", zorder=0)
        ax.axvspan(.9, 1.1, color="#DCE8DA", zorder=0, label="Theoretical first-order band (±10%)")
        for target in (-1, 1):
            ax.axvline(target, color="#78907C", linestyle="--", linewidth=.9, zorder=1)
        for i, record in enumerate(data):
            sites = record["auto_spectra"]["3"]["absolute_magnitude"]["sides"]
            peaks = [s["global_side_peak_hz"] / record["bragg_hz"] for s in sites.values()]
            ax.scatter(peaks, [i, i],
                       s=44,
                       color="#BA612F",
                       edgecolor="#613D2C",
                       linewidth=.55,
                       zorder=3,
                       label="Measured strongest peak on each side" if i == 0 else None)
        ax.set_yticks(range(len(data)), [f'{f["station"]}  {f["site_clock"][:10]}' for f in data])
        ax.set_ylim(len(data) - .5, -.5)
        ax.set_xlim(-2.15, 2.15)
        ax.set_xticks([-2, -1.5, -1, -.5, 0, .5, 1, 1.5, 2])
        ax.grid(axis="y", color="#E7E2DB", linewidth=.6)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Doppler frequency / theoretical Bragg frequency")
        ax.legend(loc="lower center", bbox_to_anchor=(.44, 1.01), ncol=2, frameon=False, fontsize=8)
        fig.savefig(OUT / "bragg_peaks.svg", metadata={"Date": None})
        plt.close(fig)


if __name__ == "__main__":
    main()
