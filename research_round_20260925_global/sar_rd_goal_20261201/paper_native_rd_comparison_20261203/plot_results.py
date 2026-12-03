"""Draw the reported matched-hit checkpoints from aggregate replay receipts."""
import json
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
PHASE = ROOT.parent / "west_cfar_phase_confirmation"
ARMS = (
    ("os", "OS-CFAR", "#655D52", "o"),
    ("joshi_k", "Censored K-CFAR", "#A88D76", "s"),
    ("classical_fusion", "Classical fusion", "#567160", "D"),
    ("joshi_k_phase256", "K + coherent phase", "#C55424", "^"),
)


def main():
    source = json.loads((PHASE / "classical_results.json").read_text(encoding="utf-8"))
    cases = source["scopes"]["full"]
    assert cases["common_observable_ships"] == 111
    assert sum(cases["measured_support"].values()) == 615
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "svg.fonttype": "none",
                         "svg.hashsalt": "sar-rd-candidate-performance"})
    paper = "#FFFAF0"
    fig, (checkpoints, locked) = plt.subplots(
        1, 2, figsize=(7.1, 3.45), facecolor=paper, gridspec_kw={"width_ratios": [1.25, 1]}
    )
    for key, label, color, marker in ARMS:
        results = cases["comparisons"][key]
        samples = list(results["matched_counts"].values())
        checkpoints.plot([p["tp"] for p in samples], [p["fp"] for p in samples], linestyle="-",
                         marker=marker, markersize=4, color=color, label=label, linewidth=1)
        frozen = results["locked"]
        locked.plot(frozen["tp"], frozen["fp"], marker=marker, color=color, linestyle="none")
        offset = (6, -10) if key == "joshi_k_phase256" else (6, 2)
        locked.annotate(f'{frozen["tp"]} / {frozen["fp"]}',
                        (frozen["tp"], frozen["fp"]), xytext=offset,
                        textcoords="offset points", color=color)
    for axis in (checkpoints, locked):
        axis.set_facecolor(paper)
        axis.set(xlabel="Matched reference ships", ylabel="Extra alerts")
        axis.grid(axis="y", alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
    checkpoints.set(title="Equal-hit checkpoints", xticks=[67, 78, 89, 100], ylim=(15, 260))
    locked.set(title="Operating points fixed in July", xticks=[98, 99, 100, 101],
               xlim=(97.5, 102.2), ylim=(130, 260))
    handles, labels = checkpoints.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=7.5)
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.24, top=0.89, wspace=0.36)
    fig.savefig(ROOT / "candidate_operating_points.svg", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    main()

