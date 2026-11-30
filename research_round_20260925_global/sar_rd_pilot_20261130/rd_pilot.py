"""Derive RD and compare equal-sized windows on the public OpenSAR TRAIN395 example."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import tifffile

from fetch_opensar_example import RELEASE, SOURCES


def transform(array, taper):
    azimuth_samples = array.shape[0]
    weights = np.hanning(azimuth_samples) if taper == "hann" else np.ones(azimuth_samples)
    weighted = array.astype(np.complex128) * weights[:, None]
    spectrum = np.fft.fftshift(np.fft.fft(weighted, axis=0, norm="ortho"), axes=0)
    axis = np.fft.fftshift(np.fft.fftfreq(azimuth_samples))
    reconstruction = np.fft.ifft(np.fft.ifftshift(spectrum, axes=0), axis=0, norm="ortho")
    signal_power = np.sum(abs(weighted)**2, axis=0)
    spectral_power = np.sum(abs(spectrum)**2, axis=0)
    diagnostics = {
        "fft_roundtrip_relative_l2": float(np.linalg.norm(reconstruction - weighted) / np.linalg.norm(weighted)),
        "parseval_relative_l2": float(np.linalg.norm(spectral_power - signal_power) / np.linalg.norm(signal_power)),
    }
    return spectrum, axis, diagnostics


def window_bounds(box, shape):
    top, left, last_row, last_column = box
    bottom, right = last_row + 1, last_column + 1
    height, width = bottom - top, right - left
    if min(top, left, height - 1, width - 1, shape[0] - bottom, shape[1] - right) < 0:
        raise ValueError("author RC box outside the native support")
    candidates = {
        "author": (top, bottom, left, right),
        "same_range_previous_time": (top - height, top, left, right),
        "same_range_next_time": (bottom, bottom + height, left, right),
        "same_time_left_range": (top, bottom, left - width, left),
        "same_time_right_range": (top, bottom, right, right + width),
    }
    return {name: rect for name, rect in candidates.items()
            if rect[0] >= 0 and rect[1] <= shape[0] and rect[2] >= 0 and rect[3] <= shape[1]}


def read_member(folder, member):
    _, _, filename, expected_hash = SOURCES[member]
    path = folder / filename
    if sha256(path.read_bytes()).hexdigest() != expected_hash:
        raise ValueError(f"unexpected published input: {member}")
    return path


def box_from_xml(ship, name):
    return tuple(int(ship.findtext(f"{name}/{side}")) for side in ("Top", "Left", "Bottom", "Right"))


def normalized_power(power):
    sums = power.sum(axis=0)
    nonzero = sums > 0
    if not nonzero.any():
        raise ValueError("all window columns are zero")
    distributions = power[:, nonzero] / sums[nonzero]
    return distributions.mean(axis=1), int(nonzero.sum())


def run(input_dir):
    for name in ("rc", "xml"):
        read_member(input_dir, name)
    rc = np.load(read_member(input_dir, "rc"), allow_pickle=False)
    slc_path = input_dir / SOURCES["slc"][2]
    slc = tifffile.imread(read_member(input_dir, "slc")) if slc_path.exists() else None
    if rc.shape != (691, 512) or rc.dtype != np.complex64 or not np.isfinite(rc).all() or not np.any(rc):
        raise ValueError("unexpected RC support")
    if slc is not None and (slc.shape != (512, 512) or slc.dtype != np.complex64 or not np.isfinite(slc).all()):
        raise ValueError("unexpected SLC support")
    ships = ET.parse(read_member(input_dir, "xml")).findall("./ProcessingData/List_of_ships/Ship")
    if len(ships) != 1 or ships[0].findtext("Is_Vessel") != "True" or ships[0].findtext("Confidence") != "HIGH":
        raise ValueError("expected a single high-confidence author ship label")
    slc_box = box_from_xml(ships[0], "BoundingBox")
    rc_box = box_from_xml(ships[0], "BoundingBox_RC_Local")
    boxes = window_bounds(rc_box, rc.shape)
    full_rd, full_axis, full_diagnostics = transform(rc, "rectangular")
    results = {
        "status": "EXECUTED_ONE_PUBLIC_TRAIN_EXAMPLE_SPECTRAL_DIAGNOSTIC",
        "public_release": RELEASE,
        "split": "train only",
        "n_acquisitions": 1,
        "n_author_hulls": 1,
        "rc_sha256": SOURCES["rc"][3],
        "slc_sha256": SOURCES["slc"][3] if slc is not None else None,
        "slc_shape": list(slc.shape) if slc is not None else None,
        "rc_shape": list(rc.shape),
        "frequency_units": "cycles per slow-time row",
        "doppler_origin_and_prf_validated": False,
        "independent_registration_validated": False,
        "independent_negative_windows": False,
        "training_updates": 0,
        "full_rd": full_diagnostics,
        "controls": {},
    }
    diagnostic_render = {}
    for taper in ("rectangular", "hann"):
        summaries = {}
        display = {}
        for name, (top, bottom, left, right) in boxes.items():
            samples = rc[top:bottom, left:right]
            spectrum, frequency, checks = transform(samples, taper)
            power = abs(spectrum)**2
            frequency_shape, active_columns = normalized_power(power)
            positive = frequency_shape[frequency_shape > 0]
            summaries[name] = {
                "shape": list(samples.shape),
                "active_columns": active_columns,
                "mean_weighted_power": float(power.mean()),
                "normalized_spectral_entropy": float(-np.sum(positive * np.log(positive)) / np.log(len(frequency))),
                "frequency_at_peak_cycles_per_row": float(frequency[np.argmax(frequency_shape)]),
                **checks,
            }
            display[name] = (frequency, frequency_shape)
        author_power = summaries["author"]["mean_weighted_power"]
        author_distribution = display["author"][1]
        for name, summary in summaries.items():
            summary["author_to_window_power_db"] = float(10 * np.log10(author_power / summary["mean_weighted_power"]))
            summary["hellinger_to_author_spectrum"] = float(np.linalg.norm(np.sqrt(author_distribution) - np.sqrt(display[name][1])) / np.sqrt(2))
        results["controls"][taper] = summaries
        diagnostic_render[taper] = display
    return results, (slc, rc, full_rd, full_axis, slc_box, boxes, diagnostic_render)


def render(result, arrays, local_plot, aggregate_plot):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    slc, rc, full_rd, full_axis, sbox, boxes, distributions = arrays
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5), layout="constrained")
    fig.suptitle("OpenSAR Insight TRAIN395 VH · measured training example")
    for ax, data, title in zip(axes, (slc, rc, full_rd), ("Focused SLC", "Range-compressed echoes", "Azimuth-frequency RD")):
        if data is None:
            ax.text(0.5, 0.5, "SLC member unavailable", ha="center", transform=ax.transAxes)
            ax.set_axis_off()
            continue
        levels = 20 * np.log10(np.maximum(abs(data), np.finfo(float).tiny))
        lo, hi = np.percentile(levels, (12, 99.5))
        extent = (-0.5, data.shape[1] - 0.5, full_axis[-1], full_axis[0]) if ax == axes[2] else None
        if extent:
            delta = (full_axis[1] - full_axis[0]) / 2
            extent = (extent[0], extent[1], extent[2] + delta, extent[3] - delta)
        ax.imshow(levels, cmap="gray", vmin=lo, vmax=hi, aspect="auto", extent=extent)
        ax.set_title(title)
        ax.set_xlabel("Range column")
        ax.set_ylabel("Doppler (cycles / row)" if ax == axes[2] else "Azimuth row")
    if slc is not None:
        st, sl, sb, sr = sbox
        axes[0].add_patch(Rectangle((sl - 1.5, st - 1.5), sr - sl + 1, sb - st + 1, fill=False, ec="#ffad57", lw=1.2))
    t, b, l, r = boxes["author"]
    axes[1].add_patch(Rectangle((l-.5, t-.5), r-l, b-t, fill=False, ec="#ffad57", lw=1.2))
    axes[2].axvspan(l-.5, r-.5, facecolor="#ffad57", alpha=.12, edgecolor="#ffad57")
    fig.text(.5,.015,"Orange: author box in spatial/slow-time panels; range band only in RD. Each panel has independent display scaling.",ha="center",fontsize=8)
    fig.savefig(local_plot, dpi=150)
    plt.close(fig)

    # Publish only two summary statistics per window. No original or per-pixel spectra.
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.9), layout="constrained")
    controls = [k for k in result["controls"]["hann"] if k != "author"]
    names = {"same_range_previous_time": "Previous time", "same_range_next_time": "Next time", "same_time_left_range": "Left range", "same_time_right_range": "Right range"}
    for i, taper in enumerate(("rectangular", "hann")):
        colors = ("#a65b38", "#477566")
        for ax, metric in zip(axes, ("author_to_window_power_db", "hellinger_to_author_spectrum")):
            stats = [result["controls"][taper][name][metric] for name in controls]
            ax.barh(np.arange(len(controls)) + (-.18 if i == 0 else .18), stats,
                    height=.32, color=colors[i], label=taper.title())
            ax.set_yticks(np.arange(len(controls)), [names[name] for name in controls])
            ax.axvline(0, color="#777", lw=.75)
    axes[0].set_xlabel("Author / control power (dB)")
    axes[1].set_xlabel("Distance from author spectrum (Hellinger)")
    axes[1].legend(frameon=False)
    fig.suptitle("Equal-sized windows · one open SAR training example")
    fig.savefig(aggregate_plot)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result, arrays = run(args.input)
    render(result, arrays, args.output / "train395_rd_local.png", args.output / "window_controls.svg")
    with (args.output / "opensar_result.json").open("w", encoding="utf-8") as out:
        json.dump(result, out, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
