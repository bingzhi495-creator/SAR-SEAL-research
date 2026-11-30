"""Bounded Maya4 stripmap RC-to-RD and pairing diagnostic. No model fitting."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess

import numpy as np


PRODUCT = "s1c-s1-raw-s-vv-20250328t052810-20250328t052835-001637-002a0d.zarr"
BUCKET = "ESA-philab/Maya4"
ROW = 87
COLUMNS = (20, 40, 60, 80)
STAGES = ("raw", "rc", "rcmc", "az")
RANGE_ROLLS = (32, 64, 96, 128, 160, 192, 224)
AZIMUTH_ROLL = 31


def fetch(directory: Path, mirror: str) -> list[str]:
    """Download only the declared chunks, array headers, and a 32 KiB preview."""
    base = f"{mirror.rstrip('/')}/buckets/{BUCKET}/resolve/{PRODUCT}"
    jobs = []
    for stage in STAGES:
        jobs.append((f"{stage}/zarr.json", f"{stage}.json", 4096, None))
        for col in COLUMNS:
            jobs.append((f"{stage}/c/{ROW}/{col}", f"{stage}_{ROW}_{col}.chunk", 1048600, None))
    jobs.append(("zarr.json", "group_prefix.txt", 32768, "0-32767"))
    jobs.append(("zarr.json", "group_selected_window.txt", 560001, "41150000-41710000"))

    def transfer(job):
        relative_path, name, limit, byte_range = job
        path = directory / name
        if path.exists():
            if path.suffix != ".chunk":
                return None
            chunk = path.read_bytes()
            if len(chunk) >= 16 and len(chunk) == struct.unpack("<I", chunk[12:16])[0]:
                return None
        temporary = path.with_suffix(path.suffix + ".tmp")
        args = [
            "curl", "-fsSL", "--retry", "1", "--retry-all-errors", "--connect-timeout", "10",
            "--max-time", "23", "--max-filesize", str(limit),
        ]
        if byte_range:
            args += ["--range", byte_range]
        result = subprocess.run(args + [f"{base}/{relative_path}", "-o", str(temporary)],
                                capture_output=True, text=True)
        if result.returncode != 0:
            return f"{name}: curl {result.returncode}"
        temporary.replace(path)
        return None

    with ThreadPoolExecutor(max_workers=4) as pool:
        return [failure for failure in pool.map(transfer, jobs) if failure is not None]


def decode_copy_chunk(path: Path, metadata: dict) -> np.ndarray:
    """Read the uncompressed storage branch of the recorded Blosc chunk codec."""
    dtype = {"complex64": np.dtype("<c8"), "complex128": np.dtype("<c16")}[metadata["data_type"]]
    codecs = metadata["codecs"]
    if [codec["name"] for codec in codecs] != ["bytes", "blosc"]:
        raise ValueError("Unexpected codec stack")
    if codecs[0]["configuration"].get("endian", "little") != "little":
        raise ValueError("Unexpected byte order")
    shape = tuple(metadata["chunk_grid"]["configuration"]["chunk_shape"])
    compressed = path.read_bytes()
    version, _, flags, typesize, nbytes, _, total = struct.unpack("<4B3I", compressed[:16])
    if not (version == 2 and flags & 2 and typesize == dtype.itemsize
            and total == len(compressed) == 16 + nbytes and nbytes == np.prod(shape) * dtype.itemsize):
        raise ValueError("Expected complete Blosc memcpy chunk with 16-byte header")
    array = np.frombuffer(compressed, offset=16, dtype=dtype).reshape(shape)
    if not np.isfinite(array).all() or not np.any(array):
        raise ValueError("Chunk is nonfinite or empty")
    return array


def packet_preview(path: Path) -> dict | None:
    if not path.exists():
        return None
    preview = path.read_text(encoding="utf-8")
    remaining = preview.split('"data": [', maxsplit=1)[1]
    decoder = json.JSONDecoder()
    records = []
    while remaining.strip():
        try:
            record, offset = decoder.raw_decode(remaining.lstrip(" ,\t\r\n"))
        except json.JSONDecodeError:
            break  # The partial HTTP response ends mid packet.
        records.append(record)
        remaining = remaining.lstrip(" ,\t\r\n")[offset:]
    pr_values = sorted({float(r["pri"]) for r in records})
    selected_window = path.with_name("group_selected_window.txt")
    offset_check = None
    if selected_window.exists():
        body = selected_window.read_text(encoding="utf-8")
        pattern = r'"pri_count": (\d+),\s*"error_flag": (true|false),(?:(?!\}).)*?"pri": ([0-9.]+),'
        window_packets = [(int(count), error == "true", float(pri))
                          for count, error, pri in re.findall(pattern, body, flags=re.S)]
        target = range(records[0]["pri_count"] + ROW * 256, records[0]["pri_count"] + (ROW + 1) * 256)
        matches = [record for record in window_packets if record[0] in target]
        offset_check = {
            "public_header_range_inclusive_bytes": [41150000, 41710000],
            "parsed_records": len(window_packets),
            "header_window_pri_count": [window_packets[0][0], window_packets[-1][0]],
            "expected_under_1_to_1_pulse_row_assumption": [target.start, target.stop - 1],
            "all_expected_packet_counts_present_in_order": [record[0] for record in matches] == list(target),
            "matched_packets_with_error_flag": sum(record[1] for record in matches),
            "unique_pri_seconds_in_expected_window": sorted({record[2] for record in matches}),
        }
    return {
        "records_in_public_header_preview": len(records),
        "pri_s_values": pr_values,
        "first_packet_pri_count": records[0]["pri_count"],
        "last_packet_pri_count": records[-1]["pri_count"],
        "consecutive_preview": all(b["pri_count"] == a["pri_count"] + 1
                                   for a, b in zip(records, records[1:])),
        "nominal_prf_hz": 1 / pr_values[0] if len(pr_values) == 1 else None,
        "nominal_256_pulse_frequency_spacing_hz": 1 / (256 * pr_values[0]) if len(pr_values) == 1 else None,
        "selected_window_offset_check": offset_check,
        "same_chunk_packet_association_established": False,
    }


def relative_l2(actual, reference) -> float:
    return float(np.linalg.norm(actual - reference) / np.linalg.norm(reference))


def log_normalized(power) -> np.ndarray:
    return np.log10(np.maximum(power / np.median(power), 1e-12))


def pearson(left, right) -> float:
    return float(np.corrcoef(left.ravel(), right.ravel())[0, 1])


def centered_fft(array):
    return np.fft.fftshift(np.fft.fft(array, axis=0, norm="ortho"), axes=0)


def plot(directory, arrays, results):
    # Import plotting only when requested.
    import matplotlib.pyplot as plt

    columns = results["matching"]["columns"]
    matrices = [results["matching"][name] for name in ("log_range_power_correlation", "log_2d_spectrum_power_correlation")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7), layout="constrained")
    edges = np.arange(len(columns) + 1) - .5
    for ax, matrix, title in zip(axes, matrices, ("Range profile", "Two-dimensional spectrum power")):
        image = ax.pcolormesh(edges, edges, matrix, vmin=-1, vmax=1, cmap="RdBu_r", rasterized=False)
        for i, row in enumerate(matrix):
            for j, value in enumerate(row):
                ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                        color="white" if abs(value) > .60 else "black")
        ax.set(xlabel="Focused SAR range chunk", ylabel="Range-compressed range chunk",
               xticks=range(len(columns)), yticks=range(len(columns)), xticklabels=columns,
               yticklabels=columns, title=title, aspect="equal")
        ax.invert_yaxis()
    colorbar = fig.colorbar(image, ax=axes, label="Pearson r")
    colorbar.solids.set_rasterized(False)
    fig.suptitle("Maya4 · correspondence in four windows from one acquisition\n"
                 "Diagonal: same range coordinate. Off-diagonal: same-acquisition mismatch.")
    fig.savefig(directory / "matching_matrix.svg")
    plt.close(fig)

    col = columns[0]
    rc, az = arrays["rc", col], arrays["az", col]
    freq = np.fft.fftshift(np.fft.fftfreq(rc.shape[0]))
    image_data = [az, rc, centered_fft(rc)]
    titles = ["Published focused complex SAR", "Published range-compressed echo", "Local RC-derived RD"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), layout="constrained")
    for index, (ax, array, title) in enumerate(zip(axes, image_data, titles)):
        power_db = 10 * log_normalized(np.abs(array) ** 2)
        extent = (-.5, array.shape[1] - .5, freq[0] - .5 / len(freq), freq[-1] + .5 / len(freq)) if index == 2 else None
        mappable = ax.imshow(power_db, aspect="auto", origin="lower", extent=extent, vmin=-14, vmax=27, cmap="gray")
        ax.set(xlabel="Local range bin", title=title)
        ax.set_ylabel(("Image azimuth row", "Slow-time pulse", "Azimuth frequency (cycles/pulse)")[index])
    fig.colorbar(mappable, ax=axes, shrink=.8, label="Power relative to each panel's median (dB)")
    fig.suptitle("Maya4 Sentinel-1C S1 VV · same published chunk coordinates" + f" ({ROW}, {col})\n"
                 "One local aperture window. No ship annotation or image-to-RD pixel registration.")
    fig.savefig(directory / "maya4_pair_local.png", dpi=150)
    plt.close(fig)


def run(directory: Path, download_failures: list[str]) -> tuple[dict, dict]:
    arrays, files, layouts = {}, {}, {}
    failures = list(download_failures)
    for stage in STAGES:
        header = directory / f"{stage}.json"
        if not header.exists():
            failures.append(f"missing {stage}.json")
            continue
        metadata = json.loads(header.read_text(encoding="utf-8"))
        layouts[stage] = {"full_shape": metadata["shape"], "dtype": metadata["data_type"],
                          "chunk_shape": metadata["chunk_grid"]["configuration"]["chunk_shape"]}
        for col in COLUMNS:
            file = directory / f"{stage}_{ROW}_{col}.chunk"
            if not file.exists():
                failures.append(f"missing {file.name}")
                continue
            try:
                arrays[stage, col] = decode_copy_chunk(file, metadata)
                files[file.name] = {"bytes": file.stat().st_size, "sha256": hashlib.sha256(file.read_bytes()).hexdigest()}
            except (ValueError, struct.error) as err:
                failures.append(f"{file.name}: {err}")

    columns = [col for col in COLUMNS if ("rc", col) in arrays and ("az", col) in arrays]
    if not columns:
        raise ValueError(f"No complete RC/AZ pair. {failures}")
    roundtrip = {}
    for col in columns:
        rc = arrays["rc", col]
        spectrum = centered_fft(rc)
        reconstructed = np.fft.ifft(np.fft.ifftshift(spectrum, axes=0), axis=0, norm="ortho")
        circular = centered_fft(np.roll(rc, AZIMUTH_ROLL, axis=0))
        peak_before = np.argmax(np.mean(np.abs(rc)**2, axis=1))
        peak_after = np.argmax(np.mean(np.abs(np.roll(rc, AZIMUTH_ROLL, axis=0))**2, axis=1))
        rd_energy = np.sum(np.abs(spectrum)**2)
        assert (peak_before + AZIMUTH_ROLL) % rc.shape[0] == peak_after
        roundtrip[str(col)] = {
            "fft_ifft_relative_l2": relative_l2(reconstructed, rc),
            "parseval_relative_error": float(abs(rd_energy / np.sum(np.abs(rc)**2) - 1)),
            "shift_pulses": AZIMUTH_ROLL,
            "peak_pulse_before_after": [int(peak_before), int(peak_after)],
            "shift_rd_power_relative_l2": relative_l2(np.abs(circular)**2, np.abs(spectrum)**2),
            "shift_complex_rd_relative_l2": relative_l2(circular, spectrum),
        }
        assert max(roundtrip[str(col)][key] for key in ("fft_ifft_relative_l2", "parseval_relative_error",
                                                        "shift_rd_power_relative_l2")) < 1e-12

    profiles = {stage: [log_normalized(np.mean(np.abs(arrays[stage, col])**2, axis=0)) for col in columns]
                for stage in ("rc", "az")}
    log_spectra = {stage: [log_normalized(np.abs(centered_fft(arrays[stage, col]))**2) for col in columns]
                   for stage in ("rc", "az")}
    matrix = [[pearson(rc, az) for az in profiles["az"]] for rc in profiles["rc"]]
    spectral_matrix = [[pearson(rc, az) for az in log_spectra["az"]] for rc in log_spectra["rc"]]
    roll_scores = {str(col): [pearson(np.roll(profiles["rc"][i], n), profiles["az"][i]) for n in RANGE_ROLLS]
                   for i, col in enumerate(columns)}

    return {
        "status": "REAL_PUBLIC_MEASURED_SAR_ARRAYS_NUMERICAL_CHECK_COMPLETED",
        "product": PRODUCT,
        "azimuth_chunk": ROW,
        "prespecified_range_chunks": list(COLUMNS),
        "axis_order_rc": ["azimuth slow time", "slant range sample"],
        "axis_source": "https://github.com/sirbastiano/Maya4/blob/c5357765d42d14cbd269524e26dff1fd766a55ab/maya4/dataset_creation.py",
        "fft_frequency_units": "cycles per pulse, centered DFT index not calibrated scene centroid",
        "packet_metadata_preview": packet_preview(directory / "group_prefix.txt"),
        "layouts": layouts,
        "files_verified_locally": files,
        "file_failures": failures,
        "array_checks": roundtrip,
        "matching": {
            "columns": columns,
            "log_range_power_correlation": matrix,
            "log_2d_spectrum_power_correlation": spectral_matrix,
            "range_profile_diagonal": [matrix[i][i] for i in range(len(columns))],
            "range_profile_best_match_rows": [int(columns[int(np.argmax(row))]) for row in matrix],
            "spectrum_best_match_rows": [int(columns[int(np.argmax(row))]) for row in spectral_matrix],
            "range_rolls": list(RANGE_ROLLS),
            "range_roll_correlations": roll_scores,
            "range_roll_better_than_pair": {str(col): sum(x > matrix[i][i] for x in roll_scores[str(col)])
                                            for i, col in enumerate(columns)},
        },
        "independent_acquisitions": 1,
        "ship_annotations_read": False,
        "image_to_rd_pixel_registration_tested": False,
        "training_executed": False,
    }, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path(__file__).parent)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--mirror", default="https://huggingface.co")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    failures = fetch(args.directory, args.mirror) if args.download else []
    results, arrays = run(args.directory, failures)
    (args.directory / "result.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    if args.plot:
        plot(args.directory, arrays, results)
    print(json.dumps({"matching": results["matching"], "packet_metadata": results["packet_metadata_preview"],
                      "failures": results["file_failures"]}, indent=2))


if __name__ == "__main__":
    main()
