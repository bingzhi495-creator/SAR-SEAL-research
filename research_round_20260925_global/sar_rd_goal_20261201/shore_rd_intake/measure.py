"""Check public SeaSonde CSS auto-spectra, axes, and ocean-wave bands in aggregate."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import struct
import sys
import warnings

import numpy as np

OUT = Path(__file__).resolve().parent
PRIVATE = OUT / "private"
sys.path.insert(0, str(OUT.parent))
from acquire_positive import PublicSession

REV = "51278c94c77b6b55dc56e603a6c740b6ad6eb9f3"
REPO = "GOFUVI/SeaSondeR"
PRIO = ("11_09_18_1700", "11_09_28_1800", "14_10_12_1100", "15_03_09_0030")
FILES = ["inst/css_data/CSS_TORA_24_04_04_0700.cs"] + [
    f"tools/tests/testthat/data/spectra_file_{n}/CSS_PRIO_{date}.cs4" for n, date in enumerate(PRIO, 1)
]
C = 299792458.
G = 9.80665


def intake():
    PRIVATE.mkdir(exist_ok=True)

    def get_json(url):
        with PublicSession() as s:
            r = s.get(url, timeout=(10, 30))
            r.raise_for_status()
            return r.json()

    tree = get_json(f"https://api.github.com/repos/{REPO}/git/trees/{REV}?recursive=1")
    assert not tree["truncated"]
    blobs = {v["path"]: v for v in tree["tree"] if v["type"] == "blob"}

    def verified(path):
        info = blobs[path]
        target = PRIVATE / Path(path).name
        if not target.exists():
            with PublicSession() as s:
                r = s.get(f"https://raw.githubusercontent.com/{REPO}/{REV}/{path}", timeout=(10, 30))
                r.raise_for_status()
                target.write_bytes(r.content)
        data = target.read_bytes()
        digest = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\x00" + data).hexdigest()
        assert digest == info["sha"] and len(data) == info["size"]

    requested = FILES + [str(Path(f).with_suffix(".ruv")).replace("\\", "/") for f in FILES]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(verified, requested))
    assets = {str(Path(f).parent).replace("\\", "/") for f in FILES}
    companions = {
        d: sorted(Path(p).name for p in blobs if str(Path(p).parent).replace("\\", "/") == d)
        for d in assets
    }
    return len(requested), companions


def read_css(data):
    header = struct.Struct(">HIihi4siiiifffiiiifi")
    (version, stamp, ext1, kind, ext2, site, ext3, minutes, deleted, override, start, sweep, bandwidth,
     up, bins, gates, first, step, ext4) = header.unpack_from(data)
    assert version in (4, 6) and kind == 2
    offset = 10 + ext1
    assert offset == 16 + ext2 == 24 + ext3 == 72 + ext4
    assert len(data) == offset + 4 * gates * bins * 10
    block = np.frombuffer(data, dtype=">f4", offset=offset).reshape(gates, 10, bins)
    assert np.isfinite(block).all()
    assert np.all((block[:, 9] >= 0) & (block[:, 9] <= 1))
    center = (start + (1 if up else -1) * bandwidth / 2000) * 1e6
    wave = C / center
    bragg = np.sqrt(G / (np.pi * wave))
    freq = (np.arange(bins) + 1 - bins / 2) * (sweep / bins)
    assert freq[bins // 2 - 1] == 0
    info = {
        "station": site.decode("ascii"),
        "version": version,
        "coverage_minutes": minutes,
        "site_clock": (datetime(1904, 1, 1) + timedelta(seconds=stamp)).isoformat(),
        "header_bytes": offset,
        "range_gates": gates,
        "doppler_bins": bins,
        "range_first_gate": first,
        "range_step_km": step,
        "first_last_gate_centres_km": [first * step, (first + gates - 1) * step],
        "sweep_rate_hz": sweep,
        "carrier_mhz": center / 1e6,
        "doppler_spacing_hz": sweep / bins,
        "frequency_span_hz": freq[[0, -1]].tolist(),
        "radar_wavelength_m": wave,
        "bragg_hz": bragg,
        "raw_equivalent_radial_velocity_bin_m_s": wave / 2 * sweep / bins,
        "raw_equivalent_radial_velocity_span_m_s": (wave / 2 * freq[[0, -1]]).tolist(),
        "finite_self_samples_per_antenna": int(gates * bins),
        "qc_range": np.array([block[:, 9].min(), block[:, 9].max()]).tolist()
    }
    return info, block, freq


def compare_bands(values, freq, bragg):
    data = values.astype(float)
    valid = np.isfinite(data) & (data > 0)
    eligible = valid.sum(axis=1) >= len(freq) / 2
    output = {"gates_with_half_bins": int(eligible.sum()), "positive_cells": int(valid.sum())}
    if not eligible.any():
        output["sides"] = None
        return output
    data = np.where(valid[eligible], data[eligible], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        typical = np.nanmedian(data / np.nanmedian(data, axis=1)[:, None], axis=0)
    output["sides"] = {}
    for sign in (-1, 1):
        ratio = freq * sign / bragg
        ok = np.isfinite(typical)
        target = (ratio >= .9) & (ratio <= 1.1) & ok
        flank = (((ratio >= .65) & (ratio <= .85)) | ((ratio >= 1.15) & (ratio <= 1.35))) & ok
        nyquist = np.max(freq)
        broad = (sign * freq >= .05 * nyquist) & (sign * freq <= .95 * nyquist) & ok
        if not (target.any() and flank.any() and broad.any()):
            output["sides"][str(sign)] = None
            continue
        leading = float(freq[broad][np.argmax(typical[broad])])
        output["sides"][str(sign)] = {
            "global_side_peak_hz":
            leading,
            "global_peak_in_target_band":
            bool(.9 <= leading * sign / bragg <= 1.1),
            "target_band_peak_hz":
            float(freq[target][np.argmax(typical[target])]),
            "target_vs_sidebands_db":
            float(10 * np.log10(np.median(typical[target]) / np.median(typical[flank]))),
            "target_bins_with_value":
            int(target.sum()),
            "sideband_bins_with_value":
            int(flank.sum())
        }
    return output


def verify_radial(path, info):
    lines = path.read_text(encoding="latin1").splitlines()

    def key(field):
        return next(l.split(":", 1)[1].strip() for l in lines if l.startswith("%" + field + ":"))

    assert key("FileType").startswith("LLUV") and key("TableType") == "LLUV RDM1"
    assert datetime(*map(int, key("TimeStamp").split())).isoformat() == info["site_clock"]
    assert abs(float(key("TransmitCenterFreqMHz")) - info["carrier_mhz"]) < 1e-6
    assert abs(float(key("RangeResolutionKMeters")) - info["range_step_km"]) < 1e-6
    assert int(key("RangeCells")) == info["range_gates"] and float(
        key("TransmitSweepRateHz")) == info["sweep_rate_hz"]
    bins = int(key("DopplerCells"))
    assert bins == int(key("DopplerInterpolation")) * info["doppler_bins"]
    columns = key("TableColumnTypes").split()
    a = next(i for i, l in enumerate(lines) if l.startswith("%TableStart:"))
    b = next(i for i, l in enumerate(lines[a + 1:], a + 1) if l.startswith("%TableEnd:"))
    numeric = []
    rows = [l.split() for l in lines[a + 1:b] if l.strip() and not l.lstrip().startswith("%")]
    for r in rows:
        try:
            v = [float(r[columns.index(c)]) for c in ("RNGE", "SPRC", "SPDC", "VELO")]
        except ValueError:
            continue
        if np.isfinite(v).all():
            numeric.append(v)
    assert len(rows) == int(key("TableRows"))
    result = {
        "file_type": key("FileType"),
        "table_type": key("TableType"),
        "interpolated_doppler_bins": bins,
        "table_rows": len(rows),
        "finite_rows_for_unit_check": len(numeric),
        "timezone_header": key("TimeZone"),
        "max_range_residual_km": None,
        "max_radial_velocity_residual_cm_s": None
    }
    if numeric:
        ranges, gate, cell, v = np.array(numeric).T
        freq = (cell + 1 - bins / 2) * info["sweep_rate_hz"] / bins
        current = 100 * (freq - np.sign(freq) * info["bragg_hz"]) * info["radar_wavelength_m"] / 2
        result["max_range_residual_km"] = float(np.max(np.abs(ranges - gate * info["range_step_km"])))
        result["max_radial_velocity_residual_cm_s"] = float(np.max(np.abs(v - current)))
    return result


def main():
    n, assets = intake()
    results = []
    for f in FILES:
        p = PRIVATE / Path(f).name
        head, block, freq = read_css(p.read_bytes())
        head["file"] = p.name
        head["auto_spectra"] = {}
        for a in range(3):
            values = block[:, a]
            head["auto_spectra"][str(a + 1)] = {
                "negative_flag_count": int((values < 0).sum()),
                "zero_count": int((values == 0).sum()),
                "positive_only": compare_bands(values, freq, head["bragg_hz"]),
                "absolute_magnitude": compare_bands(np.abs(values), freq, head["bragg_hz"])
            }
        head["radial_product"] = verify_radial(p.with_suffix(".ruv"), head)
        results.append(head)
    out = {
        "source": REPO,
        "revision": REV,
        "verified_git_blobs": n,
        "matching_package_directories": dict(sorted(assets.items())),
        "axes":
        "SeaSondeR 1-based frequency axis; 0 Hz at column N/2. RUV SPDC is zero-based on its own interpolated grid.",
        "scope":
        "Historical ocean environment spectra; package sample folders contain no co-acquired SAR or vessel-level labels.",
        "files": results
    }
    (OUT / "measurements.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n",
                                           encoding="utf8")


if __name__ == "__main__":
    main()
