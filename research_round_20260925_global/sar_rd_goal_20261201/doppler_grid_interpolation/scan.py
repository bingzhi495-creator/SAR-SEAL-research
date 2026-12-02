"""Rebuild the two ordinary cached 64-pulse scans with finer Doppler sampling."""

import argparse
from argparse import Namespace
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
import sys

import numpy as np

from spectrum import power_grid

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "phase_history_rd"))
import plane
import sample
import water

DAYS = {"23": "newark_january_search", "28": "newark_jan28_search"}
GRIDS = (64, 128, 256)
COUNTIES = ("34013", "34017", "34039", "36085")


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class LocalCPHD:
    """Expose only explicitly cached range files from the earlier public scans."""

    def __init__(self, folder):
        self.size = read(folder / "object.json")["size"]
        self.ranges = []
        self.total_read = 0
        for f in folder.glob("*.bin"):
            start, n = map(int, f.stem.split("_"))
            assert n == f.stat().st_size
            self.ranges.append((start, start + n, f))
        assert self.ranges

    def part(self, start, n):
        for lo, hi, file in self.ranges:
            if lo <= start and start + n <= hi:
                with file.open("rb") as block:
                    block.seek(start - lo)
                    payload = block.read(n)
                assert len(payload) == n
                self.total_read += n
                return payload
        raise ValueError("The earlier public scan did not cache this declared byte range")


def direct_check(p, view, power, hz):
    z = view["range_compressed"]
    times = p["TxTime"] - p["TxTime"][0]
    hann = np.hanning(len(z))
    rows = np.arange(0, len(hz), max(1, len(hz) // 7), dtype=int)
    columns = np.arange(0, z.shape[1], max(1, z.shape[1] // 5), dtype=int)
    error = 0.
    absolute = 0.
    for r in rows:
        for c in columns:
            sample_value = sum(complex(a) * float(b) * np.exp(-2j * np.pi * hz[r] * t)
                               for a, b, t in zip(z[:, c], hann, times, strict=True))
            expected = np.abs(sample_value) ** 2 / len(z)
            error = max(error, float(abs(expected - power[r, c])))
            absolute = max(absolute, float(expected))
    relative = error / max(absolute, 1e-30)
    assert relative < 2e-6
    return dict(independent_power_values=len(rows) * len(columns),
                max_error_relative_to_checked_maximum=relative)


def scan(data, day):
    search = DAYS[day]
    oldmeta = read(PUBLIC / search / "plane.json")
    oldblind = read(PUBLIC / search / "blind.json")
    origin = data / search
    physical = LocalCPHD(origin / "cphd_ranges")
    metadata = sample.metadata(physical)
    signal, pulses, first = sample.read_window(physical, metadata)
    assert len(signal) == 64 and first == oldmeta["first_vector_index"]
    base = sample.calculate(metadata[3], signal, pulses)
    with np.load(origin / "plane_cache.npz", allow_pickle=False) as f:
        oldfields = {k: f[k] for k in f.files}
    xy = oldfields["xyz"]
    focused = oldfields["focused"]
    selected = oldfields["active"] & np.isfinite(focused) & (focused > 0)
    assert selected.sum() == oldmeta["companion_positive_cells"]
    fixed_domain = origin / "water_domain.npz"
    water_cache = data / "newark_phase_history"
    assert all((water_cache / f"tl_2024_{c}_areawater.zip").is_file() for c in COUNTIES)
    assert digest(origin / "water_blind.npz") == oldblind["positions_sha256"]
    report = dict(first_vector_index=first, pulses=len(signal), locally_read_bytes=physical.total_read,
                  new_network_bytes=0, original_window_utc=oldmeta["first_mid_last_transmit_utc"],
                  aperture_seconds=float(pulses["TxTime"][-1] - pulses["TxTime"][0]),
                  slow_sample_interval_seconds=base["aq"]["slow_interval_s"], grids={})
    for grid in GRIDS:
        power, hz = power_grid(base["range_compressed"], pulses["TxTime"], grid,
                              base["aq"]["slow_interval_s"])
        stride = grid // len(signal)
        np.testing.assert_array_equal(hz[::stride], base["doppler_hz"])
        old_maximum = float(base["power"].max())
        common_error = float(abs(power[::stride] - base["power"]).max()) / old_maximum
        assert common_error < 1e-12
        updated = dict(base, power=power, doppler_hz=hz)
        transfer = plane.transfer(xy[selected], pulses, updated, metadata[3])
        newfields = dict(oldfields)
        for k in water.CHANNELS:
            if k == "focused":
                continue
            rebuilt = np.full(selected.shape, np.nan)
            rebuilt[selected] = np.where(transfer["valid"], transfer[k], np.nan)
            if grid == 64 or k in ("short_aperture", "inverse_phase_aperture"):
                np.testing.assert_allclose(rebuilt, oldfields[k], rtol=1e-10, atol=1e-12)
                rebuilt = oldfields[k]
            newfields[k] = rebuilt
        cache = data / HERE.name / day / str(grid)
        cache.mkdir(parents=True, exist_ok=True)
        restored = cache / "plane_cache.npz"
        np.savez_compressed(restored, **newfields)
        with redirect_stdout(io.StringIO()):
            water.lock(Namespace(plane=restored, out=cache / "blind.json", output_dir=cache,
                                water_cache=water_cache, counties=COUNTIES, epsg=32618))
        freeze = read(cache / "blind.json")
        written = cache / "water_blind.npz"
        assert digest(written) == freeze["positions_sha256"]
        with (
            np.load(cache / "water_domain.npz", allow_pickle=False) as new,
            np.load(fixed_domain, allow_pickle=False) as old,
        ):
            for field in old.files:
                np.testing.assert_array_equal(new[field], old[field])
        with (
            np.load(written, allow_pickle=False) as new,
            np.load(origin / "water_blind.npz", allow_pickle=False) as old,
        ):
            always = {"focused", "short_aperture", "inverse_phase_aperture"}
            common = {}
            for field in old.files:
                if grid == 64 or field.split("__")[0] in always:
                    np.testing.assert_array_equal(new[field], old[field])
                if field.endswith("__cap20"):
                    before, after = (set(map(tuple, z[field][:, 1:])) for z in (old, new))
                    common[field] = len(before & after)
        report["grids"][str(grid)] = dict(
            rd_spectral_grid=list(power.shape), spacing_hz=float(hz[1] - hz[0]),
            shared_measured_frequency_power_error=common_error,
            physical=direct_check(pulses, base, power, hz), alarm_positions_sha256=freeze["positions_sha256"],
            water_center_count=freeze["n_water_centres_with_36_background"],
            local_spearman_to_focus=freeze["classes"]["water"]["local_contrast_correlation"],
            alarm_counts=freeze["alarms"], exact_common_old_top20_alarm_centers=common)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    args = cli.parse_args()
    report = {day: scan(args.data, day) for day in DAYS}
    save(HERE / "blind.json", report)
