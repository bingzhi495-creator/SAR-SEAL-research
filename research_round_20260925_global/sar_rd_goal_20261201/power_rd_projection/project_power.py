"""Build offline common-coordinate amplitude views from indexed real local Doppler powers."""

import argparse
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
import torch
from torch.nn.functional import grid_sample

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rc_geolocation import ChipGeometry, _annotation, _epoch


def check_input(power, centers, count):
    if power.dtype != np.float32 or power.shape != (len(centers), 64, 512):
        raise ValueError("Expected 64-bin real float32 channel power at 512 range samples")
    if count < 1 or not np.array_equal(centers, np.arange(0, count, 16)):
        raise ValueError("Incomplete or incompatible observation grid")
    if not np.isfinite(power).all() or np.any(power < 0):
        raise ValueError("Power must be finite and nonnegative")


def sensor_parameters(header, safe, count):
    if {node.tag for node in header.iter()} != {
            "metadata", "SARData", "SARProduct", "SLCSwath", "ProcessingData", "Corner_Coord",
            "SARData_Line", "SARData_Sample", "Latitude", "Longitude"}:
        raise ValueError("Input accepts the acquisition-only header")
    geom = ChipGeometry.from_metadata(header, safe, (count, 512))
    annotation = _annotation(geom.safe_path)
    burst_id = int(header.findtext("ProcessingData/Corner_Coord/SARData_Line").split()[0]) // len(geom.first_valid)
    burst = annotation.findall(".//burstList/burst")[burst_id]
    prf = float(annotation.findtext(".//prf"))
    spacing = float(annotation.findtext(".//rangePixelSpacing"))
    wavelength = 299792458 / float(annotation.findtext(".//radarFrequency"))
    delay = float(annotation.findtext(".//imageInformation/slantRangeTime"))
    polynomial = annotation.findall(".//azimuthFmRate")[burst_id]
    reference = float(polynomial.findtext("t0"))
    coefficients = np.fromstring(polynomial.findtext("azimuthFmRatePolynomial"), sep=" ")
    delay = delay + 2 * (geom.first_sample - 1 + np.arange(512)) * spacing / 299792458
    chirp_rate = np.polynomial.polynomial.polyval(delay - reference, coefficients)
    first_time = _epoch(burst, "sensingTime") - _epoch(burst, "azimuthTime") + (geom.cropped_start - 1) / prf
    return geom, prf, spacing, wavelength, chirp_rate, first_time


@torch.inference_mode()
def project(power, centers, count, header, safe, sign=1, migrate=True, bandwidth="single", device="cuda"):
    check_input(power, centers, count)
    if sign not in (-1, 1) or bandwidth not in ("single", "three", "all"):
        raise ValueError("Unknown Doppler convention or smoothing")
    geom, prf, spacing, wavelength, chirp_rate, first_time = sensor_parameters(header, safe, count)
    def tensor(array):
        return torch.as_tensor(array, dtype=torch.float32, device=device)
    row = np.arange(512)
    # The symmetrical 64-sample window covers [center-32, center+31].
    frame_time = centers[:, None] - .5
    delta = tensor(first_time + frame_time / prf - (geom.burst_row + row[None, :]) * geom.line_interval)
    relative = (frame_time - geom.pulse(row)[None, :]) / geom.aperture
    taper = np.where(abs(relative) < .5, .5 + .5 * np.cos(2 * np.pi * relative), 0.)
    aperture_weight = tensor(taper ** 2)
    hann_energy = np.hanning(64) ** 2
    sample_grid = centers[:, None] + np.arange(-32, 32)
    observed = ((sample_grid >= 0) & (sample_grid < count)) @ hann_energy / hann_energy.sum()
    # Observations adjacent to burst boundaries have proportionally less source window energy.
    power = tensor(power) / tensor(observed)[:, None, None]
    if bandwidth == "three":
        power = (power.roll(-1, 1) + 2 * power + power.roll(1, 1)) * .25
    if bandwidth == "all":
        power = power.mean(dim=1, keepdim=True)
    else:
        power = torch.cat([power, power[:, :1]], dim=1)
    columns = tensor(np.arange(512))[None, None, :]
    rates = tensor(chirp_rate)[None, None, :]
    total = torch.zeros((512, 512), dtype=torch.float32, device=device)
    support = torch.zeros_like(total)
    for start in range(0, len(centers), 6):
        step = slice(start, start + 6)
        dt = delta[step, :, None]
        target_freq = sign * dt * rates
        if migrate:
            source_col = columns - wavelength * rates * dt.square() / (4 * spacing)
        else:
            source_col = columns.expand_as(target_freq)
        valid = (source_col >= 0) & (source_col <= 511)
        if bandwidth == "all":
            normalized_freq = torch.zeros_like(source_col)
        else:
            # fftshift puts DC at index 32. Index 64 is a copy of bin zero for periodic interpolation.
            normalized_freq = torch.remainder(32 + 64 * target_freq / prf, 64) / 32 - 1
        grid = torch.stack((source_col * (2 / 511) - 1, normalized_freq), dim=-1)
        value = grid_sample(power[step, None], grid, align_corners=True, mode="bilinear")[:, 0]
        weight = aperture_weight[step, :, None] * valid
        total += (value * weight).sum(0)
        support += weight.sum(0)
    amplitude = (total / support.clamp_min(1.e-12)).clamp_min(0.).sqrt()
    return amplitude.cpu().numpy()


def validate(args):
    config = json.loads(args.selection.read_text())["selected"]
    paths = sorted(args.power.glob("*.npz"))
    if len(paths) != 311:
        raise ValueError("Expected complete public validation power series")
    for group in ("ridge", "broad"):
        (args.out / group).mkdir(parents=True, exist_ok=True)
    for path in paths:
        with np.load(path, allow_pickle=False) as pack:
            if set(pack.files) != {"power", "centers", "sample_count", "header"}:
                raise ValueError("Only pure power and acquisition header fields allowed")
            values = pack["power"], pack["centers"], int(pack["sample_count"].item())
            header = ET.fromstring(str(pack["header"].item()))
        for group, smooth in (("ridge", config["bandwidth"]), ("broad", "all")):
            image = project(*values, header, args.safe, config["sign"], config["migrate"], smooth)
            np.save(args.out / group / (path.stem + ".npy"), image, allow_pickle=False)
    print("Validated power arrays", len(paths), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("power", "selection", "safe", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    torch.set_num_threads(2)
    validate(p.parse_args())
