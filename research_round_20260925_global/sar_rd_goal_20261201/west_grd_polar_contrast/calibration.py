"""Pointwise Sentinel-1 GRD sigma-nought using official per-polarization annotations."""

from pathlib import Path
import sys
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "west_grd_tile_recovery"))
from halo import STENCIL, ground_pixels
from raster import public_asset


METADATA_BUDGET = 2_500_000


def annotation_urls(asset, polarization):
    """Return the official annotation, radiometric gain, and noise URLs for one polarization."""
    if polarization not in {"VV", "VH"}:
        raise ValueError("Only VV and VH are supported")
    product = asset["product"]
    source = public_asset(asset["annotation"], product, "annotation/iw-vh.xml")
    base = source.rsplit("/annotation/", 1)[0]
    mode = polarization.lower()
    paths = {
        "product": f"annotation/iw-{mode}.xml",
        "gain": f"annotation/calibration/calibration-iw-{mode}.xml",
        "noise": f"annotation/calibration/noise-iw-{mode}.xml",
    }
    return {key: public_asset(f"{base}/{suffix}", product, suffix) for key, suffix in paths.items()}


def _load_xml(url, polarization):
    with urlopen(Request(url, headers={"Accept-Encoding": "identity"}), timeout=20) as response:
        length = int(response.headers.get("Content-Length", 0))
        if response.geturl() != url or response.status != 200 or not 0 < length <= METADATA_BUDGET:
            raise ValueError("Expected a bounded direct response from the public GRD annotation")
        data = response.read(length)
    if len(data) != length:
        raise ValueError("Truncated public GRD annotation")
    root = ET.fromstring(data)
    if root.findtext("adsHeader/polarisation") != polarization:
        raise ValueError("Annotation polarization differs from the requested raster")
    return root, len(data)


def _samples(vector, coordinate_tag, values_tag):
    coordinates = np.fromstring(vector.findtext(coordinate_tag, ""), dtype=float, sep=" ")
    values = np.fromstring(vector.findtext(values_tag, ""), dtype=float, sep=" ")
    if (len(coordinates) < 2 or coordinates.shape != values.shape
            or not np.isfinite(coordinates).all() or not np.isfinite(values).all()
            or (np.diff(coordinates) <= 0).any()):
        raise ValueError(f"Invalid {values_tag} vector")
    return coordinates, values


def _range_surface(nodes, values_tag, rows, cols):
    """Interpolate range on each bracketing annotation line, then interpolate azimuth."""
    lines = np.asarray([int(vector.findtext("line")) for vector in nodes])
    vectors = [_samples(vector, "pixel", values_tag) for vector in nodes]
    if len(lines) < 2 or (np.diff(lines) <= 0).any():
        raise ValueError(f"Unsorted or insufficient lines for {values_tag}")
    result = np.full(rows.shape, np.nan, dtype=float)
    supported = (rows >= lines[0]) & (rows <= lines[-1])
    brackets = np.clip(np.searchsorted(lines, rows, side="right") - 1, 0, len(lines) - 2)
    for idx in np.unique(brackets[supported]):
        here = supported & (brackets == idx)
        columns = cols[here]
        low = np.interp(columns, *vectors[idx], left=np.nan, right=np.nan)
        high = np.interp(columns, *vectors[idx + 1], left=np.nan, right=np.nan)
        weight = (rows[here] - lines[idx]) / (lines[idx + 1] - lines[idx])
        result[here] = (1 - weight) * low + weight * high
    return result


def _azimuth_noise(nodes, rows, cols):
    """Use one explicit per-swath rectangle at each pixel, with no out-of-range fill."""
    if not nodes:
        raise ValueError("Expected per-swath Sentinel-1 noise azimuth vectors")
    output = np.full(rows.shape, np.nan, dtype=float)
    covering = np.zeros(rows.shape, dtype=np.int32)
    for vector in nodes:
        first_line = int(vector.findtext("firstAzimuthLine"))
        last_line = int(vector.findtext("lastAzimuthLine"))
        first_sample = int(vector.findtext("firstRangeSample"))
        last_sample = int(vector.findtext("lastRangeSample"))
        within = ((rows >= first_line) & (rows <= last_line)
                  & (cols >= first_sample) & (cols <= last_sample))
        covering[within] += 1
        coordinates, values = _samples(vector, "line", "noiseAzimuthLut")
        output[within] = np.interp(rows[within], coordinates, values, left=np.nan, right=np.nan)
    output[(covering != 1) | (output < 0)] = np.nan
    return output


def correct_db(power_dn_db, points, reader, asset, polarization, *, subtract_noise=True):
    """Calibrate 3×3 averaged DN power at the reader's exact integer sample centers.

    Local sigma gain is interpolated at the center. With IPF thermal correction
    off, subtract the 3×3 mean of the official linear noise estimates in gain
    units. Gain-only values remain possible with subtract_noise=False. Samples
    lacking unambiguous LUT support or positive corrected power return NaN.
    """
    power_dn_db = np.asarray(power_dn_db, dtype=float)
    points = np.asarray(points, dtype=float)
    if points.shape != (*power_dn_db.shape, 2):
        raise ValueError("Expected one projected easting/northing point per value")

    urls = annotation_urls(asset, polarization)
    if reader.annotation != urls["product"]:
        raise ValueError("Reader and calibration metadata refer to different GRD assets")
    annotation, annotation_bytes = _load_xml(urls["product"], polarization)
    corrected = annotation.findtext(".//thermalNoiseCorrectionPerformed")
    if corrected not in {"true", "false"}:
        raise ValueError("Missing or invalid IPF thermal noise correction flag")
    subtract = bool(subtract_noise and corrected == "false")
    gain_xml, gain_bytes = _load_xml(urls["gain"], polarization)

    indices, rows, cols = ground_pixels(reader, points).T
    flattened = power_dn_db.reshape(-1)
    present = np.isfinite(flattened[indices])
    indices, rows, cols = indices[present], rows[present], cols[present]
    gain = _range_surface(gain_xml.findall("calibrationVectorList/calibrationVector"), "sigmaNought", rows, cols)
    power = np.power(10, flattened[indices] / 10)
    noise_bytes = 0
    invalid_noise = np.zeros(power.shape, dtype=bool)
    if subtract:
        noise_xml, noise_bytes = _load_xml(urls["noise"], polarization)
        stencil_rows = (rows[:, None] + STENCIL[:, 0]).ravel()
        stencil_cols = (cols[:, None] + STENCIL[:, 1]).ravel()
        range_power = _range_surface(noise_xml.findall("noiseRangeVectorList/noiseRangeVector"),
                                     "noiseRangeLut", stencil_rows, stencil_cols)
        azimuth_factor = _azimuth_noise(noise_xml.findall("noiseAzimuthVectorList/noiseAzimuthVector"),
                                        stencil_rows, stencil_cols)
        noise_power = (range_power * azimuth_factor).reshape(-1, len(STENCIL)).mean(axis=1)
        invalid_noise = ~np.isfinite(noise_power) | (noise_power < 0)
        power -= noise_power

    invalid_gain = ~np.isfinite(gain) | (gain <= 0)
    below_floor = np.isfinite(power) & (power <= 0) & ~invalid_gain & ~invalid_noise
    valid = np.isfinite(power) & (power > 0) & ~invalid_gain & ~invalid_noise
    result = np.full(power_dn_db.size, np.nan, dtype=float)
    result[indices[valid]] = 10 * np.log10(power[valid] / gain[valid] ** 2)
    receipt = dict(
        polarization=polarization, product=asset["product"], xml_urls=urls,
        annotation_bytes=annotation_bytes, gain_bytes=gain_bytes, noise_bytes=noise_bytes,
        ipf_thermal_noise_corrected=corrected == "true", thermal_noise_subtracted=subtract,
        gain_source="sigmaNought at rounded stencil center",
        noise_source="mean over nine native pixels" if subtract else None,
        finite_input=int(np.isfinite(flattened).sum()), input_on_reader_grid=len(indices),
        unsupported_gain=int(invalid_gain.sum()), unsupported_noise=int(invalid_noise.sum()),
        nonpositive_corrected_power=int(below_floor.sum()), finite_output=int(valid.sum()),
    )
    return result.reshape(power_dn_db.shape), receipt