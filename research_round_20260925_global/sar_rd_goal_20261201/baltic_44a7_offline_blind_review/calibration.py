"""Summarize image-only sigma-zero calibration on exact valid review pixels."""
import numpy as np
from scipy.interpolate import RegularGridInterpolator


def calibration_table(study, pol, lock):
    data, receipt = study.read(f"annotation/calibration/calibration-iw-{pol}.xml", 1_500_000)
    root = study.xml(data)
    annotation = root.find("adsHeader")
    identity = ("S1A", pol.upper(), "56269")
    found = tuple(annotation.findtext(k) for k in ("missionId", "polarisation", "absoluteOrbitNumber"))
    if found != identity:
        raise ValueError("Public sigma-zero LUT identity differs")
    offset = float(root.findtext("calibrationInformation/absoluteCalibrationConstant"))
    vectors = root.findall(".//calibrationVector")
    lines = np.asarray([int(item.findtext("line")) for item in vectors])
    pixels = [np.fromstring(item.findtext("pixel"), sep=" ", dtype=int) for item in vectors]
    sigma = np.vstack([np.fromstring(item.findtext("sigmaNought"), sep=" ") for item in vectors])
    shape = lock["by_pol"][pol]["original_shape"]
    if (not all(np.array_equal(pixels[0], trial) for trial in pixels)
            or lines.min() != 0 or pixels[0].min() != 0
            or lines.max() < shape[0] - 1 or pixels[0].max() < shape[1] - 1
            or np.min(sigma) <= 0):
        raise ValueError("Public LUT fails native row and sample consistency")
    return RegularGridInterpolator((lines, pixels[0]), sigma), receipt, sigma.shape, offset


def report(study, samples, lock):
    bands = {}
    used_gain = {}
    probabilities = (0, 2, 50, 98, 100)
    for pol, records in samples.items():
        table, source, shape, offset = calibration_table(study, pol, lock)
        pixels, dn = [], []
        for points, values in records:
            gain = table(np.rint(points))
            pixels.append(20 * np.log10(gain))
            dn.append(20 * np.log10(values.astype(np.float32)))
        gain = np.concatenate(pixels)
        values = np.concatenate(dn)
        calibrated = values - gain
        used_gain[pol] = gain
        bands[pol] = dict(lut_source=source, lut_shape=shape, absolute_calibration_constant_in_lut=offset,
                          dn_display_db_percentiles=np.percentile(values, probabilities).tolist(),
                          sigma_nought_before_noise_removal_db_percentiles=np.percentile(
                              calibrated, probabilities).tolist(),
                          gain_db_range=float(np.ptp(gain)), radiometric_pixels=len(values),
                          sigma_lut_gain_db_percentiles=np.percentile(gain, probabilities).tolist())
    return dict(percentiles=probabilities, by_pol=bands, same_locations_used=True,
                largest_vv_vh_gain_difference_db=float(np.max(abs(used_gain["vv"]-used_gain["vh"]))),
                noise_removal_applied=False, display_images_unchanged=True,
                definition="sigma_nought = DN^2 / sigmaNought_LUT^2; the annotated absolute calibration constant is already built into the product LUT")
