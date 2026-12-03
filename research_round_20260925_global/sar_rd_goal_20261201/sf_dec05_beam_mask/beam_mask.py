"""Reconstruct product-model illumination for an already verified public CPHD aperture."""
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
import json
import sys

import numpy as np
from numpy.polynomial.polynomial import polyval2d

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "independent_sf_fx64_probe"))
from probe import BoundedMetadata
from sample import C, metadata

PRIMARY_DB = -3.0
SENSITIVITY_DB = -6.0
FIRST_VECTOR = 84568
PULSES = 64
FIRST_FX = 33472
FX_COUNT = 2048


def vector(node, tags):
    return np.asarray([float(node.findtext(key)) for key in tags])


def polynomial(node):
    degrees = [int(node.get(f"order{i}")) for i in (1, 2)]
    coeff = np.zeros(tuple(degree + 1 for degree in degrees))
    for item in node.findall("Coef"):
        coeff[int(item.get("exponent1")), int(item.get("exponent2"))] = float(item.text)
    return coeff


@dataclass
class Antenna:
    position: np.ndarray
    axis_x: np.ndarray
    axis_y: np.ndarray
    electronic: np.ndarray
    array_gain: np.ndarray
    element_gain: np.ndarray
    frequency_hz: float
    gain_zero_db: float
    grid_ids: tuple

    @property
    def axis_z(self):
        return np.cross(self.axis_x, self.axis_y)

    def relative_gain(self, points):
        look = points[:, None, :] - self.position
        look /= np.linalg.norm(look, axis=2, keepdims=True)
        x = np.einsum("pni,ni->pn", look, self.axis_x)
        y = np.einsum("pni,ni->pn", look, self.axis_y)
        front = np.einsum("pni,ni->pn", look, self.axis_z) > 0
        ex, ey = self.electronic.T
        relative = (polyval2d(x - ex, y - ey, self.array_gain)
                    + polyval2d(x, y, self.element_gain)
                    - polyval2d(0, 0, self.array_gain) - polyval2d(ex, ey, self.element_gain))
        return np.where(front, relative, -np.inf)


@dataclass
class Beam:
    tx: Antenna
    rx: Antenna
    xml: object
    pvp: dict
    metadata: dict
    support_info: dict

    def gain_min(self, points_ecef):
        """Minimum modeled relative two-way gain over the observed 64 pulse positions."""
        points = np.asarray(points_ecef, dtype=float)
        shape = points.shape[:-1]
        if not points.ndim or points.shape[-1] != 3 or not np.isfinite(points).all():
            raise ValueError("Expected finite WGS84 ECEF positions in metres")
        pts = points.reshape(-1, 3)
        out = np.empty(len(pts))
        for first in range(0, len(pts), 512):
            batch = slice(first, first + 512)
            out[batch] = np.min(self.tx.relative_gain(pts[batch]) + self.rx.relative_gain(pts[batch]), axis=1)
        return out.reshape(shape)

    def range_mask(self, points_ecef):
        """All-pulse differential delay remains one observed bin inside the recorded axis."""
        points = np.asarray(points_ecef, dtype=float)
        shape = points.shape[:-1]
        if not points.ndim or points.shape[-1] != 3 or not np.isfinite(points).all():
            raise ValueError("Expected finite WGS84 ECEF positions in metres")
        srp = self.pvp["SRPPos"]
        ref = np.linalg.norm(self.tx.position - srp, axis=1) + np.linalg.norm(self.rx.position - srp, axis=1)
        delay = self.pvp["delay"]
        guard = delay[1] - delay[0]
        pts = points.reshape(-1, 3)
        out = np.empty(len(pts), dtype=bool)
        for first in range(0, len(pts), 512):
            batch = slice(first, first + 512)
            x = pts[batch, None]
            path = (np.linalg.norm(x - self.tx.position, axis=2) + np.linalg.norm(x - self.rx.position, axis=2) - ref) / C
            out[batch] = ((path.min(axis=1) >= delay[0] + guard) & (path.max(axis=1) <= delay[-1] - guard))
        return out.reshape(shape)


def ecef(lon, lat, height=0.):
    """Convert geodetic longitude, latitude and ellipsoid height to WGS84 ECEF."""
    lon, lat = np.deg2rad(lon), np.deg2rad(lat)
    e2 = 0.0066943799901413165
    rn = 6378137. / np.sqrt(1 - e2 * np.sin(lat)**2)
    return np.stack(((rn + height) * np.cos(lat) * np.cos(lon),
                     (rn + height) * np.cos(lat) * np.sin(lon),
                     (rn * (1 - e2) + height) * np.sin(lat)), axis=-1)


def admit_cells(beam, corners_ecef, threshold_db=PRIMARY_DB):
    """Test all center and corner positions supplied for each cell."""
    if threshold_db not in (PRIMARY_DB, SENSITIVITY_DB):
        raise ValueError("Only the pre-fixed total two-way thresholds are admitted")
    return np.all(beam.range_mask(corners_ecef) & (beam.gain_min(corners_ecef) >= threshold_db), axis=-1)


def load_beam():
    original = json.loads((PUBLIC / "sf_dec05_supported_refs" / "result.json").read_text(encoding="utf-8"))
    src = BoundedMetadata(original["source_url"])
    src.session.trust_env = False
    try:
        header = src.part(0, 1024).split(b"\f\n", 1)[0].decode("ascii")
        fields = dict(line.split(" := ", 1) for line in header.splitlines()[1:])
        version, xml, blocks, _, fmt = metadata(src)
        size = int(xml.findtext("Data/Channel/NumSamples"))
        channel = xml.find("Channel/Parameters")
        channel_data, = xml.findall("Data/Channel")
        if fmt != "CF8" or version != "CPHD/1.1.0" or src.etag != original["source_etag"]:
            raise ValueError("CPHD identity/format mismatch")
        if channel.findtext("Identifier") != channel_data.findtext("Identifier") or int(channel_data.findtext("SignalArrayByteOffset")) != 0:
            raise ValueError("Unexpected CPHD channel binding")
        stride = int(xml.findtext("Data/NumBytesPVP"))
        offset = blocks["PVP"][0] + int(channel_data.findtext("PVPArrayByteOffset")) + FIRST_VECTOR * stride
        raw = src.part(offset, PULSES * stride)

        def field(path, count, fmt=">f8"):
            node = xml.find("PVP/" + path)
            offset = 8 * int(node.findtext("Offset"))
            if int(node.findtext("Size")) != count or offset + 8 * count > stride:
                raise ValueError(f"Unsupported PVP layout for {path}")
            return np.ndarray((PULSES, count), dtype=fmt, buffer=raw, offset=offset, strides=(stride, 8)).astype(float)

        def read_antenna(prefix):
            pattern_id = channel.findtext(f"Antenna/{prefix}APATId")
            center_id = channel.findtext(f"Antenna/{prefix}APCId")
            pattern = xml.find(f"Antenna/AntPattern[Identifier='{pattern_id}']")
            center = xml.find(f"Antenna/AntPhaseCenter[Identifier='{center_id}']")
            frame = xml.find(f"Antenna/AntCoordFrame[Identifier='{center.findtext('ACFId')}']")
            if frame.findtext("UseACFPVP") != "true" or np.any(vector(center.find("APCXYZ"), ("X", "Y", "Z"))):
                raise ValueError("Uninitialized per-pulse beam-axis / phase center rule")
            polynomial_eb = np.asarray([float(pattern.findtext(f"EB/{key}Poly/Coef")) for key in ("DCX", "DCY")])
            e = field(f"{prefix}Antenna/{prefix}EB", 2)
            if np.any(e != 0) or np.any(polynomial_eb != 0):
                raise ValueError("Only this acquisition's zero electronic steering has been audited")
            if any(pattern.find(key) is not None for key in ("EBFreqShift", "EBFreqShiftSF", "MLFreqDilation", "MLFreqDilationSF", "GainBSPoly")):
                raise ValueError("Unexpected frequency-dependent pattern parameters")
            a = Antenna(field(f"{prefix}Pos", 3), field(f"{prefix}Antenna/{prefix}ACX", 3),
                        field(f"{prefix}Antenna/{prefix}ACY", 3), e,
                        polynomial(pattern.find("Array/GainPoly")), polynomial(pattern.find("Element/GainPoly")),
                        float(pattern.findtext("FreqZero")), float(pattern.findtext("GainZero")),
                        tuple(pattern.findtext(element + "/AntGPId") for element in ("Array", "Element")))
            if not (np.allclose(np.linalg.norm(a.axis_x, axis=1), 1, rtol=0, atol=1e-10)
                    and np.allclose(np.linalg.norm(a.axis_y, axis=1), 1, rtol=0, atol=1e-10)
                    and np.allclose((a.axis_x * a.axis_y).sum(axis=1), 0, rtol=0, atol=1e-10)):
                raise ValueError("The CPHD antenna axes are not orthonormal")
            return a

        tx, rx = [read_antenna(prefix) for prefix in ("Tx", "Rcv")]
        pvp = {name: field(name, 1).flatten() for name in ("TxTime", "SC0", "SCSS", "TOA1", "TOA2", "FX1", "FX2")}
        pvp["SRPPos"] = field("SRPPos", 3)
        spacing = np.median(pvp["SCSS"])
        start = pvp["SC0"] + FIRST_FX * pvp["SCSS"]
        stop = start + (FX_COUNT - 1) * pvp["SCSS"]
        if (not np.all(field("SIGNAL", 1, ">i8") == 1)
                or np.any(start < pvp["FX1"]) or np.any(stop > pvp["FX2"]) or np.ptp(pvp["SCSS"]) != 0 or FIRST_FX + FX_COUNT > size):
            raise ValueError("Sampled frequency interval must agree with the original valid aperture")
        epoch = datetime.fromisoformat(xml.findtext("Global/Timeline/CollectionStart").replace("Z", "+00:00"))
        utc = [(epoch + timedelta(seconds=float(x))).isoformat() for x in pvp["TxTime"][[0, -1]]]
        delay = np.fft.fftshift(np.fft.fftfreq(FX_COUNT, spacing))
        pvp["delay"] = delay[(delay >= pvp["TOA1"].max()) & (delay <= pvp["TOA2"].min())]
        if (utc != original["exact_window_tx_times_utc"] or len(pvp["delay"]) != original["range_supported_bins"]
                or not np.allclose(pvp["delay"][[0, -1]] * C / 2, original["bounds_differential_slant_m"])):
            raise ValueError("Aperture parameters disagree with the originally read science window")

        support = {}
        for key in ("Tx", "Rcv"):
            antenna = tx if key == "Tx" else rx
            for kind, identifier in zip(("array", "element"), antenna.grid_ids):
                grid = xml.find(f"SupportArray/AntGainPhase[Identifier='{identifier}']")
                layout = xml.find(f"Data/SupportArray[Identifier='{identifier}']")
                sizes = tuple(int(layout.findtext(key)) for key in ("NumRows", "NumCols", "BytesPerElement"))
                offset = int(layout.findtext("ArrayByteOffset"))
                if grid.findtext("ElementFormat") != "Gain=F4;Phase=F4;" or sizes[-1] != 8:
                    raise ValueError("Unexpected antenna support encoding")
                if offset < 0 or offset + np.prod(sizes) > int(fields["SUPPORT_BLOCK_SIZE"]):
                    raise ValueError("Antenna support array exceeds its CPHD block")
                support[f"{key}_{kind}"] = (vector(grid, ("X0", "Y0")), vector(grid, ("XSS", "YSS")), sizes,
                                            int(fields["SUPPORT_BLOCK_BYTE_OFFSET"]) + offset)

        met = dict(source_url=src.url, etag=src.etag, cp_hd_version=version, metadata_bytes=src.total_read,
                   tx_utc=utc, all_signal_flags_valid=True, waveform_bytes=0,
                   observed_frequency_hz=[float(np.min(start)), float(np.max(stop))],
                   modeled_reference_frequency_hz=[tx.frequency_hz, rx.frequency_hz],
                   zero_steering_reference_gain_db=[tx.gain_zero_db, rx.gain_zero_db],
                   nominal_phase_center_hae_m=float(xml.findtext("SceneCoordinates/IARP/LLH/HAE")))
        return Beam(tx, rx, xml, pvp, met, support)
    finally:
        src.close()
