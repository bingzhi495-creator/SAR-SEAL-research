"""Complex linear localized azimuth focuser and its discrete Hermitian transpose."""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rc_geolocation import ChipGeometry, _annotation, _epoch


class LocalFocus:

    def __init__(self, xml, safe, height, device):
        self.height = height
        self.device = device
        self.geometry = g = ChipGeometry.from_metadata(xml, safe,
                                                       (height, 512))
        a = _annotation(g.safe_path)
        burst = int(
            xml.findtext("ProcessingData/Corner_Coord/SARData_Line").split()
            [0]) // len(g.first_valid)
        item = a.findall(".//burstList/burst")[burst]
        prf = float(a.findtext(".//prf"))
        wavelength = 299792458. / float(a.findtext(".//radarFrequency"))
        spacing = float(a.findtext(".//rangePixelSpacing"))
        tau = float(a.findtext(".//imageInformation/slantRangeTime"))
        estimate = a.findall(".//azimuthFmRate")[burst]
        c = np.fromstring(estimate.findtext("azimuthFmRatePolynomial"),
                          sep=" ")
        tref = float(estimate.findtext("t0"))
        first = _epoch(item, "sensingTime") - _epoch(
            item, "azimuthTime") + (g.cropped_start - 1) / prf
        y = np.arange(512, dtype=np.float64)
        t = np.arange(height, dtype=np.float64)
        focus = (g.burst_row + y) * g.line_interval
        dt = first + t[None, :] / prf - focus[:, None]
        center = g.raw_at_first - g.cropped_start + y * g.slope
        relative = (t[None, :] - center[:, None]) / g.aperture
        taper = np.where(
            abs(relative) < .5, .5 + .5 * np.cos(2 * np.pi * relative), 0.)
        norm = np.sqrt(np.square(taper).sum(1)).clip(1)
        self.parts = []

        def tensor(x):
            return torch.as_tensor(x, device=device)

        for left in range(0, 512, 128):
            right = left + 128
            start, stop = max(0, left - 96), min(512, right + 96)
            delay = tau + 2 * (g.first_sample - 1 +
                               (left + right - 1) / 2) * spacing / 299792458.
            ka = np.polynomial.polynomial.polyval(delay - tref, c)
            phase = np.exp(-1j * np.pi * ka * dt**2)
            for n in range(4):
                u0, u1 = n / 4 - .5, (n + 1) / 4 - .5
                window = taper * ((relative >= u0) &
                                  (relative < u1)) / norm[:, None]
                w = tensor((window * phase).astype(np.complex64))
                tmid = first + (center + g.aperture *
                                (u0 + u1) / 2) / prf - focus
                offset = -wavelength * ka * tmid**2 / (4 * spacing)
                src = np.arange(left, right)[None, :] + offset[:, None] - start
                lo = np.floor(src).astype(np.int64)
                frac = tensor((src - lo).astype(np.float32))
                valid = tensor((lo >= 0) & (lo + 1 < stop - start))
                low = tensor(lo.clip(0, stop - start - 2))
                self.parts.append(
                    (left, right, start, stop, w, low, frac, valid))

    def forward(self, x):
        out = torch.zeros((512, 512),
                          device=self.device,
                          dtype=torch.complex64)
        for left, right, start, stop, w, lo, frac, valid in self.parts:
            # This is the unitary-FFT filter inner product in pulse coordinates.
            sub = w @ x[:, start:stop]
            out[:, left:right] += valid * (
                (1 - frac) * sub.gather(1, lo) + frac * sub.gather(1, lo + 1))
        return out

    def adjoint(self, y):
        out = torch.zeros((self.height, 512),
                          device=self.device,
                          dtype=torch.complex64)
        for left, right, start, stop, w, lo, frac, valid in self.parts:
            # Transpose the range interpolation with the same boundary masks and weights.
            z = y[:, left:right] * valid
            sub = torch.zeros((512, stop - start),
                              device=self.device,
                              dtype=torch.complex64)
            sub.scatter_add_(1, lo, (1 - frac) * z)
            sub.scatter_add_(1, lo + 1, frac * z)
            out[:, start:stop] += w.conj().T @ sub
        return out
