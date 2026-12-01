"""Map measured range-compressed pulse centres to the focused chip and its WGS84 footprint."""

from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.interpolate import RegularGridInterpolator


def _epoch(node, field):
    return datetime.fromisoformat(node.findtext(field).rstrip("Z")).replace(tzinfo=timezone.utc).timestamp()


@lru_cache(maxsize=64)
def _annotation(path):
    return ET.parse(path).getroot()


@lru_cache(maxsize=64)
def _earth_grid(path):
    rows = {}
    for point in _annotation(path).findall(".//geolocationGridPoint"):
        rows.setdefault(int(point.findtext("line")),[]).append(point)
    times, grid = [], []
    pixels = None
    for _, row in sorted(rows.items()):
        row.sort(key=lambda p:int(p.findtext("pixel")))
        column_axis = [int(p.findtext("pixel")) for p in row]
        if pixels is not None and column_axis != pixels:
            raise ValueError("Unexpected nonrectangular Sentinel-1 geolocation grid")
        pixels = column_axis
        times.append(np.mean([_epoch(p,"azimuthTime") for p in row]))
        grid.append([(float(p.findtext("latitude")),float(p.findtext("longitude"))) for p in row])
    return RegularGridInterpolator((times,pixels),np.asarray(grid),bounds_error=False,fill_value=None)


@lru_cache(maxsize=512)
def _burst(path, first_scene_line):
    annotation = _annotation(path)
    def val(tag):
        return float(annotation.findtext(".//" + tag))
    nl = int(val("linesPerBurst"))
    burst_id = first_scene_line // nl
    burst = annotation.findall(".//burstList/burst")[burst_id]
    local_line = first_scene_line - burst_id * nl
    mid = (nl - 1) / 2
    prf = val("prf")
    dt = val("azimuthTimeInterval")
    orbit = annotation.findall(".//orbitList/orbit")
    velocity = [np.linalg.norm([float(o.findtext("velocity/" + axis)) for axis in "xyz"]) for o in orbit]
    speed = np.interp(_epoch(burst, "sensingTime") + mid / prf, [_epoch(o,"time") for o in orbit], velocity)
    ks = 2 * speed / 299792458. * val("radarFrequency") * np.deg2rad(val("azimuthSteeringRate"))
    tau_offset = (val("numberOfSamples") - 1) / (2 * val("rangeSamplingRate"))
    def polynomial(tag, field):
        node = annotation.findall(".//" + tag)[burst_id]
        coefs = np.fromstring(node.findtext(field), sep=" ")
        return np.polynomial.polynomial.polyval(tau_offset, coefs)
    ka = polynomial("azimuthFmRate", "azimuthFmRatePolynomial")
    dc = polynomial("dcEstimate", "dataDcPolynomial")
    slope = ka / (ka - ks) * dt * prf
    aperture = float(annotation.findall(".//processingBandwidth")[1].text) / abs(ka) * prf
    raw_at_first = ((local_line - mid) * slope + dc / ka * prf
                    + (_epoch(burst,"azimuthTime") - _epoch(burst,"sensingTime") + mid * dt) * prf + 1)
    requested_start = np.floor(raw_at_first - aperture / 2)
    cropped_start = max(1., requested_start)
    return slope, aperture, raw_at_first, cropped_start, local_line, np.fromstring(
        burst.findtext("firstValidSample"), sep=" ", dtype=int), np.fromstring(
        burst.findtext("lastValidSample"), sep=" ", dtype=int)


@dataclass
class ChipGeometry:
    slope: float
    aperture: float
    raw_at_first: float
    cropped_start: float
    burst_row: int
    first_sample: int
    first_valid: np.ndarray
    last_valid: np.ndarray
    latitudes: np.ndarray
    longitudes: np.ndarray
    rc_height: int
    safe_path: Path
    first_time: float
    line_interval: float

    @classmethod
    def from_metadata(cls, patch, safe_root, rc_shape):
        if rc_shape[1] != 512:
            raise ValueError("Expected the author's range-rescaled 512-column RC patch")
        product, swath = patch.findtext("SARData/SARProduct"), patch.findtext("SARData/SLCSwath")
        if product is None or Path(product).name != product or swath not in ("1","2","3"):
            raise ValueError("Unrecognised focused-product metadata")
        corner = patch.find("ProcessingData/Corner_Coord")
        def values(field):
            return np.fromstring(corner.findtext(field), sep=" ")
        lines, samples = values("SARData_Line"), values("SARData_Sample")
        if list(lines-lines[0]) != [0,0,511,511] or list(samples-samples[0]) != [0,511,511,0]:
            raise ValueError("Unsupported corner ordering or dimensions")
        safe_path = safe_root / product / ("IW" + swath + ".xml")
        slope, aperture, raw_at_first, start, burst_row, lo, hi = _burst(safe_path,int(lines[0]))
        annotation = _annotation(safe_path)
        line_interval = float(annotation.findtext(".//azimuthTimeInterval"))
        burst = annotation.findall(".//burstList/burst")[int(lines[0]) // len(lo)]
        first_time = _epoch(burst,"azimuthTime") + (burst_row - 1) * line_interval
        return cls(slope,aperture,raw_at_first,start,burst_row,int(samples[0]),lo,hi,
                   values("Latitude"),values("Longitude"),int(rc_shape[0]),safe_path,first_time,line_interval)

    def focused(self, t, x):
        """Physical pulse coordinate (zero based) to subpixel focused row and column."""
        return (np.asarray(t) + self.cropped_start - self.raw_at_first) / self.slope, np.asarray(x)

    def focused_label(self,t,x):
        """Publisher nominal (unclipped) support-box midpoint to focused bounding-box centre."""
        return (np.asarray(t) - self.aperture/2) / self.slope, np.asarray(x)

    def nominal_to_physical(self,t):
        """Translate nominal pulse indices before burst clipping to the stored RC array."""
        return np.asarray(t) + np.floor(self.raw_at_first-self.aperture/2) - self.cropped_start

    def pulse(self,row):
        return self.raw_at_first - self.cropped_start + self.slope*np.asarray(row)

    def expected_height(self):
        """Chip height assuming the lower raw-burst edge does not truncate the patch."""
        last = np.floor(self.raw_at_first + 511*self.slope + self.aperture/2)
        return int(last-self.cropped_start+1)

    @property
    def clipped_origin(self):
        return np.floor(self.raw_at_first - self.aperture/2) < 1.

    def safe_geo(self,row,col):
        row,col = np.broadcast_arrays(row,col)
        grid_positions = np.stack((self.first_time+row*self.line_interval, self.first_sample-1+col),axis=-1)
        result = _earth_grid(self.safe_path)(grid_positions)
        return result[...,0].reshape(row.shape),result[...,1].reshape(row.shape)

    def geo(self, row, col):
        u,v = np.asarray(col)/511.,np.asarray(row)/511.
        def interpolate(c):
            return (1-v)*((1-u)*c[0]+u*c[1]) + v*((1-u)*c[3]+u*c[2])
        return interpolate(self.latitudes),interpolate(self.longitudes)

    def valid(self,t,x):
        row,col = self.focused(t,x)
        rr = np.rint(row).astype(int) + self.burst_row - 1
        cc = np.rint(col).astype(int) + self.first_sample - 1
        bounded = np.clip(rr,0,len(self.first_valid)-1)
        return ((np.asarray(t)>=0)&(np.asarray(t)<self.rc_height)&(row>=0)&(row<=511)&(col>=0)&(col<=511)
                &(rr>=0)&(rr<len(self.first_valid))&(self.first_valid[bounded]>=0)
                &(cc>=self.first_valid[bounded])&(cc<=self.last_valid[bounded]))

    def searchable_polygons(self, half_time=32, half_range=16):
        """Conservative strips of valid focused locations between extreme sliding-window centres."""
        from shapely.geometry import Polygon

        first_row = max(0.,float(self.focused(half_time,0)[0]))
        last_row = min(511.,float(self.focused(self.rc_height-half_time,0)[0]))
        spans = []
        if first_row >= last_row:
            return spans
        for row in range(int(np.floor(first_row)),int(np.ceil(last_row))):
            i = row+self.burst_row-1
            if i < 0 or i+1 >= len(self.first_valid) or min(self.first_valid[i:i+2]) < 0:
                continue
            left = max(half_range, int(max(self.first_valid[i:i+2]))-self.first_sample+1)
            right = min(512-half_range, int(min(self.last_valid[i:i+2]))-self.first_sample+1)
            top,bottom = max(first_row,row),min(last_row,row+1)
            if right <= left or bottom <= top:
                continue
            if spans and spans[-1][1] == top and spans[-1][2:] == (left,right):
                spans[-1] = (spans[-1][0],bottom,left,right)
            else:
                spans.append((top,bottom,left,right))
        result = []
        for top,bottom,left,right in spans:
            lat,lon=self.geo([top,top,bottom,bottom],[left,right,right,left])
            result.append(Polygon(zip(lon,lat)))
        return result
