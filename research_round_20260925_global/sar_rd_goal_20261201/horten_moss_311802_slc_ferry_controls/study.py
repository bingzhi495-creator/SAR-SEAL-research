"""Read paired focused SLC complex windows by public HTTP byte ranges."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import struct
from time import sleep
from types import SimpleNamespace

import numpy as np
from pyproj import Transformer
import requests
from scipy.interpolate import CubicHermiteSpline, LinearNDInterpolator
from scipy.optimize import brentq
from shapely.geometry import Point
from shapely.ops import unary_union

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
MAX_INPUT = 10_000_000
HEIGHT, WIDTH = 17, 65
SMALL_HEIGHT, SMALL_WIDTH = 5, 21
CONTROL_RANGE_M = 400
C = 299792458


def load(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SLC = load("exact_slc_source", BASE / "horten_moss_slc_annotation_geometry" / "probe.py")
REF = load("civil_reference_callback", BASE / "horten_moss_iw311802_position_interface" / "position_interface.py")
SEA = load("authoritative_marine_fkb_n50", BASE / "horten_moss_311802_water_scope" / "probe.py")
ECEF = Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True)
UTM = Transformer.from_crs("EPSG:4326", "EPSG:25832", always_xy=True)


def sea_source(location):
    def public_map(url, limit):
        for attempt in range(3):
            try:
                with requests.get(url, timeout=(8, 25), stream=True, auth=lambda q:q,
                                  headers={"Accept-Encoding": "identity"}) as response:
                    response.raise_for_status()
                    payload = response.raw.read(limit + 1)
                    if len(payload) > limit:
                        raise ValueError("N50 public marine geometry exceeds study read limit")
                    return {"source": url, "http": response.status_code, "bytes": len(payload),
                            "sha256": sha256(payload).hexdigest()}, payload
            except requests.RequestException:
                if attempt == 2:
                    raise
                sleep(attempt+1)
        raise RuntimeError("Public N50 map could not be read")

    return SEA.sea(location, SimpleNamespace(fetch=public_map))


class TIFF:
    """Strict TIFF parser for this public uncompressed, one-strip-per-line SLC."""

    def __init__(self, archive, member, chart):
        self.archive = archive
        self.base = member["measurement_data_outer_offset"]
        self.limit = member["measurement_bytes"]
        head = self.read(0, 8)
        magic, table = struct.unpack("<4sI", head)
        if magic != b"II*\0" or not 8 <= table < self.limit - 8:
            raise ValueError("Expected first-IFD offset in little-endian classic TIFF")
        count, = struct.unpack("<H", self.read(table, 2))
        if not 0 < count < 80:
            raise ValueError("Unexpected number of focused TIFF tags")
        raw = self.read(table + 2, 12 * count + 4)
        if struct.unpack_from("<I", raw, 12 * count)[0] != 0:
            raise ValueError("Expected one baseline complex GeoTIFF IFD")
        tags = {key: (kind, rows, values) for key, kind, rows, values in struct.iter_unpack("<HHII", raw[:-4])}
        self.width = self.scalar(tags, 256)
        self.height = self.scalar(tags, 257)
        # BitsPerSample, Compression, SamplesPerPixel, RowsPerStrip, PlanarConfiguration, SampleFormat.
        expected = {258: 32, 259: 1, 277: 1, 278: 1, 284: 1, 339: 5}
        if self.width != chart["width"] or self.height % chart["height"] or any(self.scalar(tags, key) != value for key, value in expected.items()):
            raise ValueError("Unsupported focus format or mismatched XML layout")
        self.counts = self.line_array(tags[279])
        self.offsets = self.line_array(tags[273])
        if not np.all(self.counts == 4 * self.width) or not np.all(np.diff(self.offsets) == self.counts[:-1]):
            raise ValueError("TIFF lines have unexpected strip padding or encoding")
        self.first_burst_row = chart["index"] * chart["height"]
        if self.offsets[self.first_burst_row] != chart["tiff_byte_offset"] or self.offsets[-1] + self.counts[-1] >= table:
            raise ValueError("Target XML burst offset and measured TIFF strip table disagree")
        self.meta = {"source_member": member["measurement_name"], "ifd_offset_in_tiff": table,
                     "full_image_dimension_lines_samples": [self.height, self.width], "tiff_entry_count": count,
                     "sample_format": "little_endian_int16_IQ_interleaved", "gzip_or_tile_codec": "none",
                     "tiff_strip_length_bytes": int(self.counts[0]), "tiff_strip_count": len(self.offsets),
                     "exact_burst_offset_agrees_with_xml": True}

    @staticmethod
    def scalar(tags, key):
        kind, count, value = tags[key]
        if kind not in (3, 4) or count != 1:
            raise ValueError("TIFF required scalar field is not a short or long")
        return value & 0xFFFF if kind == 3 else value

    def read(self, start, count):
        if not 0 <= start < start + count <= self.limit:
            raise ValueError("Read leaves the measured TIFF object")
        return self.archive.get(self.base + start, count)

    def line_array(self, tag):
        kind, count, offset = tag
        if kind != 4 or count != self.height:
            raise ValueError("TIFF strip array is not an exact U32 line table")
        return np.frombuffer(self.read(offset, 4 * count), dtype="<u4").astype(np.int64)

    def complex_line(self, plan, client):
        line, left, right = plan
        if not 0 <= line < self.height or not 0 <= left < right <= self.width:
            raise ValueError("Fixed mixed target/control range leaves exact TIFF dimensions")
        first = self.base + int(self.offsets[line]) + 4*left
        count = 4*(right-left)
        last = first + count - 1
        expected = f"bytes {first}-{last}/{self.archive.known_bytes}"
        for attempt in range(3):
            try:
                with client.get(self.archive.url, timeout=(6, 16), stream=True,
                                headers={"Range": f"bytes={first}-{last}", "Accept-Encoding": "identity"}) as response:
                    if response.status_code in (429, 502, 503, 504) and attempt < 2:
                        sleep(1+attempt)
                        continue
                    if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                        raise ValueError("Incorrect HTTP byte-range response for complex SLC strip")
                    raw = response.raw.read(count + 1)
                    if len(raw) != count:
                        raise ValueError("Complex SLC strip did not have the planned byte length")
                    return line, left, np.frombuffer(raw, dtype="<i2").reshape(right-left, 2)
            except requests.RequestException:
                if attempt == 2:
                    raise
                sleep(1+attempt)
        raise RuntimeError("Complex SLC strip could not be read under the bounded route")

    def read_lines(self, plans):
        if not plans:
            return {}
        def group(plans_part):
            with requests.Session() as client:
                client.auth = lambda request: request
                return [self.complex_line(plan, client) for plan in plans_part]

        workers = 4
        with ThreadPoolExecutor(max_workers=workers) as pool:
            values = list(pool.map(group, [plans[i::workers] for i in range(workers)]))
        return {k: (left, pixels) for result in values for k, left, pixels in result}


def products(roots):
    charts = {pol: SLC.selected(root) for pol, root in roots.items()}
    primary = charts["VH"]
    if primary is None or primary["absolute_id"] != 12428263 or any(other != primary for other in charts.values()):
        raise ValueError("Exact dual-pol lineage or validity support does not agree")
    return primary


def geometry(xml, chart):
    epoch = chart["first_zero_doppler"]
    vectors = SLC.orbit_vectors(xml)
    orbit = CubicHermiteSpline([(row[0] - epoch).total_seconds() for row in vectors],
                              [row[2] for row in vectors], [row[3] for row in vectors], extrapolate=False)
    info = xml.find("./imageAnnotation/imageInformation")
    step = float(info.findtext("azimuthTimeInterval"))
    spacing = float(info.findtext("rangePixelSpacing"))
    initial = C / 2 * float(info.findtext("slantRangeTime"))
    points = []
    for knot in SLC.grid_points(xml):
        position = np.array(ECEF.transform(float(knot["longitude"]), float(knot["latitude"]), float(knot["height"])))
        clock = (SLC.utc(knot["azimuthTime"]) - epoch).total_seconds()
        if -0.25 <= clock <= chart["height"] * step + .25:
            slant = C / 2 * float(knot["slantRangeTime"])
            points.append(((clock / step, (slant - initial) / spacing), UTM.transform(float(knot["longitude"]), float(knot["latitude"]))))
    inverse = LinearNDInterpolator([item[0] for item in points], [item[1] for item in points])
    return orbit, step, spacing, initial, inverse


def plan_lines(eligible):
    ranges = {}
    for first, starts in eligible:
        for row in range(first, first + HEIGHT):
            lo, hi = min(starts), max(starts)+WIDTH
            if row in ranges:
                previous_lo, previous_hi = ranges[row]
                lo, hi = min(previous_lo, lo), max(previous_hi, hi)
            ranges[row] = lo, hi
    return [(row, *ranges[row]) for row in sorted(ranges)]


def register(roots, water):
    chart = products(roots)
    orbit, step, spacing, origin, inverse = geometry(roots["VH"], chart)
    first, last = map(SLC.utc, SLC.RAW_SAMPLE)
    at = first + (last - first) / 2
    wet = water.buffer(-25)
    controls = round(CONTROL_RANGE_M / spacing)
    eligible = []
    counts = {"references": 0, "centre_focused_valid": 0, "complete_dual_pol_valid_triplets": 0,
              "target_N50_interior_support": 0, "all_triplet_N50_interior_support": 0}

    def accept(resolve):
        counts["references"] += 1
        point = np.array(ECEF.transform(*resolve(at), 0.0))
        closest = brentq(lambda time: (orbit(time) - point) @ orbit(time, 1), -.5, (chart["height"] - 1) * step + .5)
        line = int(round(closest / step))
        col = int(round((np.linalg.norm(orbit(closest) - point) - origin) / spacing))
        if 0 <= line < chart["height"] and chart["first_valid_sample"][line] <= col <= chart["last_valid_sample"][line] and chart["first_valid_sample"][line] >= 0:
            counts["centre_focused_valid"] += 1
        r = (line - HEIGHT // 2, line + HEIGHT // 2)
        plan = [(col + displacement - WIDTH // 2, col + displacement + WIDTH // 2) for displacement in (0, -controls, controls)]
        if not (0 <= r[0] <= r[1] < chart["height"] and all(
              chart["first_valid_sample"][row] >= 0 and chart["first_valid_sample"][row] <= start <= end <= chart["last_valid_sample"][row]
              for start, end in plan for row in range(r[0], r[1] + 1))):
            return
        counts["complete_dual_pol_valid_triplets"] += 1

        def water_ok(bounds):
            start, stop = bounds
            samples = [(i, j) for i in r for j in bounds] + [(line, (start + stop) // 2)]
            positions = inverse(samples)
            return np.isfinite(positions).all() and all(wet.covers(Point(x, y)) for x, y in positions)

        status = [water_ok(bounds) for bounds in plan]
        counts["target_N50_interior_support"] += int(status[0])
        if all(status):
            counts["all_triplet_N50_interior_support"] += 1
            eligible.append((r[0] + chart["index"] * chart["height"], tuple(left for left, _ in plan)))

    reference = REF.apply_to_311802(accept)
    return chart, eligible, counts, reference, at.isoformat(), controls, spacing


def contrast(windows):
    """Use within-channel uncalibrated I^2+Q^2 and no per-ferry outputs."""
    if not windows:
        return {"paired_count": 0}, {}
    summary = {}
    paired = {}
    for key, height, width in (("primary_17x65", HEIGHT, WIDTH), ("central_sensitivity_5x21", SMALL_HEIGHT, SMALL_WIDTH)):
        peaks, meds, nonzero = [], [], []
        start_r, start_c = (HEIGHT - height)//2, (WIDTH - width)//2
        for triplet in windows:
            cropped = triplet[:, start_r:start_r+height, start_c:start_c+width, :]
            power = np.sum(cropped.astype(np.int64)**2, axis=3)
            target, low, high = power
            if min(target.max(), low.max(), high.max(), np.median(target), np.median([low, high])) <= 0:
                raise ValueError("No positive DN power for a fully valid physical window")
            peaks.append(float(10 * np.log10(target.max() / max(low.max(), high.max()))))
            meds.append(float(10 * np.log10(np.median(target) / np.median([low, high]))))
            nonzero.append(int(np.count_nonzero(power)))
        summary[key] = {"target_windows": len(peaks), "water_control_windows": 2*len(peaks),
                        "window_shape": [height, width], "all_sample_count": 3*height*width*len(peaks),
                        "nonzero_complex_samples": sum(nonzero),
                        "target_peak_over_higher_control_peak_dB_min_median_max": np.quantile(peaks, [0, .5, 1]).tolist(),
                        "target_median_over_pooled_control_median_dB_min_median_max": np.quantile(meds, [0, .5, 1]).tolist(),
                        "pairs_peak_above_both_controls": sum(value > 0 for value in peaks),
                        "pairs_median_above_pooled_controls": sum(value > 0 for value in meds)}
        paired[key] = {"peak": np.asarray(peaks)>0, "median": np.asarray(meds)>0}
    return summary, paired


def joint(paired):
    output = {}
    for key, metrics in paired["VH"].items():
        output[key] = {}
        for metric, vh in metrics.items():
            vv = paired["VV"][key][metric]
            output[key][metric] = {"both_above": int(np.sum(vv & vh)), "VH_only_above": int(np.sum(vh & ~vv)),
                                   "VV_only_above": int(np.sum(vv & ~vh)), "neither_above": int(np.sum(~vv & ~vh))}
    return output


def channel(tiff, eligible, plans):
    focus = tiff.read_lines(plans)
    extracts = []
    for first, reference_starts in eligible:
        rows = range(first, first+HEIGHT)
        extracts.append(np.array([np.array([focus[row][1][start-focus[row][0]:start-focus[row][0]+WIDTH]
                                            for row in rows]) for start in reference_starts]))
    stats, paired = contrast(extracts)
    return tiff.meta | {"science_bytes": 4*sum(end-start for _, start, end in plans), "science_range_request_count": len(plans),
                       "image_statistics": stats}, paired


def main(output):
    with ThreadPoolExecutor(max_workers=4) as workers:
        annotation = workers.submit(SLC.read_annotations, "24FB")
        map_jobs = [workers.submit(sea_source, location) for location in ("3103_Moss", "3901_Horten")]
    roots, published = annotation.result()
    marine = [item.result() for item in map_jobs]
    water = unary_union([g for _, g in marine])
    chart, eligible, counts, independent, clock, separation, spacing = register(roots, water)
    print("Locked geometry", counts, flush=True)
    plans = plan_lines(eligible)
    # The data receipts below per channel filter all byte offsets that depend on point locations.
    scans = {}
    for pol in ("VH", "VV"):
        archive = SLC.Archive(published["url"], MAX_INPUT)
        tiff = TIFF(archive, published["receipt_by_polarization"][pol], chart)
        scans[pol] = tiff
    base_bytes = published["response_bytes"] + sum(meta["bytes"] for meta, _ in marine) + independent["official_ais_metadata_bytes"]
    header_bytes = sum(item.archive.transferred for item in scans.values())
    science_budget = len(scans)*4*sum(end-start for _, start, end in plans)
    if base_bytes + header_bytes + science_budget > MAX_INPUT:
        raise RuntimeError("Preflight blocked ranged raster reads under the fixed byte cap")
    print("Public byte plan", {"metadata": base_bytes + header_bytes, "SLC_science": science_budget}, flush=True)
    with ThreadPoolExecutor(max_workers=2) as workers:
        outputs = {pol: workers.submit(channel, tiff, eligible, plans) for pol, tiff in scans.items()}
    results = {pol: future.result() for pol, future in outputs.items()}
    aggregate = {pol: result[0] for pol, result in results.items()}
    summary = {"product": SLC.SUFFIX["24FB"], "relative_burst": chart["relative_id"], "exact_native_midpoint_utc": clock,
               "fixed_window_shape": [HEIGHT, WIDTH], "each_control_range_offset_bins": separation,
               "actual_control_offset_slope_distance_m": separation * spacing, "water_geometry_plan_counts": counts,
               "position_reference": independent, "public_annotation_bytes": published["response_bytes"],
               "public_N50_surface_sources": [meta for meta, _ in marine], "tiff_header_bytes": header_bytes,
               "focused_scientific_pixel_bytes": science_budget, "bounded_core_input_bytes": base_bytes + header_bytes + science_budget,
               "protocol_sha256": sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(), "polarizations": aggregate,
               "same_reference_joint_polarization_counts": joint({pol: result[1] for pol, result in results.items()}),
               "individual_positions_or_pixels_saved": 0, "complete_independent_scored_water_km2": 0}
    output.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")


def format_control(output):
    """A single known interior SLC line and 65 bins, independent of the AIS windows."""
    archive = SLC.Archive(SLC.NBS + SLC.SUFFIX["24FB"] + ".zip", 1024)
    expected_xml_offset, anchored_strip_bytes = 1105756995, 92076
    pixel_start = 13472315 + expected_xml_offset + 750*anchored_strip_bytes + 4*10000
    pixels = np.frombuffer(archive.get(pixel_start, 260), dtype="<i2").reshape(65, 2)
    nonzero = int(np.count_nonzero(np.any(pixels, axis=1)))
    if nonzero != 65:
        raise ValueError("The fixed technical interior control must contain 65 nonzero complex samples")
    receipt = {"physical_archive": archive.url, "burst": 311802, "polarization": "VH",
               "science_bytes": 260, "nonzero_focused_complex_samples": nonzero,
               "total_focused_complex_samples": len(pixels), "independent_of_AIS_sites": True,
               "individual_sample_coordinates_or_values_saved": 0, "formal_scored_water_km2": 0}
    output.write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "receipt.json")
    parser.add_argument("--format-control-only", action="store_true")
    args = parser.parse_args()
    (format_control if args.format_control_only else main)(args.output)
