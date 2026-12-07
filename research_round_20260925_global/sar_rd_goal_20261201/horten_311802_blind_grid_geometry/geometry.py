"""Plan an independent fixed 200 m sea-grid search using public geometry only."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
from pyproj import Transformer
from shapely.geometry import Point, box
from shapely.ops import transform, unary_union


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
WATER = PUBLIC / "horten_moss_311802_water_scope"
BEAM = PUBLIC / "horten_311802_beam_support_audit"
RANGE = PUBLIC / "horten_311802_range_clock_audit" / "results.json"
KYST_FETCH = PUBLIC / "horten_moss_kystverket_position_join" / "probe.py"
SELECTION = PUBLIC / "horten_moss_311802_native_main_beam_recheck" / "geometry.py"
STEP = 200
HALF = STEP / 2
C = 299792458
MARGIN_M = 200.
CAP = 12 * 1024 * 1024


@dataclass(frozen=True)
class GridRow:
    grid_id: str
    easting_m: int
    northing_m: int
    longitude: float
    latitude: float
    water_overlap_m2: float
    is_full_water_cell: bool
    start_pri: int
    stop_pri: int
    support_first_pri: int
    support_last_pri: int
    nominal_receive_utc: tuple
    planned_mask: tuple


def loads(path):
    return json.loads(path.read_bytes())


def source_shapes():
    """Recreate the existing joint N50 water using public water and CMR only."""
    water = runpy.run_path(str(WATER / "probe.py"))
    official = runpy.run_path(str(KYST_FETCH))
    old = loads(WATER / "receipt.json")
    with ThreadPoolExecutor(4) as work:
        sea = [work.submit(water["sea"], location, SimpleNamespace(fetch=official["fetch"]))
               for location in ("3103_Moss", "3901_Horten")]
        views = [work.submit(official["polygons"], identifier) for identifier in ("G4442601200-ASF", "G4442601345-ASF")]
        sea = [f.result() for f in sea]
        views = [f.result() for f in views]
    for (current, _), prior in zip(sea, old["sources"]["kartverket_n50_shore"], strict=True):
        if current["member_sha256"] != prior["member_sha256"]:
            raise ValueError("N50 coastline differs from the prior published benchmark.")
    project = water["utm32"]
    if old["inputs"]["study_public_bbox"] != official["BOX"]:
        raise ValueError("Published maritime box changed.")
    rect = transform(project, box(*map(float, official["BOX"].split(","))))
    pol = [transform(project, unary_union(parts)) for _, parts in views]
    sea_polygon = unary_union([geometry for _, geometry in sea])
    scope = rect.intersection(pol[0]).intersection(pol[1]).intersection(sea_polygon)
    area = scope.area / 1e6
    if abs(area - old["scopes"]["N50_water"]["area_km2"]) > 1e-6:
        raise ValueError(f"Published sea area differs at recomputation: {area:.9f}")
    return scope, {"n50": [r for r, _ in sea], "cmr": [r for r, _ in views], "area_km2": area}


def fixed_centers(scope, grid_step_m=STEP):
    half = grid_step_m / 2
    xy_min = np.ceil(np.array(scope.bounds[:2]) / grid_step_m).astype(int)
    xy_max = np.floor(np.array(scope.bounds[2:]) / grid_step_m).astype(int)
    for y in range(xy_min[1], xy_max[1] + 1):
        for x in range(xy_min[0], xy_max[0] + 1):
            east, north = x*grid_step_m, y*grid_step_m
            if scope.covers(Point(east, north)):
                cell = box(east-half, north-half, east+half, north+half)
                yield (east, north, scope.covers(cell), scope.intersection(cell).area)


def orbit_support():
    beam = runpy.run_path(str(BEAM / "study.py"))
    prior = loads(BEAM / "results.json")
    raw = loads(RANGE)
    cal = raw["calculation"]["matched_iw1"]
    production = prior["production_beam"]
    axis = prior["packet_clock"]
    start, stop = (datetime.fromisoformat(axis[k]) for k in ("first", "last"))
    origin = start.replace(minute=0, second=0, microsecond=0)
    sec = lambda t: (t - origin).total_seconds()
    pri = cal["pri_s"]
    count = production["emitted_count"]
    assert start < stop and count == 1409
    assert abs((stop - start).total_seconds() - (count - 1) * pri) <= 20e-6
    pulses = np.arange(count)
    clock = sec(start) + pulses * pri
    times = tuple(origin + timedelta(seconds=float(t)) for t in clock)
    slope = production["rate"]
    angle = slope * (clock - (sec(start) + sec(stop)) / 2)
    geo = beam["annotation"]()
    assert start == geo["burst"]["sensing_first"] and abs(slope - geo["slope"]) < 1e-8
    assert geo["dc"].tolist() == prior["geometry"]["burst_geometry_dc_coefficients_hz"]
    orbit, processor_orbit, proof = beam["absolute_orbit"](geo, origin)
    assert proof["sha256"] == prior["geometry"]["orbit"]["sha256"]
    transmit = clock - cal["header_delay_s"]
    lower = max(cal[k] for k in ("sample0_pdu_metres", "nominal_raw0_on_production_range_m")) + MARGIN_M
    upper = min(cal[k] for k in ("sample0_pdu_metres", "nominal_raw0_on_production_range_m"))
    upper += cal["valid_lag_span"][1] * cal["slant_range_stride_m"] - MARGIN_M
    assert upper > lower
    kernel = beam["make_look_and_yaw"](orbit, cal["header_delay_s"], geo)
    config = SimpleNamespace(beam=beam, prior=prior, start=start, stop=stop, origin=origin, pri=pri,
                             cal=cal, pulses=pulses, clock=clock, times=times, angle=angle, geo=geo,
                             orbit=orbit, processor_orbit=processor_orbit, orbit_proof=proof, kernel=kernel,
                             lobe=production["ranges"]["3"], lower=lower, upper=upper, transmit=transmit)
    return config


def guarded_range(to_ecef, boxrow, support):
    """Both raw range origins and all three heights hold for every retained pulse."""
    emitted = support.emitted
    good = np.ones(len(support.transmit), dtype=bool)
    for height in support.beam["WATER_HEIGHTS"]:
        xyz = np.asarray(to_ecef.transform(*boxrow, height))
        outgoing = np.linalg.norm(xyz - emitted, axis=1)
        t = 2*outgoing/C
        for _ in range(4):
            arrived = support.orbit(support.transmit+t)
            t = (outgoing + np.linalg.norm(xyz-arrived, axis=1))/C
        metres = t*C/2
        assert np.isfinite(metres).all()
        good &= (metres >= support.lower) & (metres <= support.upper)
    return good


def plan(scope, support, grid_step_m=STEP, measured=None):
    choose = runpy.run_path(str(SELECTION))
    inverse = Transformer.from_crs("EPSG:25832", "EPSG:4326", always_xy=True)
    to_ecef = Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True)
    totals = {"wet_centers": 0, "complete_wet_cells": 0, "wet_m2": 0.,
              "beam_centers": 0, "range_and_beam_centers": 0,
              "qualified_complete_wet_cells": 0, "qualified_wet_m2": 0.}
    cells = []
    support.emitted = support.orbit(support.transmit)
    for east,north,wholly,area in fixed_centers(scope, grid_step_m):
        totals["wet_centers"] += 1
        totals["complete_wet_cells"] += int(wholly)
        totals["wet_m2"] += area
        lon,lat = inverse.transform(east,north)
        if measured is None or (east,north) not in measured:
            same = np.broadcast_to([lon,lat], (len(support.pulses),2))
            beam = support.beam["common_axis_support"](support.kernel, same, support.clock, support.angle, support.lobe)
            beam_available = choose["choose_center_window"](support.pulses, beam) is not None
            mask = beam & guarded_range(to_ecef, (lon,lat), support) if beam_available else beam
            if measured is not None:
                measured[east,north] = beam_available,mask
        else:
            beam_available,mask = measured[east,north]
        if not beam_available:
            continue
        totals["beam_centers"] += 1
        contiguous = choose["choose_center_window"](support.pulses, mask)
        if contiguous is None:
            continue
        a,b,low,high = contiguous
        assert mask[a:b+1].sum() == 32
        totals["range_and_beam_centers"] += 1
        totals["qualified_complete_wet_cells"] += int(wholly)
        totals["qualified_wet_m2"] += area
        cells.append(GridRow(f"25832:{east}:{north}",east,north,lon,lat,area,wholly,a,b,low,high,
                             support.times[a:b+1],tuple(map(bool, mask))))
    return tuple(cells),totals,choose


def prepare_sources():
    with ThreadPoolExecutor(2) as work:
        water = work.submit(source_shapes)
        telemetry = work.submit(orbit_support)
        return water.result(),telemetry.result()


def grid_and_receipt(prepared, grid_step_m=STEP, protocol_path=None, measured=None):
    if (not isinstance(grid_step_m, int) or isinstance(grid_step_m,bool)
            or grid_step_m not in (100, STEP)):
        raise ValueError("grid_step_m must be the registered integer 100 or 200")
    (scope, shapes),support = prepared
    cells,totals,choose = plan(scope,support,grid_step_m,measured)
    xyz = [[r.grid_id,r.start_pri,r.stop_pri,r.support_first_pri,r.support_last_pri] for r in cells]
    commitment = sha256(json.dumps(xyz,separators=(",",":")).encode("ascii")).hexdigest()
    common = choose["applied_counts"]([(r.start_pri,r.stop_pri) for r in cells])
    native = loads(PUBLIC / "horten_moss_311802_native_transform" / "receipt.json")
    frame_bytes = native["native_rd"]["matched_iw1"]["science_bytes"] / 32
    estimate = round(common["exact_unique_pri"]*frame_bytes)
    ranges = {short: support.cal[key] for short,key in
              (("pdu","sample0_pdu_metres"), ("ipf","nominal_raw0_on_production_range_m"))}
    context = dict(first_echo_utc=support.start.isoformat(), last_echo_utc=support.stop.isoformat(),
                   orbit_epoch_utc=support.origin, pri_seconds=support.pri,
                   header_delay_seconds=support.cal["header_delay_s"], range_origins_m=ranges,
                   range_sample_spacing_m=support.cal["slant_range_stride_m"],
                   valid_range_lags_inclusive=tuple(support.cal["valid_lag_span"]),
                   nominal_receive_utc=support.times, physical_plan_sha256=commitment,
                   exact_unique_pri=common["exact_unique_pri"], science_byte_cap=CAP,
                   orbit=support.orbit, processor_orbit=support.processor_orbit, chirp_len=support.cal["nominal_chirp_n"],
                   rf_hz=support.geo["frequency"])
    area = {name.removesuffix("_m2")+"_km2": value/1e6 for name,value in totals.items() if name.endswith("_m2")}
    totals = {k:v for k,v in totals.items() if not k.endswith("_m2")}
    protocol = Path(protocol_path) if protocol_path is not None else HERE/"PROTOCOL_ZH.md"
    receipt = dict(grid_counts=totals,area=dict(official_sea_km2=shapes["area_km2"],**area),
                   data=shapes,orbit_receipt=support.orbit_proof,annotation_receipt=support.geo["proof"],
                   first_echo_utc=context["first_echo_utc"],last_echo_utc=context["last_echo_utc"],
                   nominal_pri_count=len(support.pulses),pri_seconds=support.pri,
                   grid_crs="EPSG:25832",grid_spacing_m=grid_step_m,
                   window_counts=common,physical_plan_sha256=commitment,range_origins_m=ranges,range_margin_m=MARGIN_M,
                   estimate_unique_selection_compressed_bytes=estimate,science_byte_cap=CAP,
                   estimated_unique_selection_under_cap=estimate <= CAP,
                   raw_science_bytes_read=0,focused_science_bytes_read=0,ais_bytes_read=0,
                   formal_scored_water_km2=0,protocol_sha256=sha256(protocol.read_bytes()).hexdigest())
    return cells,context,receipt


def apply_to_grid(consumer, *, grid_step_m=STEP, protocol_path=None):
    """Invoke consumer(rows, context) once with the complete geometry-only plan."""
    cells,context,receipt = grid_and_receipt(prepare_sources(),grid_step_m,protocol_path)
    consumer(cells,context)
    return receipt


if __name__ == "__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    options=ap.parse_args()
    result=apply_to_grid(lambda _rows,_context: None)
    body=json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n"
    with options.output.open("x",encoding="utf-8") as handle:
        handle.write(body)
