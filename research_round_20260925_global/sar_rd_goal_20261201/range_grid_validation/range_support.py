"""Freeze native, fully supported range correlation coordinates before reading AIS."""
import json
import xml.etree.ElementTree as ET

import numpy as np
from shapely.geometry import Point, shape

from acquire import PRIVATE, ROOT, save
from validate_grid import C, GPS_AT_REF, annotation_orbit, fixed_xyz

GEO = ROOT.parent/"public_segment_geometry"/"private"/"matched_bursts.geojson"
REFERENCE_FREQUENCY = 37.53472224e6


def prescription(index, xml, meta=None):
    if meta is None:
        meta = json.loads((PRIVATE/f"packet_{index}.json").read_text())
    p = meta[0]
    invariant = ("pri", "rank", "swst", "tx_pulse_length", "range_decimation", "samples_per_line", "swath_number")
    assert all(all(row[k] == p[k] for k in invariant) for row in meta)
    counts = {9:(5,16), 11:(4,11)}
    mul, div = counts[p["range_decimation"]]
    fs = 4*REFERENCE_FREQUENCY*mul/div
    swath = "IW"+str(p["swath_number"]-9)
    aux = ET.parse(PRIVATE/"aux_ins.xml")
    manifest = (PRIVATE/"grd_manifest.xml").read_text()
    assert "S1A_AUX_INS_V20190228T092500_G20211103T111906" in manifest
    selected, = [v for v in aux.iter("internalCalibrationParams")
                 if v.findtext("swath")==swath and v.findtext("polarisation")=="VH"]
    suppression = float(aux.findtext(".//deltaTSuppr"))
    assert abs(suppression-320/(8*REFERENCE_FREQUENCY))<1e-12
    model_delay = float(selected.findtext("timeDelay"))
    bias = float(selected.findtext("swstBias"))
    replica, = [r for r in xml.findall(".//replicaInformation") if r.findtext("swath")==swath]
    delay = float(replica.findtext("referenceReplica/timeDelay"))
    assert replica.findtext("referenceReplica/chirpSource") == "Nominal"
    dl = [r for r in xml.findall(".//downlinkInformation") if r.findtext("swath")==swath]
    assert all(abs(float(r.findtext("downlinkValues/rangeDecimation/samplingFrequencyAfterDecimation"))-fs)<1e-4 for r in dl)
    assert all(abs(float(r.findtext("downlinkValues/pri"))-p["pri"])<1e-12 and int(r.findtext("downlinkValues/rank"))==p["rank"] for r in dl)
    raw_origin = p["rank"]*p["pri"]+p["swst"]
    # The valid cross-correlation labels a column by the start of its complete causal replica.
    # Keep explicit alternatives because no stationary reflector has verified the absolute native origin.
    origins = dict(physical_nominal=raw_origin+suppression-delay-bias,
                   aux_nominal_delay=raw_origin+suppression-model_delay-bias,
                   suppression_only=raw_origin+suppression, packet_only=raw_origin,
                   opposite_internal_delay=raw_origin+suppression+delay-bias)
    n = p["samples_per_line"]-round(fs*p["tx_pulse_length"])+1
    packet_times = np.array([r["coarse_time"]+r["fine_time"]-GPS_AT_REF for r in meta])
    return dict(index=index, swath=swath, n=n, fs=fs, origins=origins, raw_origin=raw_origin,
                suppression=suppression, reference_delay=delay, aux_model_delay=model_delay, swst_bias=bias,
                times=packet_times[[0, len(meta)//2,-1]])


def geometric_delay(orbit, xyz, packet_time, rank_swst):
    # IPF Eq. (9-71): downlink annotation references the first received sample.
    tx = packet_time-rank_swst
    s_tx = orbit(tx)
    tau = 2*np.linalg.norm(s_tx-xyz)/C
    for _ in range(3):
        tau = (np.linalg.norm(s_tx-xyz)+np.linalg.norm(orbit(tx+tau)-xyz))/C
    return float(tau)


def main():
    xml = ET.parse(sorted(PRIVATE.glob("S1A_IW_GRDH_*.xml"))[0])
    geometry = json.loads(GEO.read_text())["features"]
    orbit = annotation_orbit(xml)
    checks = {}
    for i in (0,1):
        rule = prescription(i,xml)
        raw = rule["origins"]["physical_nominal"]
        poly = shape(geometry[i]["geometry"])
        merge, = [n for n in xml.findall(".//swathMerge") if n.findtext("swath")==rule["swath"]]
        bounds, = merge.findall("swathBoundsList/swathBounds")
        low, high = int(bounds.findtext("firstRangeSample")), int(bounds.findtext("lastRangeSample"))
        eligible = []
        for g in xml.findall(".//geolocationGridPoint"):
            if not low<=int(g.findtext("pixel"))<=high:
                continue
            lon,lat,h = [float(g.findtext(k)) for k in ("longitude","latitude","height")]
            if poly.covers(Point(lon,lat)):
                eligible.append((fixed_xyz(lon,lat,h),float(g.findtext("slantRangeTime"))))
        cols = [(geometric_delay(orbit,x,rule["times"][1],rule["raw_origin"])-raw)*rule["fs"] for x,_ in eligible]
        differences = [(geometric_delay(orbit,x,rule["times"][1],rule["raw_origin"])-delay)*C/2 for x,delay in eligible]
        checks[str(i)] = dict(swath=rule["swath"], valid_native_columns=rule["n"], native_fs_hz=rule["fs"],
            nominal_range_interval_km=[raw*C/2000,(raw+(rule["n"]-1)/rule["fs"])*C/2000],
            origin_scenarios_m={k:C/2*v for k,v in rule["origins"].items()},
            suppression_ns=rule["suppression"]*1e9, swst_bias_ns=rule["swst_bias"]*1e9,
            internal_reference_delay_ns=rule["reference_delay"]*1e9, aux_internal_model_delay_ns=rule["aux_model_delay"]*1e9,
            official_static_ground_points_intersecting_merged_swath_and_burst=len(cols),
            interior_count_at_nominal_range_support=sum(0<=v<rule["n"] for v in cols),
            elapsed_aperture_instant_slant_minus_grd_zero_doppler_range_m=[min(differences),max(differences)] if differences else None)
    save(ROOT/"range_definition.json",checks)


if __name__=="__main__":
    main()
