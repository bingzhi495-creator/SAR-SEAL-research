"""Replay the geometric support from new headers, precise orbit and ocean, without waveform."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

import measure_iw2 as m


def rebuild(result, optional_ocean, grid_destination):
    s, g = m.src, m.geo
    with ThreadPoolExecutor(3) as executor:
        orbit_job = executor.submit(s.orbit)
        packet_job = executor.submit(s.read, m.BASE + "zarr.json?iw2_prefix=1550000", 1_550_000, prefix=1_550_000)
        polygon, _, footprint_receipt = m.footprint()
        ocean, ocean_receipt = g.load_ocean(optional_ocean, polygon.bounds)
        orbit, orbit_receipt = orbit_job.result()
        packet, packet_receipt = packet_job.result()

    start, last = result["window"]["row_range"]
    packets = s.packets(packet, last)
    selected = packets[start:last]
    header = selected[0]
    production = result["production"]
    fs = production["fs"]
    times = np.array([q["coarse_time"] - s.GPS_AT_EPOCH + q["fine_time"] for q in selected])
    if [s.iso(times[0]), s.iso(times[-1])] != result["window"]["first_last_utc"]:
        raise ValueError("Waveform-free read changed packet clock")
    dr = g.C / (2*fs)
    number_of_bins = header["samples_per_line"] - round(header["tx_pulse_length"]*fs) + 1
    if number_of_bins != result["window"]["processing"]["rd_shape"][1]:
        raise ValueError("Independently computed causal correlation width changed")
    delta = production["suppression_s"] - production["source_replica_s"] - production["swst_bias_s"]
    origin = header["rank"] * header["pri"] + header["swst"]
    first = packets[0]["coarse_time"] - s.GPS_AT_EPOCH + packets[0]["fine_time"]
    window = {
        "time": times, "tx_time": times-header["rank"]*header["pri"], "alternate_tx_time": times-origin,
        "nominal_r0": g.C*(origin+delta)/2, "r0": g.C*origin/2,
        "range_axis": (dr, (number_of_bins-2)*dr),
        "center_timing": first+(1548-1)*header["pri"]/2,
    }
    settings = {"orbit":orbit,"sweep":production["sweep_deg_s"]}
    angle_limits = {int(k):v for k,v in production["antenna_db_angle_degrees"].items()}
    replay = {}
    coarse = None
    for scale in (500, 250):
        observations, row = g.support(g.grid(polygon, ocean, scale), scale, window, settings, angle_limits)
        if row != result["support"][str(scale)]:
            raise ValueError("Repeated support differs")
        for row_key in ("range_robust","beam3_+0.00","beam6_+0.00","beam6_all_offsets"):
            z = np.asarray(sorted(observations[row_key]), dtype=float)*scale
            if len(z):
                lo, hi = z.min(axis=0), z.max(axis=0)+scale
                bounds = [*map(float,g.inverse(*lo)), *map(float,g.inverse(*hi))]
                print(scale, row_key, len(z), bounds)
        if scale == 500:
            coarse = observations["beam6_all_offsets"]
        else:
            descendants = {(2*x+i, 2*y+j) for x,y in coarse for i in (0,1) for j in (0,1)}
            if len(descendants) != 4*len(coarse) or not descendants <= observations["beam6_all_offsets"]:
                raise ValueError("An intact coarse water cell did not contain four intact fine cells")
        replay[str(scale)] = row["cells"]
    if grid_destination is not None:
        centers = [[500*int(x)+250, 500*int(y)+250] for x,y in sorted(coarse)]
        out = {"epsg": 6933, "cell_size_m": 500, "centers_6933": centers}
        grid_destination.write_text(json.dumps(out,indent=2)+chr(10),encoding="utf8")
    g.light_time_test()
    return dict(
        exact_support_count_replay=True, support_counts=replay,
        reread_without_waveforms=True, actual_waveform_bytes=0,
        receipts=[orbit_receipt,packet_receipt,footprint_receipt,ocean_receipt],
        light_time_closed_form_passed=True,
        all_coarse_common_cells_have_four_common_children=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("verification", type=Path)
    parser.add_argument("--ocean", type=Path)
    parser.add_argument("--grid-control", type=Path)
    args = parser.parse_args()
    output = rebuild(json.loads(args.result.read_bytes()), args.ocean, args.grid_control)
    args.verification.write_text(json.dumps(output,indent=2,allow_nan=False)+chr(10),encoding="utf8")


if __name__ == "__main__":
    main()
