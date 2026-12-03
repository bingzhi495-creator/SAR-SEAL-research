"""Compare exact SF Dec05 short-window differential delay support to anonymous references."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import json
from pathlib import Path
import sys

import numpy as np
from shapely.geometry import Point

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
for name in ("sf_authoritative_water_pair", "independent_sf_fx64_probe"):
    sys.path.insert(0, str(PUBLIC / name))
from probe import BoundedMetadata, PULSES, FX_BINS, admissible_window
from sample import C, metadata, pvp_array
from water_pair import WATER, WaterMask, mapped_water, read_pass


def eligible(tracks, outline, water, interval):
    start, stop = map(datetime.timestamp, interval)
    middle = (start + stop) / 2
    references = []
    for rows in tracks.values():
        ordered = sorted(rows)
        if len({row[0] for row in ordered}) != len(ordered):
            continue
        codes = {row[3] for row in ordered}
        if len(codes) != 1 or next(iter(codes)) not in (30, 31, 32, 52, *range(60, 90)):
            continue
        roles = []
        candidates = (
            [row for row in ordered if start <= row[0] <= stop and outline.covers(Point(row[1:3]))],
            [row for row in ordered if abs(row[0] - middle) <= 30 and outline.covers(Point(row[1:3]))],
        )
        for group in candidates:
            if group:
                chosen = min(group, key=lambda row: abs(row[0] - middle))
                roles.append((chosen[1:3], chosen[-1] >= 1))
        left = [row for row in ordered if row[0] <= middle]
        right = [row for row in ordered if row[0] > middle]
        if left and right:
            a, b = left[-1], right[0]
            if max(middle - a[0], b[0] - middle) <= 60:
                alpha = (middle - a[0]) / (b[0] - a[0])
                roles.append(((a[1] + alpha * (b[1] - a[1]), a[2] + alpha * (b[2] - a[2])), min(a[-1], b[-1]) >= 1))
        wet = [(xy, speed) for xy, speed in roles if outline.covers(Point(xy)) and water.covers(Point(xy))]
        if wet:
            references.append(wet)
    return references


def ellipsoid(xy):
    lon, lat = np.deg2rad(xy)
    e2 = 0.0066943799901413165
    n = 6378137. / np.sqrt(1 - e2 * np.sin(lat)**2)
    return n * np.asarray([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), (1-e2)*np.sin(lat)])


def exact_pvp(original):
    source = BoundedMetadata(original["official_cphd"])
    source.session.trust_env = False
    try:
        meta = metadata(source)
        _, xml, blocks, sign, _ = meta
        count = int(xml.findtext("Data/Channel/NumVectors"))
        start = count//2 - 128
        channel, pvp = pvp_array(source, meta, start, 256)
        width = int(channel.findtext("NumSamples"))
        index, q, offsets, checks = admissible_window(pvp, start, width, *blocks["SIGNAL"],
                                                      int(channel.findtext("SignalArrayByteOffset")))
        if (index != original["first_vector"] or width != original["raw_samples_per_pulse"]
                or [int(offsets.min()), int(offsets.max()) + FX_BINS*8 - 1] != original["first_last_read_bytes"]):
            raise ValueError("Pulse window must reproduce the previously fetched data exactly")
        if checks["n"] != FX_BINS or checks["n"] != original["n"]:
            raise ValueError("Previously verified common frequency samples disagree")
        date = datetime.fromisoformat(xml.findtext("Global/Timeline/CollectionStart").replace("Z", "+00:00"))
        clocks = [date + timedelta(seconds=float(q["TxTime"][i])) for i in (0, -1)]
        if [item.isoformat() for item in clocks] != original["tx_utc"][::2]:
            raise ValueError("Pulse times must reproduce the waveform receipt")
        delay = np.fft.fftshift(np.fft.fftfreq(checks["n"], np.median(q["SCSS"])))
        delay = delay[(delay >= q["TOA1"].max()) & (delay <= q["TOA2"].min())]
        if len(delay) != original["delay_bins"] or not np.allclose(delay[[0, -1]] * C / 2, original["slant_m"]):
            raise ValueError("The originally observed RD range support did not replay")
        freq = np.mean(q["SC0"] + (FX_BINS - 1) / 2 * q["SCSS"])
        return dict(pvp=q, exact_freq_hz=freq, clocks=clocks, delay=delay, sign=sign, metadata_bytes=source.total_read,
                    antenna_metadata_present=xml.find("Antenna") is not None, object_etag=source.etag)
    finally:
        source.close()


def physical_count(positions, exact):
    q = exact["pvp"]
    tx, rx, srp = (q[field] for field in ("TxPos", "RcvPos", "SRPPos"))
    ref = np.linalg.norm(tx - srp, axis=1) + np.linalg.norm(rx - srp, axis=1)
    delay = exact["delay"]
    guard = delay[1] - delay[0]
    lag = q["TxTime"] - q["TxTime"].mean()
    extent = 0.5 / np.mean(np.diff(q["TxTime"]))
    tested = []
    for roles in positions:
        outcomes = []
        for xy, moving in roles:
            point = ellipsoid(xy)
            path = (np.linalg.norm(tx - point, axis=1) + np.linalg.norm(rx - point, axis=1) - ref)/C
            slope = exact["sign"] * exact["exact_freq_hz"] * float(path @ lag) / float(lag @ lag)
            has_range = bool((path.min() >= delay[0] + guard) and (path.max() <= delay[-1] - guard))
            outcomes.append((has_range, not abs(slope) >= extent, moving))
        tested.append(outcomes)
    return dict(inset_civil=len(tested), nominal_delay_eligible=sum(any(a for a,b,m in roles) for roles in tested),
                nominal_delay_and_unaliased_static_geometric_frequency=sum(any(a and b for a,b,m in roles) for roles in tested),
                nominal_delay_moving_reference=sum(any(a and m for a,b,m in roles) for roles in tested))


def evaluate():
    case = "sf_dec05"
    earlier = json.loads((PUBLIC / "independent_sf_fx64_probe" / "sf_fx64_probe.json").read_text(encoding="utf-8"))
    original = next(row for row in earlier["outcomes"] if row["scene"] == case)
    with ThreadPoolExecutor(3) as pool:
        task = pool.submit(exact_pvp, original)
        ship = pool.submit(read_pass, case)
        shore = pool.submit(mapped_water, ("california_cusp", WATER["california_cusp"]))
        exact = task.result()
        _, _, outline, whole, ais, tracks = ship.result()
        _, water_receipt, _, inset = shore.result()
    water = WaterMask(inset)
    whole_refs = eligible(tracks, outline, water, whole)
    short_refs = eligible(tracks, outline, water, exact["clocks"])
    if len(whole_refs) != 5:
        raise ValueError("Expected exact replication of five complete-aperture inset references")
    if not (ais["window_utc"][0] < (exact["clocks"][0] - timedelta(seconds=120)).isoformat()
            and (exact["clocks"][1] + timedelta(seconds=120)).isoformat() < ais["window_utc"][1]):
        raise ValueError("The short-window reference queries require unavailable time support")
    return dict(case=case, first_vector=original["first_vector"], pulse_count=PULSES, fx_common_bins=FX_BINS,
                range_supported_bins=original["delay_bins"], bounds_differential_slant_m=original["slant_m"],
                exact_window_tx_times_utc=[item.isoformat() for item in exact["clocks"]],
                complete_pass_reference_clock=physical_count(whole_refs, exact),
                short_window_reference_clock=physical_count(short_refs, exact),
                short_window_metadata_bytes=exact["metadata_bytes"], waveform_bytes_replayed_by_existing_pair_identity=1024,
                short_window_signal_reread_bytes=0, static_doppler_is_geometric=True,
                antenna_metadata_present=exact["antenna_metadata_present"], verified_illumination=False,
                source_etag=exact["object_etag"], source_url=original["official_cphd"],
                ais_source=ais, shore_source=water_receipt, detector_scored=False, saved_individual_positions=0)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    out = evaluate()
    with parser.parse_args().output.open("x", encoding="utf-8") as stream:
        json.dump(out, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps(out), flush=True)
