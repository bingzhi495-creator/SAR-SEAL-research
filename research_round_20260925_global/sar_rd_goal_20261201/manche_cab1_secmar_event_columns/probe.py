"""Read small actual RAW windows at published SECMAR event column predictions."""
from collections import defaultdict
import argparse
import json
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "manche_cab1_timestamp_reference" / "probe.py"
API = runpy.run_path(str(PARENT))
RANGE_WIDTH = 64


def points():
    receipt = json.loads((HERE.parent / "manche_cab1_secmar_point_geometry" / "receipt.json").read_bytes())
    groups = defaultdict(list)
    for row in receipt["projected_record_locations"]:
        assert not row["any_sensitivity_intersects_already_read_rc_columns"]
        groups[row["group"]].append(row)
    return groups


def measure(group, rows):
    reader = API["BoundedReader"]()
    url = f'{API["PUBLIC"]}{API["ZARR"]}/burst_{group}/'
    source, status = reader.read(url + "zarr.json", size=210_000)
    packets = API["headers_from_prefix"](source)
    raw, meta_status = reader.read(url + "echo/zarr.json", max_bytes=4096)
    meta = json.loads(raw)
    assert meta["data_type"] == "complex64" and len(packets) == 32
    _, samples = meta["shape"]
    pc, rc = meta["chunk_grid"]["configuration"]["chunk_shape"]
    first = packets[0]
    assert first["samples_per_line"] == samples and pc >= len(packets)
    rate = 4 * 37.53472224e6 * API["RATIOS"][first["range_decimation"]]
    n = round(rate * first["tx_pulse_length"])
    t = np.arange(n) / rate
    chirp = np.exp(2j * np.pi * (first["tx_pulse_start_freq"] * t + .5 * first["tx_ramp_rate"] * t**2)) / np.sqrt(n)
    pulses = np.arange(len(packets))
    taper = np.hanning(len(packets))[:, None]
    tiles = {}
    reports = []

    for entry in rows:
        center = entry["nominal_event_column_at_middle_of_measured_pulses_rounded"]
        start = center - RANGE_WIDTH//2
        end = start + RANGE_WIDTH + n - 1
        first_tile, last_tile = start // rc, (end - 1) // rc
        assert 0 <= start < end <= samples
        assert all(start <= x < start + RANGE_WIDTH for x in entry["point_range_sensitivity_column_bounds"])
        for i in range(first_tile, last_tile + 1):
            if i in tiles:
                continue
            name = url + f"echo/c/0/{i}"
            b, http = reader.read(name, max_bytes=600_000)
            body = API["zstandard"].ZstdDecompressor().decompress(b, max_output_size=8*pc*rc)
            block = np.frombuffer(body, dtype="<c8").reshape(pc, rc)[:len(packets)]
            details = dict(source=name, http=http, bytes=len(b), sha256=API["sha256"](b).hexdigest())
            tiles[i] = block, details
        all_signal = np.hstack([tiles[i][0] for i in range(first_tile,last_tile+1)])
        local = start - first_tile*rc
        signal = all_signal[:, local:local + end-start].astype(np.complex128)
        assert signal.shape[1] == RANGE_WIDTH+n-1 and np.isfinite(signal).all()
        matched = API["fftconvolve"](signal, chirp[::-1].conj()[None,:], axes=1, mode="valid")
        tapered = matched*taper
        rd = np.fft.fftshift(np.fft.fft(tapered, axis=0, norm="ortho"), axes=0)
        assert matched.shape == rd.shape == (32,RANGE_WIDTH)
        cols = (0,RANGE_WIDTH//2,RANGE_WIDTH-1)
        indices = ((0,cols[0]), (11,cols[1]), (31,cols[2]))
        range_error = max(abs(matched[i,j] - np.vdot(chirp, signal[i,j:j+n])) for i,j in indices) / np.max(abs(matched))
        doppler_error = max(abs(rd[i,j] - np.dot(np.exp(-2j*np.pi*(i-16)*pulses/32), tapered[:,j])/np.sqrt(32))
                            for i,j in indices) / np.max(abs(rd))
        assert max(range_error,doppler_error)<2e-12
        reports.append(dict(geometric_center_column=center, range_column_bounds=[start,start+RANGE_WIDTH-1],
            projected_sensitivity_columns=entry["point_range_sensitivity_column_bounds"], input_tile_indices=list(range(first_tile,last_tile+1)),
            shape=list(rd.shape), input_nonzero_samples=int(np.count_nonzero(signal)),
            range_relative_error=float(range_error), doppler_relative_error=float(doppler_error)))
    return dict(group=group, header_status=status, metadata_status=meta_status, sensitive_window_reads=reports,
        unique_science_bytes=sum(info["bytes"] for _,info in tiles.values()), all_bytes=reader.total,
        science_objects=[info for _,info in tiles.values()])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    groups = [measure(i,rows) for i,rows in points().items()]
    result = dict(groups=groups, number_of_native_rd_windows=sum(len(r["sensitive_window_reads"]) for r in groups),
                  science_echo_bytes=sum(r["unique_science_bytes"] for r in groups),
                  independently_confirmed_ship_at_event_locations=0, formally_scorable_water_km2=0)
    b = (json.dumps(result,indent=2,allow_nan=False)+"\n").encode("utf8")
    f = HERE / "receipt.json"
    if args.verify:
        assert f.read_bytes()==b
    else:
        with f.open("xb") as out: out.write(b)


if __name__ == "__main__":
    main()
