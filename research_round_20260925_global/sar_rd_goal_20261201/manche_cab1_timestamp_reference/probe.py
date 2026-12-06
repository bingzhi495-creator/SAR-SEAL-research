"""Check CAB1 native windows and the public access to independent historical records."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import requests
from scipy.signal import fftconvolve
import zstandard

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "independent_anonymous_raw_routes"))
from check_baltic_echo import BoundedReader, PUBLIC, headers_from_prefix, time_utc

CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
RAW = "S1B_IW_RAW__0SDV_20201227T060640_20201227T060713_024884_02F5F6_CAB1"
ZARR = "s1b-iw-raw-s-vh-20201227t060640-20201227t060713-024884-02f5f6.zarr"
BURST_COLLECTION = "C2709161906-ASF"
SAMPLED_GROUPS = (1, 2)
SWATHS = {10: "IW1", 12: "IW3"}
RATIOS = {8: 3 / 7, 9: 5 / 16, 11: 4 / 11}
SOURCES = {
    "statsat_december_record": "https://zenodo.org/api/records/7416118",
    "statsat_december_file_list": "https://zenodo.org/api/records/7416118/files",
    "cerema_2020_density_record": (
        "https://www.data.gouv.fr/api/1/datasets/"
        "trafic-maritime-2020-tous-navires-navires-de-peche-de-passagers-cargos-yachts-et-tankers-1/"
    ),
    "ofb_2024_positions_record": (
        "https://www.data.gouv.fr/api/1/datasets/"
        "trafic-maritime-en-france-metropolitaine-positions-ais-2024-1/"
    ),
    "haropa_catalogue": (
        "https://sig.havre-port.net/server/rest/services/interface_opendata_01/FeatureServer"
    ),
}


def official_read(url, cap, params=None):
    """Read bounded public responses without entering a redirect or login."""
    with requests.get(url, params=params, stream=True, auth=lambda r: r,
                      allow_redirects=False, timeout=(8, 16)) as response:
        blob = response.raw.read(cap + 1, decode_content=True)
        assert len(blob) <= cap
        log = dict(source=response.url, http=response.status_code,
                   bytes=len(blob), sha256=sha256(blob).hexdigest())
        if "CMR-Hits" in response.headers:
            log["cmr_hits"] = int(response.headers["CMR-Hits"])
    return blob, log


def sources():
    query = {"haropa_catalogue": {"f": "pjson"}}
    results = {}
    for name, url in SOURCES.items():
        data, log = official_read(url, 70_000, query.get(name))
        try:
            parsed = json.loads(data)
        except ValueError:
            parsed = {}
        for field in ("files", "resources", "layers", "tables"):
            if field in parsed:
                log[field + "_count"] = len(parsed[field])
        if name == "haropa_catalogue" and "layers" in parsed:
            log["layer_titles"] = [layer["name"] for layer in parsed["layers"]]
        results[name] = log
    return results


def official_lineage():
    raw, raw_log = official_read(CMR, 50_000, {"provider": "ASF", "producer_granule_id": RAW})
    parent, = [r for r in json.loads(raw)["feed"]["entry"] if r["title"] == RAW + "-RAW"]
    assert parent["id"] == "G1988015384-ASF"
    query = {
        "collection_concept_id": BURST_COLLECTION,
        "temporal": "2020-12-27T06:06:40.900Z,2020-12-27T06:06:43.000Z",
        "bounding_box": "-2,47,4,51",
        "page_size": 45,
    }
    focus, focus_log = official_read(CMR, 125_000, query)
    observations = json.loads(focus)["feed"]["entry"]
    assert len(observations) == focus_log["cmr_hits"]
    same_take = []
    for item in observations:
        xml = [link["href"] for link in item["links"]
               if "_024884_02F5F6_" in link["href"] and "/VH/" in link["href"]
               and link["href"].endswith(".xml")]
        if len(xml) == 1:
            same_take.append(dict(id=item["id"], title=item["title"],
                                  start=item["time_start"], end=item["time_end"], source=xml[0]))
    raw_time = [parent["time_start"], parent["time_end"]]
    return raw_time, same_take, dict(raw=raw_log, focus=focus_log)


def measured_window(group):
    reader = BoundedReader()
    prefix = f"{PUBLIC}{ZARR}/burst_{group}/"
    raw, hdr_http = reader.read(prefix + "zarr.json", size=210_000)
    packets = headers_from_prefix(raw)
    first = packets[0]
    meta, meta_http = reader.read(prefix + "echo/zarr.json", max_bytes=4096)
    desc = json.loads(meta)
    assert desc["zarr_format"] == 3 and desc["data_type"] == "complex64"
    assert desc["codecs"][-1]["name"] == "zstd"
    n_rows, n_cols = desc["shape"]
    pulse_chunk, range_chunk = desc["chunk_grid"]["configuration"]["chunk_shape"]
    assert len(packets) <= pulse_chunk and n_rows >= len(packets)
    assert first["samples_per_line"] == n_cols

    rate = 4 * 37.53472224e6 * RATIOS[first["range_decimation"]]
    chirp_n = round(rate * first["tx_pulse_length"])
    range_cells = 512
    width = chirp_n + range_cells - 1
    left_chunk = max(0, (n_cols // range_chunk) // 2 - 1)
    chunks_needed = (width + range_chunk - 1) // range_chunk
    assert 1 <= chunks_needed <= 3 and (left_chunk + chunks_needed) * range_chunk <= n_cols
    pieces = []
    science_receipts = []
    for i in range(left_chunk, left_chunk + chunks_needed):
        source = prefix + f"echo/c/0/{i}"
        compressed, status = reader.read(source, max_bytes=600_000)
        block = zstandard.ZstdDecompressor().decompress(
            compressed, max_output_size=8 * pulse_chunk * range_chunk,
        )
        sample = np.frombuffer(block, dtype="<c8").reshape(pulse_chunk, range_chunk)
        pieces.append(sample[:len(packets)])
        science_receipts.append(dict(source=source, http=status, bytes=len(compressed),
                                     sha256=sha256(compressed).hexdigest()))

    samples = np.hstack(pieces)[:, :width].astype(np.complex128)
    assert np.isfinite(samples).all() and samples.real.any() and samples.imag.any()
    count = len(packets)
    t = np.arange(chirp_n) / rate
    phase = first["tx_pulse_start_freq"] * t + 0.5 * first["tx_ramp_rate"] * t**2
    chirp = np.exp(2j * np.pi * phase) / np.sqrt(chirp_n)
    rc = fftconvolve(samples, chirp[::-1].conj()[None, :], axes=1, mode="valid")
    tapered = rc * np.hanning(count)[:, None]
    rd = np.fft.fftshift(np.fft.fft(tapered, axis=0, norm="ortho"), axes=0)
    check = [(0, 0), (11, 211), (count - 1, range_cells - 1)]
    rc_error = max(abs(rc[i, j] - np.vdot(chirp, samples[i, j:j + chirp_n])) for i, j in check)
    kr = np.arange(count)
    rd_error = max(abs(rd[i, j] - np.dot(
        np.exp(-2j * np.pi * (i - count // 2) * kr / count),
        tapered[:, j],
    ) / np.sqrt(count)) for i, j in check)
    rc_error /= np.max(abs(rc))
    rd_error /= np.max(abs(rd))
    assert max(rc_error, rd_error) < 2e-12

    return dict(
        group=group, swath=SWATHS[first["swath_number"]], native_shape=[n_rows, n_cols],
        first_last_packet_utc=[time_utc(p).isoformat() for p in (packets[0], packets[-1])],
        range_cells=range_cells, contiguous_echo_packets=count, chirp_samples=chirp_n,
        native_input_nonzero_samples=int(np.count_nonzero(samples)),
        doppler_bin_hz=1 / (count * first["pri"]),
        range_fft_relative_error=float(rc_error), doppler_fft_relative_error=float(rd_error),
        rd_shape=list(rd.shape), range_sample_rate_hz=rate,
        bounded_input_bytes=reader.total,
        header=dict(source=prefix + "zarr.json", http=hdr_http,
                    bytes=len(raw), sha256=sha256(raw).hexdigest()),
        array_metadata=dict(source=prefix + "echo/zarr.json", http=meta_http,
                            bytes=len(meta), sha256=sha256(meta).hexdigest()),
        echo_chunks=science_receipts,
    )


def elapsed(start, end):
    return (datetime.fromisoformat(end.replace("Z", "+00:00")).astimezone(timezone.utc) -
            datetime.fromisoformat(start.replace("Z", "+00:00")).astimezone(timezone.utc)).total_seconds()


def main(output):
    with ThreadPoolExecutor(max_workers=4) as pool:
        source_future = pool.submit(sources)
        lineage_future = pool.submit(official_lineage)
        native_futures = [pool.submit(measured_window, group) for group in SAMPLED_GROUPS]
        root_clock, focus, lineage_receipts = lineage_future.result()
        windows = [future.result() for future in native_futures]
        access = source_future.result()
    for row in windows:
        start = row["first_last_packet_utc"][0]
        candidates = [f for f in focus if f"_{row['swath']}_" in f["title"]]
        match = min(candidates, key=lambda f: abs(elapsed(f["start"], start)))
        delta = elapsed(match["start"], start)
        assert abs(delta) < 0.002
        row["catalogue_match"] = match
        row["packet_minus_focused_catalogue_start_s"] = delta
    result = dict(
        raw_parent=RAW, parent_time_utc=root_clock, polarisation="VH",
        official_catalogue_receipts=lineage_receipts,
        same_take_nominal_vh_bursts_in_query=len(focus),
        diagnostic_native_windows=windows,
        independent_reference_access=access,
        same_burst_independent_ship_labels=None,
        same_burst_full_water_reference=False,
        georegistration_of_short_diagnostic_rd_windows=False,
        shape_contract="32 contiguous echo packets by 512 locally matched-filtered range cells",
        science_payload_retained_bytes=0, detector_scoring=False,
    )
    with output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    for row in windows:
        print(row["group"], row["swath"], row["first_last_packet_utc"],
              row["catalogue_match"]["id"], row["rd_shape"], row["bounded_input_bytes"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("output", type=Path)
    main(cli.parse_args().output)



