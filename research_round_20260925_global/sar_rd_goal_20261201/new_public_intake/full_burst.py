"""Read all measured I/Q of the first typical-length burst with a bracketed civil reference."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
import os

import numpy as np
import zstandard

from catalog import HERE, save
from echo import download


def main():
    archive = json.loads((HERE / "private/footprints.json").read_text())
    product, = [k for k in archive if "20240403t052434" in k]
    # Measured archive order; index was selected from aggregate catalog support before reading echo.
    index = 1
    base = f"{product}/burst_{index}"
    packets = json.loads(download(base + "/zarr.json"))["attributes"]["metadata"]
    desc = json.loads(download(base + "/echo/zarr.json"))
    rows, cols = desc["shape"]
    h, w = desc["chunk_grid"]["configuration"]["chunk_shape"]
    assert len(packets) == rows
    assert desc["data_type"] == "complex64" and desc["codecs"][0]["configuration"]["endian"] == "little"
    assert [x["name"] for x in desc["codecs"]] == ["bytes", "zstd"]
    fields = ["swath_number", "range_decimation", "tx_ramp_rate", "tx_pulse_start_freq", "tx_pulse_length", "pri", "rank", "swst"]
    checks = {field:len({r[field] for r in packets}) for field in fields}
    assert all(n == 1 for n in checks.values())
    assert all(r["sync_marker_valid"] and not r["error_flag"] and r["signal_type_name"] == "echo" for r in packets)
    assert np.all(np.diff([r["pri_count"] for r in packets]) == 1)
    gps = [r["coarse_time"] + r["fine_time"] for r in packets]
    assert max(abs(np.diff(gps) - packets[0]["pri"])) < 1/65536
    keys = [(i, j) for i in range((rows+h-1)//h) for j in range((cols+w-1)//w)]

    def chunk(key):
        i, j = key
        data = download(f"{base}/echo/c/{i}/{j}")
        buf = zstandard.ZstdDecompressor().decompress(data, max_output_size=h*w*8)
        block = np.frombuffer(buf,dtype="<c8").reshape(h,w)
        return block[:min(h,rows-i*h), :min(w,cols-j*w)], len(data)

    final = HERE / "private/iw3_burst1_echo.npy"
    tmp = final.with_suffix(".partial.npy")
    arr = np.lib.format.open_memmap(tmp, mode="w+", dtype="<c8", shape=(rows, cols))
    total = nonzero = 0
    with ThreadPoolExecutor(max_workers=6) as pool:
        for (i, j), (block, length) in zip(keys, pool.map(chunk, keys)):
            if not np.isfinite(block).all():
                raise ValueError("Nonfinite complex sample")
            rh, cw = block.shape
            arr[i*h:i*h+rh, j*w:j*w+cw] = block
            total += length
            nonzero += int(np.count_nonzero(block))
    if nonzero == 0:
        raise ValueError("Empty complex recording")
    arr.flush()
    del arr
    os.replace(tmp, final)
    epoch = datetime(1980, 1, 6, tzinfo=timezone.utc)
    save(HERE/"full_burst.json",dict(product=archive[product]["product"], group=f"burst_{index}", polarization="VH",
         subswath="IW3", input_array="echo", recorded_pulses=rows, fast_time_samples=cols,
         compressed_bytes=total, verified_finite_count=rows*cols, nonzero_count=nonzero, chunks_read=len(keys),
         contiguous_pri_counters=True, constant_packet_fields=list(checks), range_decimation=packets[0]["range_decimation"],
         pri_s=packets[0]["pri"], pulse_start_end_utc=[(epoch+timedelta(seconds=t-18)).isoformat() for t in (gps[0],gps[-1])],
         measurement_scope="Real complete archive burst, selected for feasibility by full focused-burst footprint support. No vessel localization or detector score computed."))


if __name__ == "__main__":
    main()
