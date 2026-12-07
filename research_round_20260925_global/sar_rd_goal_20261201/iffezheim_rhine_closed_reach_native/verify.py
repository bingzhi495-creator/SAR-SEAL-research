"""Check the archived two-scene raw signal result offline."""
from datetime import datetime
import json
from pathlib import Path


records = json.loads(Path(__file__).with_name("native_echo.json").read_text(encoding="utf-8"))
fixed = {"79BF": (0, "IW2", 124672, 662973, 873640, "2024-06-03T17:16:30.209973+00:00", 309993),
         "40DA": (7, "IW1", 122227, 701448, 912115, "2023-11-09T05:43:23.645923+00:00", 4)}
assert records.keys() == fixed.keys()
for name, (group, swath, nonzero, compressed, total, official, offset_microseconds) in fixed.items():
    row = records[name]
    assert (row["group"], row["swath"], row["native_input_nonzero_samples"]) == (group, swath, nonzero)
    assert row["rd_shape"] == [32, 512] and row["contiguous_echo_packets"] == 32
    first, stop = map(datetime.fromisoformat, row["first_last_packet_utc"])
    assert first < stop
    assert round((first - datetime.fromisoformat(official)).total_seconds() * 1e6) == offset_microseconds
    assert sum(chunk["bytes"] for chunk in row["echo_chunks"]) == compressed
    assert row["bounded_input_bytes"] == compressed + row["array_metadata"]["bytes"] + row["header"]["bytes"] == total
    assert max(row["range_fft_relative_error"], row["doppler_fft_relative_error"]) < 6e-16
print("Verified: two 32-pulse native datasets, clock differences, and compressed byte counts.")
