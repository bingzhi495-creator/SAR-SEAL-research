"""Check the archived result and its documented limit without network calls."""

from datetime import datetime
from pathlib import Path
import json

from probe import CONTROL, GRD, RAW


def dt(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def dates(product):
    record, = product["matches"]
    return tuple(dt(record["ContentDate"][endpoint]) for endpoint in ("Start", "End"))


def verify():
    receipt = json.loads(Path(__file__).with_name("receipt.json").read_text(encoding="utf-8"))
    sources = receipt["e717_manifest"]["raw_resources"]
    assert RAW + ".SAFE" in sources
    assert CONTROL + ".SAFE" not in sources
    assert GRD in receipt["e717_manifest"]["access"]["request"]
    assert receipt["e717_manifest"]["access"]["bytes_read"] == 24532
    raw_start, raw_end = dates(receipt["a86f_cdse"])
    focus_start, focus_end = dates(receipt["e717_cdse"])
    neighbor_start, neighbor_end = dates(receipt["44a7_cdse"])
    assert raw_start < focus_start < focus_end < raw_end
    assert (min(focus_end, neighbor_end) - max(focus_start, neighbor_start)).total_seconds() == 3.696897
    assert receipt["catalogue_common_utc_s"] == 24.999
    root = receipt["bucket_root"]
    assert root["zarr_count_in_response"] == 145
    assert root["same_date_or_datatake"] == [receipt["44a7_bucket"]["vv"]["directory"]]
    for band in ("vv", "vh"):
        result = receipt["a86f_bucket"][band]
        assert result["listing"]["status"] == 200 and result["entries"] == []
        assert result["array_metadata"]["status"] == 404
    assert receipt["44a7_bucket"]["vv"]["array_type"] == "complex64"
    assert receipt["44a7_bucket"]["vv"]["array_shape"] == [588, 24072]
    assert receipt["44a7_bucket"]["vv"]["array_metadata"]["final_status"] == 200
    gates = receipt["a86f_binary_gate_probes"]
    assert gates["cdse_a86f_safe_contents"]["status"] == 200
    assert all(gates[key]["status"] == 401 for key in
               ("cdse_a86f_value", "cdse_a86f_zip", "cdse_echo_vv", "cdse_echo_vh"))
    assert [hop["status"] for hop in gates["asf_a86f_zip"]] == [307, 302]
    assert gates["asf_a86f_zip"][-1]["location_host"] == "urs.earthdata.nasa.gov"
    assert receipt["waveform_bytes_read"] == 0
    print("Verified exact parent, UTC overlap, RFInject control and anonymous archive gates.")


if __name__ == "__main__":
    verify()