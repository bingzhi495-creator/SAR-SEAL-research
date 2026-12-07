"""Measure a dated, publicly documented Hovden navigation aid as a fixed control."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

from local_love import BUDGET, GEOMETRY, HERE, REFERENCE, covers, model_discrepancy

AID = (14.556833333333334, 68.8185)
HISTORICAL_NOTICE = "https://www.kartverket.no/efs-documents/editions/2016/Efs18-2016.pdf#page=23"
FOLLOWUP_NOTICE = "https://www.kartverket.no/efs-documents/editions/2020/Efs01-2020.pdf#page=44"


def run():
    reference = runpy.run_path(str(REFERENCE / "probe.py"))
    geometry = runpy.run_path(str(GEOMETRY / "measure.py"))
    source = reference["query"]("G1618034231-ASF", "031DC6", "2019-06-10T05:28:56Z",
                               "2019-06-10T05:29:41Z", AID, "G3053869139-ASF")
    orbit, orbit_receipt = geometry["orbit_data"]()
    _, bands, production = geometry["production"]()
    surface, vertical = geometry["site_height"](AID)
    plan = geometry["group_plan"](12, orbit, AID, surface, bands)
    lo, hi = plan["range_window"]
    assert all(covers(x["range"], lo, hi, plan["chirp_n"], 81) for x in plan["positions"].values())
    metadata = [source["raw_receipt"], source["point_query_receipt"], orbit_receipt,
                vertical, *production, *plan["meta"]]
    assert sum(r["bytes"] for r in metadata) + 800_000 * len(plan["roi_chunks"]) <= BUDGET
    result = geometry["native_read"](plan)
    start, stop = [reference["utc"](v) for v in result["selected_packet_UTC_support"]]
    interval = source["matched_polarizations"]["VH"]["catalogue_window_utc"]
    assert reference["utc"](interval["BeginningDateTime"]) <= start <= stop <= reference["utc"](interval["EndingDateTime"])
    return dict(official_notice=HISTORICAL_NOTICE, subsequent_notice=FOLLOWUP_NOTICE,
        historical_public_aid_number="805100", station_source=source, coordinate_wgs84=AID,
        observation=result, nominal_surface_ellipsoid_height_m=surface,
        max_azimuth_error=model_discrepancy(geometry, orbit, plan, AID, surface, bands["IW3"]),
        accounted_bytes=sum(r["bytes"] for r in metadata + result["echo_receipts"]),
        protocol_sha256=sha256((HERE/"HOVDEN_PROTOCOL_ZH.md").read_bytes()).hexdigest(),
        formally_scored_water_km2=0, reflector_identity_confirmed=False)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=HERE / "hovden.json")
    args = p.parse_args()
    result = run()
    args.output.write_bytes((json.dumps(result, sort_keys=True, indent=2, allow_nan=False)+"\n").encode())
