"""Verify the AIS/reference and archived RAW access receipts without individual positions."""
from hashlib import sha256
import json
from pathlib import Path


HERE=Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE/name).read_bytes())


def run():
    catalogue,actual=load("catalogue.json"),load("actual_ais.json")
    assert catalogue["ordinary_rf_inject_parents"]==145
    assert all(x["nominal_spatial_intersections"]==0 for x in catalogue["ordinary_rf_inject_reference_screen"].values())
    assert {k:v["distinct_iw_acquisitions"] for k,v in catalogue["official_asf_catalogue"].items()}=={
        "brest":6,"piraeus":4,"rotterdam":6}
    assert len(catalogue["asf_anonymous_probe"])==5
    assert all(v["scientific_bytes"]==0 and not v["archive_header"] for v in catalogue["asf_anonymous_probe"])
    cdse=catalogue["cdse_anonymous_probe"]
    assert len(cdse)==2
    assert all(x["online"] and x["anonymous_archive_access"]["status"]==401
               and x["anonymous_archive_access"]["scientific_bytes"]==0 for x in cdse)
    assert all(x["data_resources"]==0 and x["catalogue_archived"] for x in catalogue["ofb_cerema"].values())
    metadata=load("piraeus_field_metadata.json")
    assert metadata["independent_deflated_readme_crc_verified"] and not metadata["raw_readme_persisted"]
    assert metadata["timestamp"]=="UNIX milliseconds, denominator 1000" and metadata["horizontal_datum"]=="WGS84"
    assert actual["complete_member"] and actual["checked_crc"] and not actual["individual_positions_saved"]
    assert actual["compressed_ais_science_bytes"]==145136747
    assert actual["compressed_ais_science_bytes"] < actual["received_ais_bytes"] <= 160*(1<<20)
    ids={x["id"]:x["product"] for x in catalogue["official_asf_catalogue"]["piraeus"]["iw_slices"]}
    summary={}
    for id,x in actual["scenes"].items():
        assert x["product"]==ids[id]
        assert x["distinct_during"]<=x["distinct_in_60_s"]<=x["reports_60"]
        assert x["distinct_both_sides_30_s"]<=x["distinct_both_sides_60_s"]<=x["distinct_in_60_s"]
        assert x["distinct_during"]<=x["reports_during"]<=x["reports_60"]
        summary[id]={k:x[k] for k in ("distinct_in_60_s","distinct_during","distinct_both_sides_30_s","distinct_both_sides_60_s")}
    assert actual["formal_scored_area_km2"]==catalogue["assessed_formal_scored_area_km2"]==0
    return dict(verified=True,extent="December 2019 author ais member",selected_scenes=summary,
                no_ais_or_sar_samples_written=True,report_sha256=sha256((HERE/"actual_ais.json").read_bytes()).hexdigest(),
                catalogue_sha256=sha256((HERE/"catalogue.json").read_bytes()).hexdigest(),formal_scoring_area_km2=0)


if __name__=="__main__":
    print(json.dumps(run(),indent=2,sort_keys=True))
