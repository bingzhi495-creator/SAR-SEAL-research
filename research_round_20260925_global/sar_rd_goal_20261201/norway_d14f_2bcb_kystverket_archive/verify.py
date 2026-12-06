"""Verify anonymous counts and continuity of original geometry scopes."""
from hashlib import sha256
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def read(name):
    raw=(HERE/name).read_bytes()
    return json.loads(raw),sha256(raw).hexdigest()


def check(predicate,problem):
    if not predicate:
        raise ValueError(problem)


m,h=read("receipt.json")
s,sh=read("supplement.json")
p,ph=read("anchor_prelock.json")
prot=sha256((HERE/"PROTOCOL.md").read_bytes()).hexdigest()
check(m["experiment_protocol_sha256"]==p["protocol_sha256"]==prot,"Protocol mismatch")
check(s["main_sha256"]==h and
      s["source_file_sha256"]==sha256((HERE/"supplement.py").read_bytes()).hexdigest(),"Supplement code/receipt mismatch")
check(m["actual_population_denominator_unknown"],"Decisive denominator is missing")
check(all(m["official_API_contract"][k] for k in m["official_API_contract"] if k!="documentation"),
      "Official API transport interpretation differs")
ais=m["bounded_position_checks"]
other=s["zero_speed_inclusive_attempt"]["observations"]
check(s["zero_speed_inclusive_attempt"]["explicit_minSpeed"]==-1,"Speed control differs")
for scene,zones,bbox,count,strict in (("D14F",13,500,28,20),("2BCB",29,1064,68,53)):
    case=ais[scene]
    anniversary=ais[scene+"_same_geometry_2024"]
    test=other[scene]
    anchor=m["separate_anchorage_event_scope"]["visit_response"][scene]
    control=s["anchorage_full_day_control"]["whole_day_comparison"][scene]
    check(case["http"]==anniversary["http"]==test["http"]==200 and case["success"] and anniversary["success"],
          "Failed anonymous route in historical/positive checks")
    check(case["migration_header_present"] and anniversary["migration_header_present"],"No live migration header")
    check(case["returned_records"]==test["returned_records"]==0,"Historical result differs from report")
    check(anniversary["returned_records"]==bbox and anniversary["expanded_exact_UTC_keys"]==count and
          anniversary["raw_acquisition_interval_keys"]==strict,"Temporal control arithmetic differs")
    check(anchor["official_aligned_zones"]==control["official_same_anchorage_count"]==p["candidate_counts"][scene]==zones,
          "Official anchorage geography differs")
    check(anchor["success"] and control["success"] and
          anchor["detail"]["official_records"]==control["record_schema"]["official_records"]==0,
          "Anchorage route or scope differs")
    check(other[scene+"_same_geometry_2024"]["expanded_exact_UTC_keys"]==count,"Speed control changed reported key count")
for year in range(2019,2026):
    response=ais[f"same_West_control_{year}"]
    check(response["http"]==200 and response["returned_records"]=={2024:45,2025:92}.get(year,0),
          "Fixed date-year coverage control differs")
print(json.dumps({"main":h,"anchor_prelock":ph,"supplement":sh},sort_keys=True))
