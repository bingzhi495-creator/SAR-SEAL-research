"""Screen bounded 2025 PMEL records and audit uncertainty over published RD exposure."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from hashlib import sha256
import json
from math import ceil, floor, log
from pathlib import Path
import sys

from scipy.stats import beta, chi2
from shapely.geometry import Point, Polygon
from shapely.ops import nearest_points


NOAA = "https://www.ncei.noaa.gov/data/oceans/ncei/ocads/data/0315161/"
BRACKETS = {
    "71AA": ("20250215",54510),
    "0F5E": ("20250215",102796),
    "F3F6": ("20250305",165659),
    "4BEE": ("20250313",121553),
}
CAP = 12000


def as_utc(raw_stamp):
    return datetime.strptime(raw_stamp,"%Y%m%dT%H%M%S")


def load(path):
    body=path.read_bytes()
    return json.loads(body), {"ordinary_receipt":path.name,"sha256":sha256(body).hexdigest()}


def index(cmr_dir):
    result={}
    for path in sorted(cmr_dir.glob("cmr[0-9]*.json")):
        source,piece=load(path)
        for name, data in source.items():
            short=name.rsplit("_",1)[-1]
            if short in BRACKETS:
                result[short]=(name,Polygon(data["points"][0]),piece)
    if set(result)!=set(BRACKETS):
        raise ValueError("Incomplete ordinary RFInspect official catalogue data")
    return result


def parse_position_rows(body):
    result=[]
    for line in body.decode().splitlines()[1:-1]:
        values=line.split(",")
        if len(values)!=21:
            raise ValueError("Unexpected 2025 NOAA PMEL row width")
        stamp=datetime.strptime(values[4]+" "+values[5],"%d%m%Y %H:%M:%S")
        latitude,longitude=map(float,values[6:8])
        if not (-90<=latitude<=90 and -180<=longitude<=180):
            raise ValueError("Invalid PMEL position")
        result.append((stamp,Point(longitude,latitude)))
    return result


def check(noaa_file_header, source, role, leg_header):
    full_name,shape,receipt=source
    start,stop=map(as_utc,full_name.split("_")[-5:-3])
    code,offset=BRACKETS[role]
    url=NOAA+"MLYD"+code+".csv"
    span,read=noaa_file_header.bounded_public_read(url,CAP,start=offset)
    if not read["etag"] or read["etag"]!=leg_header["etag"]:
        raise ValueError("Different versions of the same NOAA release")
    data=parse_position_rows(span)
    if not data[0][0]<start-timedelta(minutes=15)<stop+timedelta(minutes=15)<data[-1][0]:
        raise ValueError("Bounded byte bracket does not cover the complete ±15 minute analysis window.")
    def time_gap(time):
        return max((start-time).total_seconds(),(time-stop).total_seconds(),0)
    counts={}
    for threshold in (0,60,180,300,900):
        samples=[(time,point) for time,point in data if time_gap(time)<=threshold]
        counts[str(threshold)]={"observations":len(samples),"within_nominal_mother":sum(shape.covers(point) for _,point in samples),
          "nearest_nominal_mother_boundary_approx_km":min((noaa_file_header.arc_distance(point,nearest_points(point,shape)[1])
                                                            for _,point in samples),default=None)}
    time,nearest=min(data,key=lambda row:time_gap(row[0]))
    return {"mother":full_name,"mother_ordinary_cmr_cache":receipt,
            "full_RFI_mother_window_seconds":(stop-start).total_seconds(),
            "real_positions_in_byte_slice":len(data),"slices_read":read,
            "nearest_time_sample_gap_to_window_seconds":time_gap(time),
            "nearest_time_sample_distance_to_nominal_mother_approx_km":noaa_file_header.arc_distance(nearest,nearest_points(nearest,shape)[1]),
            "matches_by_symmetric_window_seconds":counts}


def survey(cmr_cache, engine):
    csv_code=sorted(set(value[0] for value in BRACKETS.values()))
    def header(code):
        body,receipt=engine.bounded_public_read(NOAA+"MLYD"+code+".csv",1024,start=0)
        line=body.decode().splitlines()[4]
        if "DATE_UTC__ddmmyyyy" not in line or "LONG_dec_degree" not in line:
            raise ValueError("Unexpected NOAA navigation-column names")
        return code,receipt
    geometry=index(cmr_cache)
    with ThreadPoolExecutor(max_workers=4) as pool:
        heads=dict(pool.map(header,csv_code))
        results=dict(zip(geometry,pool.map(lambda k:check(engine,geometry[k],k,heads[BRACKETS[k][0]]),geometry)))
    return {"source_cruise_directory":NOAA,"number_of_independent_cruise_files":len(heads),"csv_header_receipts":heads,
            "mother_checks":results,"NOAA_bytes_total":sum(r["bytes"] for r in heads.values())+
                                     sum(r["slices_read"]["bytes"] for r in results.values()),
            "raw_waveform_bytes_read":0,"new_true_vessel_in_native_RD":0}


def engineering(public_dir):
    baltic,source_baltic=load(public_dir/"baltic_engineering_exposure_update"/"summary.json")
    west,source_west=load(public_dir/"west_cfar_engineering_bound"/"results.json")
    audit=baltic["evaluation_qualification"]
    if audit["formally_admitted_exposure_km2"] != 0 or west["formal_confirmation_scored"]:
        raise ValueError("Readout assumptions for these published receipts have changed.")
    poland=audit["poland"]["actual_conditional_km2"]
    denmark=audit["denmark_exact_same_mother_conditional_union_km2"]
    naive_sum=audit["g1"]["actual_conditional_km2"]+audit["g4"]["actual_conditional_km2"]
    scale=1000.
    no_event=lambda area: -log(0.05)*scale/area
    full=west["scopes"]["full"]
    default_method=full["methods"]["classical_fusion"]["common_july_lock"]["roles"]
    candidates=sum(full["common_measurable_candidates"].values())
    # Exact binomial one-sided limits for all-success outcomes, shown as test sizing only.
    return {"source_receipts":[source_baltic,source_west],
            "engineering_targets_as_previously_fixed":{"precision":.9,"recall":.8,"false_alarm_per_1000_km2":1.},
            "admitted_formal_area_km2":0,"formal_rate_point_estimate": None,
            "no_event_hypothetical_poisson_upper_per_1000_km2":{
                "44A7_naive_same_mother_sum":no_event(naive_sum),
                "44A7_true_conditional_spatial_union":no_event(denmark),
                "5996_conditional_support":no_event(poland)},
            "same_pass_overlap_km2":naive_sum-denmark,
            "polish_and_danish_rules_poolable":audit["two_mother_products_use_compatible_detectors"],
            "separate_uncertainty_planning_not_threshold_changes":{
                "one_sided_confidence":.95,
                "qualified_area_required_by_verified_false_alarm_count_km2":
                  {str(k):float(chi2.ppf(.95,2*(k+1))/2*scale) for k in range(4)},
                "zero_failure_precision_predictions_at_least":ceil(log(.05)/log(.90)),
                "zero_failure_recall_truth_vessels_at_least":ceil(log(.05)/log(.80)),
                "precision_29_of_29_lower":float(beta.ppf(.05,29,1)),
                "recall_14_of_14_lower":float(beta.ppf(.05,14,1))},
            "historic_west_common_support_roles_example":{
                "area_km2":full["area_km2"],"candidate_rows":candidates,"role_counts":default_method,
                "point_false_alarm_from_explicit_nonship_only_per_1000_km2":
                  default_method["explicit_nonship"]*scale/full["area_km2"],
                "diagnostic_confirmed_nonship_fraction_of_measureable_candidate_rows":
                  default_method["explicit_nonship"]/candidates,
                "floor_budget_false_alarms_at_one_per_1000":floor(full["area_km2"]/scale)}}


def run(cmr_cache, continuation, output):
    sys.path.insert(0,str(continuation/"noaa_0315137_8693_science_clock"))
    import screen_science_gps as engine
    result={"2025_noaa_screen":survey(cmr_cache,engine),
            "false_alarm_audit":engineering(continuation)}
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("ordinary_rfinject_cmr_cache",type=Path)
    cli.add_argument("public_continuation_directory",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    run(args.ordinary_rfinject_cmr_cache,args.public_continuation_directory,args.output)
