"""Evaluate held-out coast registration with two shared zero-Doppler grids."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
from itertools import product
from pathlib import Path

import cv2
import numpy as np

import orbit_control_check as geo


FIRST_ROW_ORIGIN_STEP_PX = 50
HELDOUT = {
    "000347": ("test", 1),
    "000337": ("test", 0),
    "000351": ("train", 1),
    "000362": ("train", 2),
    "000365": ("test", 3),
    "000390": ("train", 5),
}
CALIBRATION = {
    "000333": [8515,384],
    "000336": [9475,1105],
    "000330": [6453,960],
    "000332": [6657,1105],
    "000346": [6261,1311],
}
PUBLIC_SLC_PREFIX = "S1A_IW_SLC__1SDV_20210326T095453_20210326T095520_037168_046065_BA1E"
OLD_AFFINE = {
    "000333": [8515,384],
    "000336": [9475,1105],
}


def cohort_geom():
    """Read author sample offsets once and prohibit calibration at any test chip."""
    from xml.etree import ElementTree
    import re
    camp={}
    for chip,(split,expected_tile_row) in HELDOUT.items():
        uri=f"{geo.AUTHOR}/annotations/RotatableBox/{split}/{chip}.xml"
        body,receipt=geo.fetch(uri,12_000)
        path=ElementTree.fromstring(body).findtext("filename")
        label=re.fullmatch(re.escape(PUBLIC_SLC_PREFIX)+r"_Cal_deb_mat_ML_RGB_(\d+)_(\d+)_(\d+)_(\d+)",path)
        if not label:
            raise ValueError("Author does not publish the expected same-scene annotation key")
        row,col,x,y=map(int,label.groups())
        if row!=expected_tile_row:
            raise ValueError("Experimental row holdout disagrees with author's suffix")
        camp[chip]={"split":split,"coarse_row":row,
                    "xy":[1703*col+x,1311*row+y],"source_receipt":receipt}
    if set(camp)&set(CALIBRATION):
        raise ValueError("Calibration and test samples overlap")
    return camp


def local_old_prediction(old,xy):
    result=[]
    for row in old["estimates"]:
        if row["case"]!="south":
            continue
        sx,sy=row["nominal_xy_scales_m_per_author_pixel"]
        skew_x,skew_y=row["local_orientation_skew_ratios"]
        local=np.array([[sx,-skew_x*sy],[skew_y*sx,sy]])
        guess=np.array(row["centre_lon_lat"])+local@(np.array(xy)-OLD_AFFINE[row["chip"]])/geo.LON_LAT_M
        result.append((f'{row["chip"]}/{row["band"]}',guess.tolist()))
    return dict(result)


def improved_model(orbit, old, discovery):
    rows=[]
    for code,xy in CALIBRATION.items():
        if code in OLD_AFFINE:
            points=[item["centre_lon_lat"] for item in old["estimates"] if item["case"]=="south" and item["chip"]==code]
        else:
            found=discovery["validation_candidates"][code]
            points=[found[key]["centre"] for key in ("vv","vh")]
        rows.append((xy,np.mean(points,axis=0)))
    # 50-pixel offset is inferred from the discovery residual at the first row change.
    # Integer step here is fixed for all new windows, with no per-chip offsets.
    xy=np.array([point for point,_ in rows],dtype="float64")
    obs=np.array([geo.radar_geometry(orbit,ll) for _,ll in rows])
    xy[xy[:,1]>=1311,1]-=FIRST_ROW_ORIGIN_STEP_PX
    p=lambda z:np.column_stack((np.ones(len(z)),z))
    b_r=np.linalg.lstsq(p(xy[:,0]),obs[:,0],rcond=None)[0]
    b_t=np.linalg.lstsq(p(xy[:,1]),obs[:,1],rcond=None)[0]
    def lift(pixel):
        x,y=pixel
        y-=FIRST_ROW_ORIGIN_STEP_PX*(y>=1311)
        radar=np.array([b_r@[1,x],b_t@[1,y]])
        return geo.physical_geolocation(orbit,radar,rows[0][1])
    params={"slant_range_m_per_pixel":b_r[1],"azimuth_seconds_per_pixel":b_t[1],
            "coarse_first_row_azimuth_step_px":-FIRST_ROW_ORIGIN_STEP_PX}
    return lift,params


def matrix_for(lift,xy):
    pixel=np.array(xy)
    return np.array([(lift(pixel+d)-lift(pixel-d))*geo.LON_LAT_M/2 for d in np.eye(2)]).T


def run(previous,discovery_file,output):
    cv2.setNumThreads(1)
    old=json.loads(previous.read_text(encoding="utf-8"))
    discovery=json.loads(discovery_file.read_text(encoding="utf-8"))
    orbit,receipt=geo.state_vectors()
    cases=cohort_geom()
    for key,value in cases.items():
        geo.COHORT[key]=(value["split"],value["xy"])
    basic,_,_=geo.predictions(orbit,geo.controls(previous))
    lift,params=improved_model(orbit,old,discovery)
    requests={}
    entries={}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for key,data in cases.items():
            xy=data["xy"]
            prediction=lift(xy)
            image=pool.submit(geo.chip_data,key)
            requests[key]={band:pool.submit(geo.rtc_data,prediction,band) for band in ("vv","vh")}
            if key in ("000347","000365"):
                # Same capture and polarization, separated from predicted coast by ~50 km.
                wrong=prediction+[-0.48,0.16]
                requests[key].update({f"wrong_{band}":pool.submit(geo.rtc_data,wrong,band) for band in ("vv","vh")})
            entries[key]=xy,prediction,image
        trials={}
        for key,windows in requests.items():
            xy,prediction,image=entries[key]
            chip=image.result()
            output_receipts=[]
            results={}
            for role,future in windows.items():
                reference=future.result()
                spacing=(reference[2][2:]-reference[2][:2])*geo.LON_LAT_M/geo.SIDE
                result=geo.regional_correlation(chip,chip[1],reference,matrix_for(lift,xy)/spacing[:,None],role.removeprefix("wrong_"))
                results[role]=result
                output_receipts.append(reference[-1])
            primary=[results[band] for band in ("vv","vh")]
            if all(primary):
                points=np.array([p["centre"] for p in primary])
                reference=np.mean(points,axis=0)
                residual=lambda guess:float(np.linalg.norm((reference-guess)*geo.LON_LAT_M))
                quality=min(p["held_ncc"] for p in primary)
                spread=float(np.linalg.norm((points[1]-points[0])*geo.LON_LAT_M))
                accepted=quality>0.45 and spread<=50
                results={"held_out":results,"pass_both_polarization_and_centre_check":accepted,
                         "dual_polarization_minimum_holdout_ncc":quality,
                         "dual_polarization_centre_spread_m":spread,
                         "two_control_unadjusted_orbit_error_m":residual(basic(xy)),
                         "step_adjusted_orbit_error_m":residual(prediction),
                         "old_local_affine_error_m":{name:residual(coord) for name,coord in local_old_prediction(old,xy).items()}}
            trials[key]=results | {"rtc_receipts":output_receipts,"chip_receipts":chip[-1],
                                   "coarse_row":cases[key]["coarse_row"],
                                   "author_upper_left_xy":xy}
            print(key,{k:v for k,v in trials[key].items() if k not in ("held_out","rtc_receipts","chip_receipts")},flush=True)
    response={"calibration_chip_ids":list(CALIBRATION),"common_physical_model":params,"orbit_read_receipt":receipt,
              "heldout_acceptance":{"both_polarizations_min_ncc_strictly_greater_than":0.45,
                                    "maximum_cross_polarization_centre_spread_m":50},
              "heldout_chip_count":len(cases),"holdout_results":trials,
              "full_native_RD_score_status":"not_run","raw_waveform_bytes_read":0}
    output.write_text(json.dumps(response,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("previous_masked_tiepoints",type=Path)
    cli.add_argument("initial_orbit_discovery_receipt",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    run(args.previous_masked_tiepoints,args.initial_orbit_discovery_receipt,args.output)
