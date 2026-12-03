"""Verify predeclared charted sites and shared water in two independent focused SAR dates."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from xml.etree import ElementTree

import numpy as np
import requests


HERE=Path(__file__).resolve().parent
PREVIOUS=HERE.parent/"borneo_3aed_grd_fixed_crosscheck"
sys.path.insert(0,str(PREVIOUS))
import grd

BUCKET="https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2024/8/"
PRODUCTS={
    "2024-08-01":"1/IW/DV/S1A_IW_GRDH_1SDV_20240801T220557_20240801T220626_055025_06B429_247F",
    "2024-08-25":"25/IW/DV/S1A_IW_GRDH_1SDV_20240825T220557_20240825T220626_055375_06C0EC_46B2",
}
CAP=8_000_000
POL=grd.POLARIZATIONS


def manifest(date):
    url=BUCKET+PRODUCTS[date]+"/manifest.safe"
    body,_=grd.prior.mpc.download(url,40000)
    tree=grd.prior.mpc.parse_xml(body)
    names={row.get("role"):row.get("name").rsplit("/",1)[-1].removesuffix(".SAFE")
           for row in tree.findall(".//resource") if row.get("role") in ("Level-0 Product","AUX_CAL","AUX_INS")}
    raw=names["Level-0 Product"]
    rel=sorted(set(int(p.text) for p in tree.findall(".//relativeOrbitNumber")))
    direction=sorted(set(p.text for p in tree.findall(".//pass")))
    polarizations=sorted(set(p.text for p in tree.findall(".//transmitterReceiverPolarisation")))
    if len(direction)!=1 or direction[0] not in ("ASCENDING","DESCENDING") or rel!=[3] or polarizations!=["VH","VV"]:
        raise ValueError("Manifest geometry and polarisation differ from the fixed standard")
    if not re.fullmatch(r"S1A_IW_RAW__0SDV_\d{8}T\d{6}_\d{8}T\d{6}_\d{6}_[0-9A-F]{6}_[0-9A-F]{4}",raw):
        raise ValueError("Exact input Level-0 identity could not be verified")
    pt=raw.split("_")
    matches={}
    for pol in POL:
        name=f"s1a-iw-raw-s-{pol}-{pt[-5].lower()}-{pt[-4].lower()}-{pt[-3]}-{pt[-2].lower()}.zarr"
        target=f"https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/{name}/zarr.json"
        with requests.Session() as session:
            session.auth=lambda q:q
            with session.get(target,headers={"Range":"bytes=0-255","Accept-Encoding":"identity"},stream=True,timeout=(6,15)) as response:
                matches[pol]={"public_url":target,"http_status":response.status_code,
                              "content_range":response.headers.get("Content-Range")}
    return {"url":url,"bytes":len(body),"sha256":sha256(body).hexdigest(),"production_inputs":names,
            "relative_orbits":rel,"pass_direction":direction[0],"polarizations":polarizations,
            "direct_exact_rf_inject_routes":matches}


def plan(rasters, projections, centers):
    plans={key:[[grd.patch(raster,projections[key],point) for point in site] for site in centers]
           for key,raster in rasters.items()}
    counts={name:[] for name in PRODUCTS}
    selected={key:set() for key in rasters}
    eligible={}
    for i,site in enumerate(centers):
        for date in PRODUCTS:
            if all(plans[date,p][i][0] is not None for p in POL):
                counts[date].append(i)
        if not all(matrix[i][0] is not None for matrix in plans.values()):
            continue
        good=[j for j in range(1,len(site)) if all(matrix[i][j] is not None for matrix in plans.values())]
        if len(good)<grd.MIN_CONTROLS:
            continue
        eligible[i]=good
        for name,raster in rasters.items():
            for j in [0,*good]:
                region=plans[name][i][j]
                selected[name].update(map(int,raster.blocks(region[0],region[1])))
    return plans,eligible,selected,{s:len(v) for s,v in counts.items()}


def eval_matched(rasters,plans,eligible):
    valid={}
    for i,assigned in eligible.items():
        powers={key:{j:grd.score_patch(r,plans[key][i][j]) for j in [0,*assigned]} for key,r in rasters.items()}
        valid_controls=[j for j in assigned if all(v[j] is not None for v in powers.values())]
        if not all(v[0] is not None for v in powers.values()) or len(valid_controls)<grd.MIN_CONTROLS:
            continue
        metrics={}
        for key,result in powers.items():
            val,loc=result[0]
            comparisons=np.array([result[j][0] for j in valid_controls])
            metrics[key]=(val,val-float(np.median(comparisons)),val-float(np.max(comparisons)),loc,
                          comparisons>val)
        valid[i]=(len(valid_controls),metrics)
    by_date={}
    for d in PRODUCTS:
        by_date[d]={p:grd.stats([metrics[d,p][:3] for _,metrics in valid.values()]) for p in POL}
    dates=list(PRODUCTS)
    stability={}
    for p in POL:
        by_site=[(m[dates[0],p],m[dates[1],p]) for _,m in valid.values()]
        stability[p]={
            "chart_peak_beats_water_median_both_dates":int(sum(a[1]>0 and b[1]>0 for a,b in by_site)),
            "chart_peak_beats_all_paired_water_both_dates":int(sum(a[2]>0 and b[2]>0 for a,b in by_site)),
            "water_pair_members_beating_chart_peak_both_dates_nominal_only":int(sum((a[4]&b[4]).sum() for a,b in by_site)),
            "center_peak_drift_m_min_median_max":grd.summary([float(np.linalg.norm(a[3]-b[3])) for a,b in by_site]),
            "contrast_change_later_minus_earlier_db_min_median_max":grd.summary([b[1]-a[1] for a,b in by_site]),
        }
    return {"dates":by_date,"persistence":stability,"fully_matched_site_count":len(valid),
            "identical_cross_date_control_count":sum(n for n,_ in valid.values()),
            "sites_with_peak_above_all_controls_in_all_dates_and_pols":
                int(sum(all(t[2]>0 for t in m.values()) for _,m in valid.values()))}


def run(ocean_path):
    points,chart=grd.prior.controls.chart()
    ocean_bytes=ocean_path.read_bytes()
    if sha256(ocean_bytes).hexdigest()!=grd.prior.controls.source.OCEAN_SHA256:
        raise ValueError("Ocean geometry disagrees with the published fixed-date replay")
    ocean=json.loads(ocean_bytes)
    centers=grd.search_centres(points,ocean)
    with ThreadPoolExecutor(6) as ex:
        manifests={d:ex.submit(manifest,d) for d in PRODUCTS}
        tasks={(d,p):ex.submit(grd.Raster,BUCKET+prod+f"/measurement/iw-{p}.tiff")
               for d,prod in PRODUCTS.items() for p in POL}
        manifests={d:t.result() for d,t in manifests.items()}
        rasters={k:t.result() for k,t in tasks.items()}
    if len(set(v["pass_direction"] for v in manifests.values()))!=1:
        raise ValueError("Dates do not share an orbit direction")
    sea=grd.water_shape(ocean,np.vstack([r.ties[:,3:5] for r in rasters.values()]))
    projections={k:grd.geolocation(raster,sea) for k,raster in rasters.items()}
    plans,eligible,selected,dates=plan(rasters,projections,centers)
    cost=sum(sum(rasters[k].lengths[i] for i in blocks) for k,blocks in selected.items())
    if not 0<cost<=CAP:
        raise ValueError(f"Bounded, jointly eligible imagery plan failed (body cost {cost})")
    locks={f"{d}_{p}":r.receipt(selected[(d,p)]) | {"projection_check":projections[d,p][2]}
           for (d,p),r in rasters.items()}
    lock={"date_pass_metadata":manifests,"clean_date_count":len(PRODUCTS),"official_chart":chart,
          "assets":locks,"intensity_tile_bytes":cost,"intensity_cap_bytes":CAP,
          "initial_geographically_fixed_facilities":len(points),
          "facilities_with_joint_date_and_polarisation_geometry":len(eligible),
          "shared_water_controls_locked":sum(map(len,eligible.values())),
          "sites_with_both_channels_each_date_before_intensity":dates,"ocean_source_sha256":sha256(ocean_bytes).hexdigest(),
          "protocol_sha256":sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
          "source_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),
          "reused_geolocation_raster_helper_sha256":sha256((PREVIOUS/"grd.py").read_bytes()).hexdigest(),
          "before_intensity_read":True}
    lock_path=HERE/"LOCK.json"
    grd.write(lock_path,lock)
    print("Before intensity lock",grd.digest(lock_path.read_bytes()),cost,dates,len(eligible),sum(map(len,eligible.values())),flush=True)
    with ThreadPoolExecutor(4) as ex:
        jobs=[ex.submit(rasters[k].decode,i) for k,blocks in selected.items() for i in sorted(blocks)]
        for t in jobs:
            t.result()
    result={"pre_intensity_lock_sha256":grd.digest(lock_path.read_bytes()),"real_intensity_bytes":cost,
            "tile_sha256_by_date_and_channel":{f"{d}_{p}":[r.hashes[i] for i in sorted(r.hashes)] for (d,p),r in rasters.items()},
            "focused_metrics":eval_matched(rasters,plans,eligible),"raw_raster_tiles_or_coordinates_saved":False,
            "independent_field_state_verified":False,"formal_detector_scores_present":False}
    grd.write(HERE/"receipt.json",result)
    print(json.dumps(result["focused_metrics"],ensure_ascii=False,allow_nan=False),flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]))
