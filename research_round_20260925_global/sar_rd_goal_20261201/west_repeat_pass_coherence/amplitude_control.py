"""Test VV backscatter as a matched control for public spring repeat-pass coherence."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image
import requests
from scipy.optimize import linear_sum_assignment

import probe

ROOT=Path(__file__).resolve().parent
CAP=4<<20
CONTRAST_LIMIT_DB=1.5


def read_amp(tile):
    if re.fullmatch(r"[NS]\d{2}[EW]\d{3}",tile) is None:
        raise ValueError("Expected a public catalogue tile identifier")
    url=f"{probe.URL}/{tile}/{tile}_spring_vv_AMP.tif"
    with requests.get(url,stream=True,timeout=(10,20)) as response:
        if response.status_code==404:
            return None,{"status":404,"bytes":0,"public_source":url}
        response.raise_for_status()
        length=int(response.headers["Content-Length"])
        if not 0<length<=CAP:
            raise ValueError("Public backscatter tile exceeds declared input cap")
        raw=response.raw.read(length+1)
    if len(raw)!=length:
        raise ValueError("Unexpected number of bytes for provider TIFF")
    with Image.open(BytesIO(raw)) as image:
        matrix=np.array(image)
        scale=image.tag_v2.get(33550)
        tie=image.tag_v2.get(33922)
        bits=image.tag_v2.get(258)
    lat=int(tile[1:3])*(1 if tile.startswith("N") else -1)
    lon=int(tile[4:])*(1 if tile[3]=="E" else -1)
    if (matrix.shape!=(1200,1200) or bits!=(16,) or not np.issubdtype(matrix.dtype,np.integer)
        or matrix.min()<0 or matrix.max()>65535 or not np.allclose(scale[:2],[1/1200,1/1200])
        or tie[:5]!=(0.,0.,0.,lon,lat)):
        raise ValueError("Unexpected 3 arcsecond backscatter encoding or georeference")
    return matrix.astype(np.uint16,copy=False),{"status":200,"bytes":length,"public_source":url}


def matched(active,roles,support,band,amplitude,coherence):
    positive=np.flatnonzero(support & (roles=="tp"))
    negative=np.flatnonzero(support & (roles=="explicit_nonship"))
    if not len(positive) or not len(negative):
        return {"pairs":0}
    raw=np.abs(active[positive,None,0]-active[None,negative,0])
    brightness=20*np.log10(amplitude[support,0].astype(float))-83
    db=np.full(len(active),np.nan)
    db[support]=brightness
    difference=np.abs(db[positive,None]-db[None,negative])
    legal=(raw<=probe.MAX_SCORE_GAP)&(difference<=CONTRAST_LIMIT_DB)&(band[positive,None]==band[None,negative])
    cost=np.where(legal,raw/probe.MAX_SCORE_GAP+difference/CONTRAST_LIMIT_DB,1.e6)
    i,j=linear_sum_assignment(cost)
    keep=legal[i,j]
    s,n=positive[i[keep]],negative[j[keep]]
    if not len(s):
        return {"pairs":0}
    a,b=db[n]-db[s],coherence[n].astype(np.int16)-coherence[s]
    return {"pairs":len(s),"amplitude_nonship_higher":int(np.sum(a>0)),
            "median_absolute_amplitude_gap_db":float(np.median(np.abs(a))),
            "coherence_nonship_higher":np.sum(b>0,axis=0).tolist(),
            "coherence_ties":np.sum(b==0,axis=0).tolist(),
            "median_coherence_difference":(np.median(b,axis=0)/100).tolist()}


def extra_comparison(data,project,coh,amp):
    result={}
    bands=probe.shore_bands(project,coh)
    for (day,scope),(calls,origin,active,values) in coh.items():
        coords=amp[day,scope]
        np.testing.assert_array_equal(active,coords[2])
        ref=probe.audit.references(project,data,day,origin)[scope]
        frame=probe.scene_for(calls,ref,origin)
        active_ids=np.flatnonzero(calls[:,0]>=probe.ORIGINAL_HIGH)
        index={item:i for i,item in enumerate(active_ids)}
        coverage=(values>0).all(axis=1)&(coords[3]>0).all(axis=1)
        catalogue=~probe.two_dates(project,frame.positions)[active_ids]
        row={}
        for arm,take in (("raw",np.ones(len(active),bool)),("catalogue",catalogue)):
            roles=np.full(len(active),"",dtype="<U20")
            for _,kind,_,candidate in frame.mark(active[take]):
                roles[index[candidate]]=kind
            admissible=coverage & probe.unique_nonships(frame,ref,index,roles)
            row[arm]=matched(active,roles,admissible,bands[day,scope],coords[3],values)
        result.setdefault(scope,{})[day]=row
    return result


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data",type=Path)
    cli.add_argument("project",type=Path)
    cli.add_argument("--output",type=Path,default=ROOT/"amplitude_control.json")
    args=cli.parse_args()
    with ThreadPoolExecutor(max_workers=2) as pool:
        a=pool.submit(probe.sample,args.data,args.project)
        b=pool.submit(probe.sample,args.data,args.project,reader=read_amp,dtype=np.uint16)
        coh,coh_receipt=a.result()
        amp,amp_receipt=b.result()
    comparison=probe.coverage(args.data,args.project,coh,controls=amp)
    stronger=extra_comparison(args.data,args.project,coh,amp)
    subsets={scope:{day:{arm:{
        "common_inputs":d["coherence_and_amplitude_on_common_pairs"],
        "common_shore":d["coherence_and_amplitude_on_same_shore_pairs"],
        "common_shore_and_amplitude_caliper":stronger[scope][day][arm],
    } for arm,d in ranks.items()} for day,ranks in dates.items()} for scope,dates in comparison.items()}
    result={"parameters":{"period":"2020-03 through 2020-05","amplitude_db_caliper":CONTRAST_LIMIT_DB,
                          "score_caliper":probe.MAX_SCORE_GAP,"same_shore_bins":probe.SHORE_BANDS_M},
            "receipt":{"coherence":coh_receipt,"backscatter":amp_receipt,
                       "coherence_bytes":sum(s["bytes"] for s in coh_receipt.values()),
                       "backscatter_bytes":sum(s["bytes"] for s in amp_receipt.values())},
            "scopes":subsets,"formal_confirmation_scored":False}
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
