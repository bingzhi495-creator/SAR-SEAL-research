"""Audit local/world centre conventions and two independent tracks of the range axis."""
import csv
from collections import Counter
from functools import lru_cache
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
from xml.etree import ElementTree as ET
import numpy as np
from pyproj import Geod

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ["SAR_RD_RESEARCH_ROOT"])
DATA=Path(os.environ["SAR_RD_DATA_ROOT"])
OUT=DATA/HERE.name
SOURCE=ROOT/"engineering_local"
sys.path[:0]=[str(ROOT),str(SOURCE)]
from rc_geolocation import ChipGeometry
from upstream_range_rescaler import rescale_range_compressed_data


def save(name, result):
    (HERE/name).write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")


def spread(values):
    return dict(zip(("min","q10","median","q90","max"),map(float,np.quantile(values,[0,.1,.5,.9,1]))))


@lru_cache(maxsize=64)
def annotation(scene,swath):
    return ET.parse(SOURCE/"safe_annotations"/scene/f"IW{swath}.xml")


def main():
    z=np.load(DATA/"native_rd_crop_classification/derived/cohort.npz")
    keys=z["key"].astype(str)
    xml=[ET.parse(ROOT/"intake_local/full_labels/train"/f"DB_OPENSAR_VD_{k}.xml") for k in keys]
    prods=sorted({r.findtext("SARData/SARProduct") for r in xml})
    csvfile=SOURCE/"SLCvalidation.csv"
    args=["rg","--no-heading","--no-filename","-F"]
    for p in prods:
        args.extend(["-e",","+p+","])
    rows=subprocess.run(args+[str(csvfile)],check=True,capture_output=True,encoding="utf8").stdout
    with csvfile.open(encoding="utf-8-sig") as f:
        catalogue={}
        for rec in csv.DictReader(StringIO(f.readline()+rows)):
            key=(rec["SLC_product_identifier"],rec["swath_index"],rec["detect_id"])
            if key in catalogue:
                assert all(catalogue[key][n]==rec[n] for n in ("detect_scene_column","detect_scene_row","detect_lat","detect_lon","is_vessel"))
            catalogue[key]=rec
    events=json.loads((SOURCE/"train_val_event_map.json").read_text())["events_by_product"]
    sizes={str(i["patch"]):i["native_shape"] for i in json.loads((ROOT/"chart_detection/charts_private/train/index_private.json").read_text())}
    geo=Geod(ellps="WGS84")
    out=[]
    boxes=Counter()
    for i,r in enumerate(xml):
        key=keys[i]
        scene=r.findtext("SARData/SARProduct")
        assert scene.split("_")[5][:8]==z["day"][i]
        sw=r.findtext("SARData/SLCSwath")
        ann=annotation(scene,sw)
        get=lambda n: float(ann.findtext(".//"+n))
        obj,=r.findall(".//List_of_ships/Ship")
        c=obj.find("Centroid_Position")
        lat,lon=(float(c.findtext(t)) for t in ("Latitude","Longitude"))
        eid=events[scene][f"{lat:.7f},{lon:.7f}"]["detect_id"]
        rec=catalogue[scene,sw,eid]
        assert round(float(rec["detect_lat"]),7)==round(lat,7) and round(float(rec["detect_lon"]),7)==round(lon,7)
        assert (rec["is_vessel"].lower()=="true")==bool(z["y"][i])
        su=float(c.findtext("Scene_Sample"))-1
        line=float(c.findtext("Scene_Line"))-1
        left, right, other_right, other_left=map(int,r.findtext(".//Corner_Coord/SARData_Sample").split())
        assert [left,right]==[other_left,other_right] and right-left==511
        assert r.findtext(".//Corner_Coord/Scene_Sample").split()==["1","512","512","1"]
        assert 0<=su<=511 and left+su==float(c.findtext("SARData_Sample"))
        source_diff=float(rec["detect_scene_column"])-(left+su)
        edges=np.array([[float(obj.findtext(b+"/"+s) or "nan") for b in ("BoundingBox","BoundingBox_RC_Local","BoundingBox_RC_Global")] for s in ("Left","Right")])
        if np.isfinite(edges).all():
            # The shipped XML has local RC boxes zero based, unlike the reference script.
            assert np.all(edges[:,1]==edges[:,0]-1) and np.all(edges[:,2]==left+edges[:,0]-1)
            boxes["both_rc_local_edges_zero_based_global_edges_agree"]+=1
        else:
            boxes["bounds_not_supplied_centroid_present"]+=1
        g=ChipGeometry.from_metadata(r.getroot(),SOURCE/"safe_annotations",sizes[key])
        assert g.valid(g.pulse(line),su)
        # Geo inverse at the publisher's focused row. This interrogates a separate
        # SAFE grid; the upstream coordinates can themselves derive from this SLC.
        g0=np.array(g.safe_geo(line,su)); g1=np.array(g.safe_geo(line,su+1))
        g2=np.array(g.safe_geo(line+1,su))
        def en(p):
            bearing,_,d=geo.inv(g0[1],g0[0],p[1],p[0])
            return np.array([np.sin(np.deg2rad(bearing)),np.cos(np.deg2rad(bearing))])*d
        delta=np.linalg.solve(np.stack((en(g1),en(g2)),axis=1),en((lat,lon)))
        fs=get("samplingFrequencyAfterDecimation");slc=get("rangeSamplingRate")
        spacing=get("rangePixelSpacing")
        assert abs(299792458/(2*slc)-spacing)<1e-5
        ratio=fs/slc
        first_valid=g.first_valid[g.first_valid>=0][0]
        f0=(left-first_valid)*ratio
        ref=get("txPulseLength")*fs
        unclipped_first=int(np.floor(f0))
        unclipped_last=int(np.floor((right-first_valid)*ratio+ref))
        # SAFE input dimensions are recorded separately per burst in some products.
        # Check all report the same width before using it as the receive-width bound.
        widths={int(n.text) for d in ann.findall(".//inputDimensions") if d.findtext("swath")=="IW"+sw for n in d.findall("numberOfInputSamples")}
        assert len(widths)==1,widths
        width=next(iter(widths))
        a=max(1,unclipped_first); b=min(width,unclipped_last)-int(np.rint(ref))
        assert b>a
        t=(f0+su*ratio-a)*511/(b-a)
        u0=(f0-a)*511/(b-a)
        u511=(f0+511*ratio-a)*511/(b-a)
        out.append((su,t,spacing,299792458/(2*fs)*(b-a)/511,u0,u511-511,delta[0],delta[1],
                    int(a!=unclipped_first),int(min(width,unclipped_last)!=unclipped_last),b-a+1,source_diff,
                    float(rec["detect_scene_row"])-float(c.findtext("SARData_Line"))))
    rows=np.asarray(out)
    fs_checks={}
    for length in sorted(set(rows[:,10].astype(int))):
        # Production interpolator, with analytic off-centre input impulses to confirm
        # increasing direction & endpoint alignment. Known maximum at closest sample.
        places=np.unique([0,length//4,length//2,3*length//4,length-1])
        impulses=np.zeros((len(places),length),dtype="c8")
        impulses[np.arange(len(places)),places]=1
        actual=np.asarray(rescale_range_compressed_data(impulses)).real.argmax(1)
        expected=places*511/(length-1)
        fs_checks[str(length)]=dict(max_peak_rounding_error=float(abs(expected-actual).max()),endpoints_exact=bool(actual[0]==0 and actual[-1]==511))
        assert actual[0]==0 and actual[-1]==511 and np.all(np.diff(actual)>0)
    np.savez(OUT/"axes.npz",key=keys,nominal=rows[:,0],trace=rows[:,1],spacing=rows[:,2],computed_spacing=rows[:,3],
             safe_col_residual=rows[:,6],source_col_residual=rows[:,11],bounds_clipped=rows[:,8]+rows[:,9]>0)
    save("axes.json",dict(chips=len(keys),local_and_global_xml_center_equal=len(keys),upstream_csv_minus_xml_cols=spread(rows[:,11]),upstream_integer_exact=int((rows[:,11]==0).sum()),box_crosscheck=boxes,
        safe_center_valid=len(keys),recorded_raw_slc_rates_and_512_samples=True,
        by_swath={w:{"n":int(sum(z["swath"]==w)),"slc_slant_spacing_m":spread(v[:,2]),
            "reconstructed_native_spacing_m":spread(v[:,3]),"left_end_reconstructed_minus_nominal_cols":spread(v[:,4]),
            "right_end_reconstructed_minus_nominal_cols":spread(v[:,5]),"reference_reconstructed_minus_nominal_cols":spread(v[:,1]-v[:,0]),
            "receive_window_cropped_lower_upper":[int(v[:,8].sum()),int(v[:,9].sum())],
            "actual_reference_in_reconstructed_extent":int(((v[:,1]>=0)&(v[:,1]<=511)).sum()),
            "safe_inverse_abs_slc_col_difference":spread(abs(v[:,6]))} for w in sorted(set(z["swath"].tolist())) for v in [rows[z["swath"]==w]]},
        event_keyed_source_column_differences_by_day={d:dict(n=len(v),exact=int((v==0).sum()),within_half=int((abs(v)<=.5).sum()),within8=int((abs(v)<=8).sum()),within24=int((abs(v)<=24).sum()),spread=spread(v)) for d in sorted(set(z["day"].tolist())) for v in [rows[z["day"]==d,11]]},
        reconstructed_and_safe_agreement=dict(uncropped_both_edges=int(((rows[:,8]+rows[:,9])==0).sum()),
            geometric_col_residual_within_half=int((abs(rows[:,6])<=.5).sum()),
            geometric_col_residual_within_8=int((abs(rows[:,6])<=8).sum()),
            geometric_col_residual_within_24=int((abs(rows[:,6])<=24).sum()),
            source_direct_and_projected_center_within_half=int(((abs(rows[:,6])<=.5)&(abs(rows[:,11])<=.5)).sum()),
            source_and_safe_and_trace_all_within_half_without_clipping=int(((abs(rows[:,6])<=.5)&(abs(rows[:,11])<=.5)&(abs(rows[:,1]-rows[:,0])<=.5)&(rows[:,8]+rows[:,9]==0)).sum())),
        original_sinc_impulse_test_by_reconstructed_width=fs_checks))


if __name__=="__main__":
    main()
