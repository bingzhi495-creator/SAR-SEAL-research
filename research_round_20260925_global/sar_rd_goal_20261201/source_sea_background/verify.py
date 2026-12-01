"""Independently resample archived VH windows and verify geographic/split/score bookkeeping."""
from io import BytesIO
from pathlib import Path
import argparse
import numpy as np
from scipy.ndimage import map_coordinates
import tifffile
import torch

from background import GEOD,reference_locations
from source_audit import native_inverse
from experiment import HERE,LOCAL,ROOT,BASE,MODES,SETTINGS,COMBOS,SEEDS,fit,relative,readjson,receipt
from search import write_json


def independent_power(folder, ll):
    rc,res=native_inverse(folder/"vh.xml",ll)
    assert res<1e-6
    rc=np.rint(rc).astype(int)
    outputs=[]
    with tifffile.TiffFile(BytesIO((folder/"tiff_head.bin").read_bytes())) as t:
        p=t.pages[0];h,w=p.tilelength,p.tilewidth;columns=(p.shape[1]+w-1)//w
        for row,col in rc:
            ty,tx=row//h,col//w;tid=ty*columns+tx
            compressed=(folder/(str(tid)+".deflate")).read_bytes()
            amp=p.decode(compressed,tid)[0][0,:,:,0].astype(float)
            power=amp**2
            mat=np.empty((3,3))
            for i,oy in enumerate([-12,0,12]):
                for j,ox in enumerate([-12,0,12]):
                    sub=[]
                    for signy in (-3,3):
                        for signx in (-3,3):
                            base=(np.arange(4)-1.5)
                            yy,xx=np.meshgrid(row%h+oy+signy+base,col%w+ox+signx+base,indexing="ij")
                            sub.append(np.mean(map_coordinates(power,[yy,xx],order=1,prefilter=False)))
                    mat[i,j]=np.mean(sub)
            outputs.append(mat)
    return np.asarray(outputs)


def run(cache):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    roster=sorted(readjson(ROOT/"external_focused_objects/admission.json"),key=lambda r:(r["date"],r["slc"]))
    refpos=reference_locations({r["slc"] for r in roster})
    with np.load(LOCAL/"weak.npz",allow_pickle=False) as w:
        weak,geo,scenes,wh=w["power"],w["ll"],w["scene"],w["held"]
    # Brute-force all 4,381 reference coordinates on the ellipsoid for every weak window.
    mind=float("inf")
    for lon,lat in geo:
        ds=GEOD.inv(np.full(len(refpos),lon),np.full(len(refpos),lat),*refpos.T)[2]
        mind=min(mind,float(min(ds)))
    assert mind>=1200
    error=0.;number=0
    for i,r in enumerate(roster):
        ix=np.flatnonzero(scenes==i)[[0,-1]]
        independent=independent_power(cache/r["grd_measured"],geo[ix])
        error=max(error,float(np.max(abs(independent-weak[ix])/independent)))
        number+=len(ix)
    assert error<1e-6
    with np.load(BASE/"private/coarse_source.npz",allow_pickle=False) as d:
        x,y,g,h=relative(d["power"]),d["y"],d["scene"],d["held"]
    source=readjson(HERE/"source.json")
    for mode in MODES:
        for seed in SEEDS:
            net,log=fit(x[~h],y[~h],g[~h],relative(weak[~wh]),scenes[~wh],seed,mode)
            assert log==source["models"][mode]["seeds"][str(seed)]
            assert receipt(net)==log["final_parameters_sha256"]
            state=torch.load(LOCAL/f"{mode}_{seed}.pt",weights_only=True,map_location="cpu")
            assert all(torch.equal(v,state[k]) for k,v in net.state_dict().items())
        v=source["models"][mode]["calibration"]
        assert v["selected"]["explicit_nonships"]/v["explicit_nonship"]<=.05
        assert v["selected"]["weak_background"]/v["weak_background"]<=.05
    output=readjson(HERE/"results.json")
    checks=0
    for c in COMBOS:
        for s in SETTINGS:
            v=output["results"][c][s]
            for tol in (120,240):
                o=v[str(tol)]
                assert o["matched"]+o["missed"]==34 and o["matched"]+o["unassociated"]==v["alarms"]
                assert sum(o["matches_by_burst"].values())==o["matched"]
                checks+=1
    write_json(HERE/"verification.json",dict(independently_resampled_windows=number,
        independent_measured_powers=number*9,max_relative_power_difference=error,
        brute_force_ellipsoid_pairs=len(geo)*len(refpos),nearest_known_reference_m=mind,
        training_replays_exact=6, source_calibration_caps_rechecked=True, target_count_conservations=checks))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache",type=Path)
    run(parser.parse_args().cache)
