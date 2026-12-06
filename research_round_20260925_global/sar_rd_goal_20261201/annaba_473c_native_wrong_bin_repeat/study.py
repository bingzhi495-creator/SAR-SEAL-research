"""Check held neighboring non-overlapping Annaba pulses with a central peak fixed."""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "annaba_473c_native_aperture_control"
AP = runpy.run_path(str(PREVIOUS/"study.py"))
RAW = AP["RAW"]
FILES = ("lock.json","results.json")
BLOCKS = ((32,96),(96,160),(160,224))
CENTERS = (0,-8,8)
NAMES = ("native_band","minus_eight","plus_eight")


def contrast(power):
    fixed, controls=power[:,:2],power[:,2:]
    delta=10*np.log10(fixed/np.median(controls,axis=1,keepdims=True))
    win=fixed>controls.max(axis=1,keepdims=True)
    return {"target_minus_water_median_dB":np.round(delta,4).tolist(),
            "target_beats_water_max":win.all(axis=0).astype(int).tolist(),
            "per_read_target_beats_water_max":win.astype(int).tolist()}


def compare_peak(cube):
    segments,sites,nrange,nfreq=cube.shape
    if segments!=3 or sites!=11 or (nrange,nfreq)!=(17,9) or np.min(cube)<=0:
        raise ValueError("Expected three nonempty passes over the same two target and nine control windows")
    seed=cube[1].reshape(sites,-1).argmax(axis=1)
    r,f=np.unravel_index(seed,(nrange,nfreq))
    site=np.arange(sites)
    result={"central_seed":contrast(cube[1,site,r,f][None,:])}
    held=cube[[0,2]]
    result["held_exact"]=contrast(held[:,site,r,f])
    rr,ff=np.meshgrid(np.arange(nrange),np.arange(nfreq),indexing="ij")
    scope=(abs(rr-r[:,None,None])<=2)&(abs(ff-f[:,None,None])<=2)
    score=np.where(scope[None,...],held,0.).reshape(2,sites,-1)
    peak=score.argmax(axis=-1)
    r_near,f_near=np.unravel_index(peak,(nrange,nfreq))
    result["held_neighborhood"]=contrast(score.max(axis=-1))
    result["nearby_offset_grid_for_two_fixed_sites"]={
         "central_range_lags":(r[:2]-8).tolist(),
         "central_frequency_quarter_bins":(f[:2]-4).tolist(),
         "held_range_minus_central_lags":(r_near[:,:2]-r[:2]).tolist(),
         "held_frequency_minus_central_quarter_bins":(f_near[:,:2]-f[:2]).tolist(),
    }
    return result


def verify_receipts(fresh,prior):
    if fresh!=prior:
        raise ValueError("Independent public echo receipts changed")


def run(destination):
    parent_execution=AP["prepare"]
    lock, design=parent_execution()
    prior=AP["read"](PREVIOUS/"lock.json")
    for field in ("native_packet_receipt","window_starts","num_objects","lengths","raw_group"):
        if json.loads(json.dumps(lock[field]))!=prior[field]:
            raise ValueError("Parent window support differs: "+field)
    lock.update(protocol_sha256=RAW["digest"](HERE/"PROTOCOL_ZH.md"),
                code_sha256=RAW["digest"](Path(__file__)),
                aperture_lock_sha256=RAW["digest"](PREVIOUS/"lock.json"),
                aperture_results_sha256=RAW["digest"](PREVIOUS/"results.json"),
                sample_segments_half_open=BLOCKS, local_frequency_centers_original_bins=CENTERS)
    ahead=RAW["save"](destination,"lock.json",lock)
    print("Locked three disjoint intervals at each previous center",flush=True)
    resources,receipts,qa=AP["acquire"](design)
    base=AP["read"](PREVIOUS/"results.json")
    verify_receipts(receipts,base["source_echo_receipts"])
    fine=base["by_length"]["64"]["fine"]["full_coherent"]
    half_offsets=np.arange(-4,5)/4
    freq=(np.array(CENTERS)[:,None]+half_offsets).ravel()
    data=[]
    for w,phase in resources:
        blocks=[AP["spectral_power"](w[...,a:b,:],phase[...,a:b,:],freq)[0] for a,b in BLOCKS]
        data.append(np.asarray(blocks).reshape(3,2,11,17,len(CENTERS),9))
    source_bands=("local_max","west_doppler_control","east_doppler_control")
    predictions={}
    for i,name in enumerate(NAMES):
        for clk in range(2):
            original=np.asarray([x[1,clk,:,:,i,:].max(axis=(-1,-2)) for x in data])
            cached=fine[source_bands[i]][clk]
            rerun=RAW["contrast"](original)
            np.testing.assert_allclose(cached["target_minus_water_median_dB"],
                                       rerun["target_minus_water_median_dB"],rtol=0,atol=.00011)
            if cached["target_beats_water_max"]!=rerun["target_beats_water_max"]:
                raise ValueError("The original fine central peak did not reproduce")
        predictions[name]=[[compare_peak(entry[:,clock,:,:,i,:]) for entry in data] for clock in range(2)]
    outcome={"lock_sha256":ahead,"same_native_receipts_verified":True,"central_peak_reproduced":True,
             "public_echo_objects":len(receipts),"public_echo_bytes":sum(x["bytes"] for x in receipts),
             "range_qa":qa,"by_frequency_band_and_clock":predictions,"formal_confirmation_scored":False}
    RAW["save"](destination,"results.json",outcome)
    print("All prior central readouts reconstructed, held segments written",flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    opts=parser.parse_args()
    if opts.verify:
        with TemporaryDirectory(prefix="verify_wrong_bin_",dir=HERE) as work:
            target=Path(work)
            run(target)
            assert all((target/f).read_bytes()==(HERE/f).read_bytes() for f in FILES)
        RAW["save"](HERE,"verification.json",{"byte_exact":{f:RAW["digest"](HERE/f) for f in FILES}})
    else:
        run(HERE)
