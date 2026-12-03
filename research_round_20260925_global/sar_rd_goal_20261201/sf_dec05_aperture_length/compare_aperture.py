"""Compare registered 64 and 256 pulse looks with identical measured frequency samples."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT/"sf_dec05_rd_detection"))
import replay as core

COUNT = 256
FX_START = 33472
FX_BINS = 2048
INNER = slice(96,160)
OUTPUTS = ("lock.json","results.json")


def extended():
    old = core.read(ROOT/"sf_dec05_rd_detection"/"lock.json")
    source = old["source"]
    rd_reader = core.BoundedMetadata(source["cphd_url"])
    rd_reader.session.trust_env = False
    try:
        meta = core.metadata(rd_reader)
        _,xml,blocks,sign,fmt = meta
        start = source["vectors"][0]-INNER.start
        channel,pvp = core.pvp_array(rd_reader,meta,start,COUNT)
        length = int(channel.findtext("NumSamples"))
        start_hz = pvp["SC0"]+FX_START*pvp["SCSS"]
        last_hz = start_hz+(FX_BINS-1)*pvp["SCSS"]
        if (fmt!="CF8" or rd_reader.etag!=source["source_etag"] or FX_START+FX_BINS>length
                or not (pvp["SIGNAL"]==1).all() or not (np.diff(pvp["TxTime"])>0).all()
                or not (start_hz>=pvp["FX1"]).all() or not (last_hz<=pvp["FX2"]).all()
                or np.ptp(pvp["SCSS"])!=0.):
            raise ValueError("Bound 256-pulse interval cannot cover the same observed frequency support")
        block,size = blocks["SIGNAL"]
        offset = block+int(channel.findtext("SignalArrayByteOffset"))
        positions=offset+((start+np.arange(COUNT,dtype=np.int64))*length+FX_START)*8
        if positions[0]<block or positions[-1]+8*FX_BINS>block+size:
            raise ValueError("An exact waveform span exceeds the registered signal block")
        if [int(positions[INNER][0]),int(positions[INNER][-1])+8*FX_BINS-1]!=source["first_last_exact_bytes"]:
            raise ValueError("Inner 64 samples no longer reproduce the original spans")
        epoch=datetime.fromisoformat(xml.findtext("Global/Timeline/CollectionStart").replace("Z","+00:00"))
        clock=[epoch+timedelta(seconds=float(t)) for t in pvp["TxTime"][INNER][[0,-1]]]
        if [x.isoformat() for x in clock]!=source["tx_utc"]:
            raise ValueError("The nested experiment changed the reference interval")
        separation=abs(float(pvp["TxTime"].mean()-pvp["TxTime"][INNER].mean()))
        if separation>2.e-6:
            raise ValueError("Aperture centers diverge")
        print("Exact 256-pulse envelope admitted, re-reading the registered comparison.",flush=True)
        z=core.read_signal(rd_reader.url,rd_reader.etag,rd_reader.size,positions)
        if z.shape!=(COUNT,FX_BINS) or not np.isfinite(z).all():
            raise ValueError("Incomplete extended waveform")
        if sha256(z[INNER].astype("<c16").tobytes()).hexdigest()!=source["raw_complex_values_sha256"]:
            raise ValueError("The earlier 64-pulse data did not exactly reproduce")
        # SC0 in the estimator refers to the first retained frequency sample.
        pvp["SC0"] = start_hz
        z *= pvp.get("AmpSF",np.ones(COUNT))[:,None]
        summary=dict(cphd_url=rd_reader.url,source_etag=rd_reader.etag,sign=sign,
                     pulses=COUNT,absolute_vector_bounds=[start,start+COUNT-1],first_fx_sample=FX_START,
                     fx_samples_per_vector=FX_BINS,metadata_bytes=rd_reader.total_read,
                     waveform_bytes=z.size*8,nested_original_64_identical=True,center_clock_delta_s=separation,
                     spans_s={"64":float(np.ptp(pvp["TxTime"][INNER])),
                              "256":float(np.ptp(pvp["TxTime"]))}, reference_clock_utc=source["tx_utc"])
        return z,pvp,sign,clock,summary
    finally:
        rd_reader.close()


def compare(target):
    job,stem=core.SCENES[core.CASE]
    with ThreadPoolExecutor(3) as pool:
        radar=pool.submit(core.radar_identity, core.ARCHIVE+f"{job}/{stem}/{stem}")
        shore=pool.submit(core.mapped_water,("california_cusp", core.WATER["california_cusp"]))
        window=pool.submit(extended)
        foot,_,_=radar.result()
        _,water,_,inset=shore.result()
        z,pvp,sign,clock,readback=window.result()
    if inset is None:
        raise ValueError("Official water domain cannot be reproduced")
    xy,wet,xyz,water_area=core.image_scope(foot,inset)
    inputs={"64":(z[INNER],{k:v[INNER] for k,v in pvp.items()}),"256":(z,pvp)}
    independent={n:core.scan(v,q,sign,xy,wet,xyz,None) for n,(v,q) in inputs.items()}
    common=independent["64"][1]["geometry"] & independent["256"][1]["geometry"]
    if not common.any():
        raise ValueError("No common measured search cells")
    previous=core.read(ROOT/"sf_dec05_rd_detection"/"lock.json")
    if independent["64"][2]["geometry"]!=previous["areas_and_alert_counts"]["geometry"]:
        expected = previous["areas_and_alert_counts"]["geometry"]
        observed = independent["64"][2]["geometry"]
        raise ValueError(f"Short-window checks differ, observed {observed}, expected {expected}")
    banks,masks,info,digests={},{},{},{}
    for n,(v,q) in inputs.items():
        if np.array_equal(common,independent[n][1]["geometry"]):
            a,b,s,d=independent[n]
        else:
            a,b,s,d=core.scan(v,q,sign,xy,wet,xyz,None,common=common)
        banks[n],masks[n],info[n]=a,b,dict(scope=s["geometry"],diagnostics=d)
        digests[n]=core.anonymous_bank_digest(a,b,xy)
    receipt=target/"lock.json"
    core.write(receipt,dict(protocol_sha256=sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
                            prior_window_lock_sha256=sha256((ROOT/"sf_dec05_rd_detection"/"lock.json").read_bytes()).hexdigest(),
                            source=readback,shoreline=water,nominal_inset_water_km2=water_area,
                            common_searchable_km2=float(common.sum()*core.GRID**2/1.e6),
                            lock_digests=digests,per_window=info,reference_read_before_lock=False,
                            formal_confirmation_scored=False))
    digest=sha256(receipt.read_bytes()).hexdigest()
    print("Both lengths locked on the shared grid before independent references.",flush=True)
    _,_,ref_foot,_,ref,tracks=core.read_pass(core.CASE)
    if not ref_foot.equals_exact(foot,tolerance=1.e-10):
        raise ValueError("Reference coverage changed")
    scores={n:core.evaluate_reference(tracks,foot,inset,clock,xy,masks[n],banks[n])["geometry"] for n in inputs}
    if digest!=sha256(receipt.read_bytes()).hexdigest():
        raise ValueError("The older receipt changed during evaluation")
    if any(digests[n]!=core.anonymous_bank_digest(banks[n],masks[n],xy) for n in inputs):
        raise ValueError("Locked banks changed during evaluation")
    core.write(target/"results.json",dict(lock_sha256=digest,per_window=scores,ais_receipt=ref,
                                         prior_project_engineering_acceptance_scored=False,
                                         candidate_and_reference_positions_saved=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    if not args.verify and any((HERE/name).exists() for name in OUTPUTS):
        raise FileExistsError("Existing aperture comparison")
    with TemporaryDirectory(prefix="sf_aperture_receipts_",dir=HERE.parent) as work:
        dest=Path(work)
        compare(dest)
        if args.verify:
            exact={}
            for n in OUTPUTS:
                prior=(HERE/n).read_bytes()
                if (dest/n).read_bytes()!=prior:
                    raise ValueError(f"Independent aperture comparison differs for {n}")
                exact[n]=sha256(prior).hexdigest()
            core.write_verification(HERE/"verification.json",dict(byte_exact=exact,formal_confirmation_scored=False))
        else:
            for n in OUTPUTS:
                (dest/n).replace(HERE/n)


if __name__=="__main__":
    main()
