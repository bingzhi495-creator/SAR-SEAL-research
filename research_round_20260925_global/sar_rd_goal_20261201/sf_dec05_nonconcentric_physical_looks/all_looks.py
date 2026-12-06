"""Check all previously locked SF PVP-only look masks without opening new waveforms."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import json
from pathlib import Path
import runpy

import numpy as np


HERE=Path(__file__).resolve().parent
s=runpy.run_path(str(HERE/"study.py"))
core=s["core"]


def verify_all():
    body=(HERE/"geometry_lock.json").read_bytes()
    locked=json.loads(body)
    jobs=locked["look_reports"]
    job,stem=core.SCENES[core.CASE]
    link=core.ARCHIVE+f"{job}/{stem}/{stem}"
    with ThreadPoolExecutor(max_workers=3) as pool:
        a=pool.submit(core.radar_identity,link)
        w=pool.submit(core.mapped_water,("california_cusp",core.WATER["california_cusp"]))
        b=pool.submit(core.load_beam)
        foot,_,radar=a.result()
        _,shore,_,inset=w.result()
        template=b.result()
    if (radar["cphd"]!=s["OLD"]["cphd_url"] or inset is None or
        shore.get("geometry_response_sha256")!=s["DATA"]["shoreline"]["geometry_response_sha256"]):
        raise ValueError("Official fixed reference-free geography changed")
    xy,wet,xyz,_=core.image_scope(foot,inset)
    src=s["Bounded"](s["OLD"]["cphd_url"])
    src.session.trust_env=False
    masks={}; clocks={}
    try:
        meta=core.metadata(src)
        _,xml,_,sign,_=meta
        channel,=xml.findall("Data/Channel")
        epoch=datetime.fromisoformat(xml.findtext("Global/Timeline/CollectionStart").replace("Z","+00:00"))
        for role,old in jobs.items():
            f=float(role)
            p,beam,_,raw_sha=s["pvp_beam"](src,meta,template,channel,old["first"])
            m=s["locus"](p,sign,xyz,wet,beam)
            if raw_sha!=old["bound_true_pvp_sha256"] or s["sha"](m[1].tobytes())!=old["mask_sha256"]:
                raise ValueError("Exact prior physical-only window planning support differs")
            clocks[f]=tuple(epoch+timedelta(seconds=float(t)) for t in p["TxTime"][[0,-1]])

            masks[f]=dict(zip(("geometry","model_3db","model_6db"),m,strict=True))
            print("Exact original PVP and primary grid digest",f,flush=True)
        upper_cells=int(np.logical_or.reduce([m["model_3db"] for m in masks.values()]).sum())
        before=s["save"]("all_looks_prelock.json",dict(original_geometry_receipt_sha256=s["sha"](body),
                  official_scope_protocol_sha256=s["sha"]((HERE/"ALL_LOOKS_SCOPE.md").read_bytes()),
                  implementation_sha256=s["sha"](Path(__file__).read_bytes()),
                  all_original_metadata_masks_replayed=True,primary_upper_union_cells=upper_cells,
                  bytes_observed_pvp_or_header=src.total_read,
                  newly_requested_cphd_signal_bytes=0,references_used_before_replay_lock=False))
    finally:
        src.close()
    _,_,official,_,receipt,tracks=core.read_pass(core.CASE)
    if not official.equals_exact(foot,tolerance=1e-10):
        raise ValueError("Same captured reference scope changed")
    ref=s["compare_refs"](tracks,foot,inset,xy,masks,clocks)
    s["save"]("all_looks_reference.json",dict(metadata_only_reference_prelock_sha256=before,
             original_geographic_closed=True,
             public_reference_scope=receipt,**ref))
    print(ref["unique_same_supported_aperture"],flush=True)


if __name__=="__main__":
    verify_all()
