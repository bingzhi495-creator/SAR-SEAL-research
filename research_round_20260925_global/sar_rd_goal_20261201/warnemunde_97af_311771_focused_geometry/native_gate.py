"""Check exact 97AF receive-window physical support at fixed public civil anchors."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np
import requests
from scipy.interpolate import CubicHermiteSpline

from types import SimpleNamespace

S=SimpleNamespace(**runpy.run_path(str(Path(__file__).resolve().with_name("study.py"))))


def focused_vectors_from_exact_xml(proven):
    """Read only the pinned stored XML; verify identity before parsing."""
    archive=S.PACK["StrictArchive"](S.ARCHIVE,cap=100_000)
    with S.ZipFile(archive) as package:
        member,=[m for m in package.infolist() if m.filename.endswith("/"+proven["vh_annotation_name"])]
        base=S.PACK["N"]["member_start"](archive,member)
    total=member.file_size
    if total!=proven["real_vh_annotation_bytes"]:
        raise ValueError("XML member length differs from verified 5A1C")
    blocks=[(base+offset,min(64_000,total-offset)) for offset in range(0,total,64_000)]
    def chunk(item):
        start,n=item
        last=start+n-1
        target=f"bytes {start}-{last}/{archive.known_bytes}"
        for env in (True,False,True,False):
            try:
                with requests.Session() as session:
                    session.trust_env=env
                    session.auth=lambda q:q
                    with session.get(S.ARCHIVE,headers={"Range":f"bytes={start}-{last}",
                                     "Accept-Encoding":"identity"},stream=True,timeout=(6,10)) as r:
                        if r.status_code==206 and r.headers.get("Content-Range")==target:
                            d=r.raw.read(n)
                            if len(d)==n:
                                return d
            except (requests.RequestException,S.StreamError):
                continue
        raise ValueError("Official focused XML subsection timed out on both transports")
    with ThreadPoolExecutor(6) as pool:
        xml=b"".join(pool.map(chunk,blocks))
    if sha256(xml).hexdigest()!=proven["real_vh_annotation_sha256"]:
        raise ValueError("Original real focused XML differs from its verified public artifact")
    return S.ET.fromstring(xml)


def run(native_receipt):
    source=native_receipt.read_bytes()
    native=json.loads(source)
    original=native["physical_receive_window"]
    geom=(S.HERE/"results.json").read_bytes()
    proven=json.loads(geom)
    previous=proven["exact_focused_and_parent"]
    root=focused_vectors_from_exact_xml(previous)
    verified=previous
    beam=S.production_from_exact_receipt(verified)
    nominal=beam["prior_97af_native_range_not_measured"]
    decoded="decoded" in native
    if decoded:
        verify=native["decoded"]
        rank,pri,swst,spacing,usable=[verify["vh"][f] for f in
                                    ("rank","pri_s","swst_s","native_range_spacing_m","rd_shape")]
        if any(verify["vh"][v]!=verify["vv"][v] for v in ("pri_s","rank","swst_s","rd_shape","native_range_spacing_m")):
            raise ValueError("Actual raw two-channel distance geometry disagrees")
        selected_clock=native["selected_utc_bounds"]
    else:
        if native.get("source","").rsplit("/",1)[-1]!=S.PARENT.removesuffix(".SAFE")+".zip":
            raise ValueError("The real-native preflight belongs to another product")
        fields=original.get("first_header_range_fields",{})
        rank=fields.get("rank",verified["radar"]["downlink_rank"])
        pri=fields.get("pri_code",round(nominal["pri_s"]*S.F_REF))/S.F_REF
        swst=fields.get("swst_code",round(nominal["swst_s_from_previous_burst"]*S.F_REF))/S.F_REF
        spacing=nominal["assumed_range_spacing_m"]
        raw=fields.get("quads")
        usable=(32, 2*raw-3372+1 if raw is not None else 20397)
        origin=S.G["SPAN"]["EPOCH_ANNOTATION"]
        selected_clock=[(origin+timedelta(microseconds=t)).isoformat()
                        for t in native["expected_times_us_since_2000_utc"][::31]]
    fall=beam["lobe_bounds_deg"]
    if original["complete_iw1_pulse_count"]!=beam["expected_sweep_echoes"]:
        raise ValueError("Native physical sweep count differs from exact AUX control")
    first,last=[datetime.fromisoformat(d) for d in original["actual_utc_bounds"]]
    start=original["relative_fixed_first_pri"]
    count=original["complete_iw1_pulse_count"]
    selected=np.arange(start,start+32)
    sweep=S.seconds(first)+np.arange(count)*pri
    if abs(sweep[-1]-S.seconds(last))>2e-5:
        raise ValueError("Actual verified sweep is not representable by its decoded PRI")
    measured=tuple(map(datetime.fromisoformat,selected_clock))
    if max(abs(S.seconds(x)-sweep[y]) for x,y in zip(measured,(start,start+31),strict=True))>2e-5:
        raise ValueError("Fixed 32 PRI clock does not reproduce")
    data=S.GEO["orbit_vectors"](root)
    orbit=CubicHermiteSpline([S.seconds(v[0]) for v in data],[v[2] for v in data],
                              [v[3] for v in data],axis=0,extrapolate=False)
    slope=beam["steering_rate_deg_s"]
    cat=verified["radar"]
    if abs(cat["azimuth_steering_deg_s"]-slope)>1e-8:
        raise ValueError("Exact AUX and annotated antenna represent different settings")
    steering=slope*(sweep-(S.seconds(first)+S.seconds(last))/2)
    model=min(root.findall(".//dcEstimate"),key=lambda n:abs((S.UTC(n.findtext("fineDceAzimuthStartTime"))-first).total_seconds()))
    dc=np.fromstring(model.findtext("geometryDcPolynomial"),sep=" ")
    dcr=float(model.findtext("t0"))
    pdu=rank*pri+swst+S.G["SUPPRESSION"]
    origins={"pdu":pdu*S.C/2,"production_equivalent":(pdu-cat["reference_replica_delay_s"]+6.4576909e-9)*S.C/2}
    wavelength=S.C/cat["carrier_hz"]
    checks={}
    common={key:np.ones(count,dtype=bool) for key in ("range",*fall)}
    def count_for(mask):
        e=np.flatnonzero(np.diff(np.r_[False,mask,False]))
        lengths=e[1::2]-e[::2]
        best=int(np.argmax(lengths)) if len(lengths) else None
        return {"fixed_center_pulses":int(mask[selected].sum()),"all_sweep_supported_pulses":int(mask.sum()),
                "longest_range_and_aperture_run":int(lengths.max(initial=0)),
                "longest_run_echo_offsets_inclusive":([int(e[2*best]),int(e[2*best+1]-1)] if best is not None else None)}
    for label,point in S.ANCHORS.items():
        distance=np.ones(count,dtype=bool)
        lobes={k:np.ones(count,dtype=bool) for k in fall}
        for height in (-25.,0.,25.):
            xyz=np.asarray(S.ECEF.transform(*point,height))
            for delay in (rank*pri,rank*pri+swst):
                tx=sweep-delay
                line=xyz-orbit(tx)
                outward=np.linalg.norm(line,axis=1)
                tt=2*outward/S.C
                for _ in range(4):
                    tt=(outward+np.linalg.norm(xyz-orbit(tx+tt),axis=1))/S.C
                radius=S.C*tt/2
                for r in origins.values():
                    relative=radius-r
                    distance&=(relative>=145*spacing)&(relative<=(usable[1]-1-145)*spacing)
                velocity=orbit(tx,1)
                speed=np.linalg.norm(velocity,axis=1)
                los=np.rad2deg(np.arcsin(np.einsum("ij,ij->i",line,velocity)/(speed*outward)))
                yaw=np.rad2deg(np.arcsin(-np.polynomial.polynomial.polyval(tt-dcr,dc)*wavelength/(2*speed)))
                ang=los-steering-yaw
                for key,(a,b) in fall.items():
                    lobes[key]&=(ang>=a+.05)&(ang<=b-.05)
        common["range"]&=distance
        for db,mask in lobes.items():
            common[db]&=mask&distance
        checks[label]={"range":count_for(distance),"robust_lobe":{k:count_for(v&distance) for k,v in lobes.items()}}
    return {"exact_physical_receive_window_UTC":original["actual_utc_bounds"],
            "fixed_centre_window_UTC":selected_clock,"actual_97AF_parent":previous["verified_level0_science_parent"],
            "actual_97AF_native_receipt_sha256":sha256(source).hexdigest(),"prior_97AF_focused_receipt_sha256":sha256(geom).hexdigest(),
            "range_origin_and_valid_columns_basis":"actual_dual_pol_native_decode" if decoded else
                  "verified_raw_receive_times_with_provisional_same_take_range_geometry",
            "pdu_and_production_range_origins_m":origins,"fixed_public_civil_anchor_support":checks,
            "all_three_anchors_common_support":{k:count_for(v) for k,v in common.items()},
            "scoped_new_science_bytes":0,"AIS_rows_read":0,"formal_independent_scoring_area_km2":0}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("--native",type=Path,default=S.PUBLIC/"warnemunde_97af_native_echo"/"results.json")
    opt=cli.parse_args()
    d=run(opt.native)
    with opt.output.open("x",encoding="utf-8") as f:
        f.write(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+"\n")
    print(json.dumps(d["fixed_public_civil_anchor_support"],sort_keys=True),flush=True)

