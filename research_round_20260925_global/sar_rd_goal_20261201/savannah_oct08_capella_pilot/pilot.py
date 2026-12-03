"""Measure the already admitted independent Capella Savannah 2024-10-08 window."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib, json
from pathlib import Path
import sys
from threading import Event, Lock, local
import time

import numpy as np
import requests
from scipy.ndimage import binary_erosion
from scipy.spatial.distance import cdist
import shapely
from urllib3.exceptions import ProtocolError, ReadTimeoutError

HERE=Path(__file__).resolve().parent
PUBLIC=HERE.parent
sys.path[:0]=[str(PUBLIC/"adjacent_maritime_admission")]
import capella_intake as capella
from intake import C, PULSES, domain_geometry, ring_sum
from lock import alerts, calculate, phases, score_grid, spectrum_at, view_readout
sys.path.insert(0,str(PUBLIC/"newark_feb15_band_pilot"))
from score import motion, point_xy, match_count, extract_reference

BINS=4096
ARMS=("true","opposite","shift16")
DAY="2024-10-08"

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write(path, data):
    with path.open("x",encoding="utf-8") as file:
        json.dump(data,file,allow_nan=False,indent=2,sort_keys=True)
        file.write("\n")

def decode_ci4(body):
    components=np.frombuffer(body,dtype=">i2").astype("f8").reshape(-1,2)
    return components[:,0]+1j*components[:,1]

def subband(cfg, offsets, total, etag):
    limit = 70
    begin = time.monotonic()
    deadline = begin + limit
    lane = local()
    stop = Event()
    guard = Lock()
    failures = []
    bytes_per = BINS * 4
    assert len(offsets) == PULSES and all(b - a >= bytes_per for a, b in zip(offsets, offsets[1:]))
    tally = {
        "requests_issued": 0, "valid_complete_ranges": 0,
        "bytes_verified": 0, "received_unique_body_bytes": 0,
        "rows_with_resumed_requests": 0,
        "phase_window_offsets_sha256": hashlib.sha256(np.asarray(offsets, dtype="<i8").tobytes()).hexdigest(),
        "tolerance": "at most 2 requests per preset row, any resume begins immediately after last received byte",
        "signal_budget_ceiling": PULSES * bytes_per,
        "overall_deadline_seconds": limit,
    }

    def request(first):
        body = bytearray()
        last = first + bytes_per - 1
        try:
            if not hasattr(lane, "session"):
                lane.session = requests.Session()
                lane.session.trust_env = False
            for attempt in range(2):
                remaining = deadline - time.monotonic()
                if stop.is_set() or remaining < 1:
                    raise TimeoutError("Overall phase transfer cutoff")
                start = first + len(body)
                headers = {"Range": f"bytes={start}-{last}", "Accept-Encoding": "identity", "If-Match": etag}
                with guard:
                    tally["requests_issued"] += 1
                    if attempt == 1:
                        tally["rows_with_resumed_requests"] += 1
                try:
                    with lane.session.get(cfg["public_cphd"], headers=headers, stream=True,
                                          timeout=(min(4, remaining), min(7, remaining)),
                                          allow_redirects=False) as response:
                        if (response.status_code != 206
                            or response.headers.get("Content-Range") != f"bytes {start}-{last}/{total}"
                            or response.headers.get("Content-Length") != str(last - start + 1)
                            or response.headers.get("ETag") != etag):
                            raise ValueError(f"Range identity check failed (HTTP {response.status_code})")
                        while len(body) < bytes_per:
                            if stop.is_set() or time.monotonic() >= deadline:
                                raise TimeoutError("Overall phase transfer cutoff")
                            part = response.raw.read(min(4096, bytes_per - len(body)), decode_content=False)
                            if not part:
                                break
                            body.extend(part)
                            with guard:
                                tally["received_unique_body_bytes"] += len(part)
                    if len(body) == bytes_per:
                        with guard:
                            tally["valid_complete_ranges"] += 1
                            tally["bytes_verified"] += len(body)
                        return decode_ci4(body)
                except (requests.ConnectionError, requests.Timeout, OSError, ProtocolError, ReadTimeoutError) as error:
                    if attempt == 1 or stop.is_set():
                        raise error
            raise ValueError("Range remained truncated after bounded resumes")
        except Exception as error:
            with guard:
                if not failures:
                    failures.append(type(error).__name__)
                stop.set()
            raise

    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            signal = np.stack(list(pool.map(request, offsets)))
    except (requests.RequestException, OSError, ValueError, ProtocolError, ReadTimeoutError, AttributeError) as error:
        tally["elapsed_seconds"] = round(time.monotonic() - begin, 3)
        write(HERE/"terminal.json", dict(**tally, status="no complete signal window",
              terminal_reason=failures[0] if failures else type(error).__name__, formal_confirmation_scored=False))
        return None
    tally["elapsed_seconds"] = round(time.monotonic() - begin, 3)
    assert tally["bytes_verified"] == tally["received_unique_body_bytes"] == PULSES * bytes_per
    return signal, tally


def proposal():
    admission=PUBLIC/"adjacent_maritime_admission/capella_receipt.json"
    case=next(values for values in json.loads(admission.read_bytes())["cases"]
              if DAY in values["pvp_utc"][0] and values["port"]=="Savannah")
    return admission,case


def rank(scratch):
    admission,prior=proposal()
    with ThreadPoolExecutor(max_workers=1) as executor:
        coast=executor.submit(capella.water,prior["port"])
        (source,outline,_,_),inputs=capella.assess(prior["port"],prior["stem"],coast,staged_input=True)
    keys=("etag","pvp_utc","public_cphd","format","central_vector_first","central_bins",
          "modeled_water_centers","modeled_water_area_km2","modeled_max_hann_fwhm_m")
    for key in keys:
        if source[key]!=prior[key]:
            raise ValueError(f"Confirmed admission differs at {key}")
    assert source["format"]=="CI4" and source["central_bins"]==BINS
    write(HERE/"metadata.json",dict(validated_against_admission_sha256=digest(admission),
          checked_keys=keys,clock=source["pvp_utc"],etag=source["etag"],
          modeled_water_centers=source["modeled_water_centers"],object_bytes=inputs["object_bytes"],
          waveform_source=source["public_cphd"],gec_stac=source["gec_stac"],
          waveform_interval_count=len(inputs["offsets"]),signal_ceiling_bytes=1048576))
    print("Independent metadata seal verified; starting 64 fixed ranges",flush=True)
    incoming=subband(source,inputs["offsets"].tolist(),inputs["object_bytes"],source["etag"])
    if incoming is None:
        print("Signal range stage failed without complete science window",flush=True)
        return
    z,tally=incoming
    if not (np.isfinite(z).all() and z.real.any() and z.imag.any()):
        write(HERE/"terminal.json",dict(**tally,status="decoded CI4 not usable"))
        return
    p=inputs["pulses"]
    z*=p.get("AmpSF",np.ones(PULSES))[:,None]
    power=calculate(inputs["sign"],z,p)
    grid=inputs["xyz"]
    wet=inputs["wet"]
    freq,tau=phases(grid[wet],p,power["centered_carrier_hz"],inputs["sign"])
    df=power["doppler_hz"]
    dr=2*power["relative_range_m"]/C
    vals=np.stack([spectrum_at(image,f,tau,df,dr) for image,f in
                  ((power["power"],freq),(power["power"],-freq),(np.roll(power["power"],-16,axis=0),freq))])
    check=np.linspace(0,len(tau)-1,57,dtype=int)
    truth=view_readout(grid[wet][check],np.zeros((1,3)),p["TxTime"].mean(),p,power,inputs["sign"])[0]
    np.testing.assert_allclose(vals[0,check],truth,equal_nan=True,rtol=2e-6,atol=1e-8)
    valid=wet.copy()
    valid[wet]&=np.all(np.isfinite(vals)&(vals>0),axis=0)
    neighbors=ring_sum(valid.astype("i4"))
    core=inputs["planned_core"] & valid & (neighbors>=36) & binary_erosion(inputs["active"])
    views={}
    for arm,values in zip(ARMS,vals,strict=True):
        plane=np.full(valid.shape,np.nan,"f4")
        plane[wet]=values
        views[arm]=score_grid(plane,valid,core,neighbors)
    core &= np.logical_and.reduce([np.isfinite(m) for m in views.values()])
    if not core.any():
        write(HERE/"terminal.json",dict(**tally,status="signal complete; jointly scorable water cells absent"))
        return
    x,y,_=capella.Transformer.from_crs(4978,32617,always_xy=True).transform(*np.moveaxis(grid,-1,0))
    xy=np.stack((x,y),axis=-1)
    domain,area=domain_geometry(xy,core)
    ranked={arm:alerts(v,core,xy) for arm,v in views.items()}
    bank=scratch/"rank_bank.npz"
    scratch.mkdir(exist_ok=False)
    with bank.open("xb") as stream:
        np.savez_compressed(stream,domain_wkb=np.frombuffer(shapely.to_wkb(domain),dtype="u1"),
            power=power["power"],doppler=df,range_m=power["relative_range_m"],
            carrier=power["centered_carrier_hz"],sign=inputs["sign"],tx=p["TxPos"],rx=p["RcvPos"],
            srp=p["SRPPos"],clock=p["TxTime"],outline_wkb=np.frombuffer(shapely.to_wkb(outline),dtype="u1"),**ranked)
    write(HERE/"blind_lock.json",dict(protocol_sha256=digest(HERE/"PROTOCOL_ZH.md"),source_receipt_sha256=digest(admission),
           program_sha256=digest(Path(__file__)),bank_sha256=digest(bank),physical_mapping_crosscheck_points=len(check),
           metadata_sha256=digest(HERE/"metadata.json"),
           actual_short_clock=source["pvp_utc"],doppler_bin_hz=float(df[1]-df[0]),
           relative_range_step_m=float(np.diff(dr).mean()*C/2),water_cells=int(core.sum()),water_area_km2=area/1e6,
           transfer=tally,reference_read_before_lock=False,
           summary={arm:dict(total=len(v),z4=int((v[:,0]>=4).sum())) for arm,v in ranked.items()}))
    print("Blind Capella independent candidate ranking locked",int(core.sum()),flush=True)


def score(scratch):
    admission,cfg=proposal()
    path=HERE/"blind_lock.json"
    locked=json.loads(path.read_bytes())
    bank_path=scratch/"rank_bank.npz"
    for actual,key in [(bank_path,"bank_sha256"),(admission,"source_receipt_sha256"),
                       (HERE/"metadata.json","metadata_sha256"),(Path(__file__),"program_sha256"),
                       (HERE/"PROTOCOL_ZH.md","protocol_sha256")]:
        assert digest(actual)==locked[key]
    assert locked["reference_read_before_lock"] is False
    frame,receipt=capella.read_day(DAY,(89880522,1391295,1739626,"14baf116"))
    if frame is None:
        write(HERE/"score_terminal.json",dict(status="independent AIS reread incomplete",ais=receipt))
        return
    assert receipt["rows"]==cfg["reference_day"]["rows"] and receipt["crc"]==cfg["reference_day"]["crc"]
    comparison,inside={},{}
    project=capella.Transformer.from_crs(4326,32617,always_xy=True)
    with np.load(bank_path,allow_pickle=False) as bank:
        scope=shapely.from_wkb(bank["domain_wkb"].tobytes())
        outline=shapely.from_wkb(bank["outline_wkb"].tobytes())
        clock=locked["actual_short_clock"]
        groups,provenance=extract_reference(frame,"sog",outline,clock)
        for role,groups_for_role in groups.items():
            loc=point_xy(project,groups_for_role)
            use=shapely.covers(scope,shapely.points(loc))
            inside[role]=[row for row,keep in zip(groups_for_role,use,strict=True) if keep]
            arms={}
            for arm in ARMS:
                proposals=bank[arm]
                dist=cdist(loc[use],proposals[:,1:3])
                arms[arm]={}
                for radius in (50,120,200):
                    hit=np.flatnonzero(np.any(dist<=radius,axis=0))
                    arms[arm][str(radius)]=dict(top20=match_count(dist[:,:20],radius),
                        z4=match_count(dist[:,proposals[:,0]>=4],radius),
                        all_peaks=match_count(dist,radius),first_rank=int(hit[0]+1) if len(hit) else None)
            comparison[role]=dict(footprint=len(groups_for_role),water_supported=len(inside[role]),arms=arms)
        physical=motion(frame,outline,clock,inside["bracket_60s"],bank)
    write(HERE/"score.json",dict(blind_sha256=digest(path),AIS=receipt,AIS_provenance=provenance,static=comparison,
         motion_reversal=physical,full_scene_truth=False,formal_confirmation_scored=False))
    print("Fixed comparison results",[(role, row["water_supported"],
            [row["arms"][name]["120"]["top20"] for name in ARMS]) for role,row in comparison.items()],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("rank","score"))
    parser.add_argument("scratch",type=Path)
    args=parser.parse_args()
    (rank if args.stage=="rank" else score)(args.scratch)
