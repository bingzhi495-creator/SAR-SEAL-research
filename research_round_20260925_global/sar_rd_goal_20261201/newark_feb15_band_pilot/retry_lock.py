"""Transport-only retry of the registered Newark 1 MiB short subband."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import hashlib
import sys
from threading import Event, Lock, local
import time

import numpy as np
import requests
from urllib3.exceptions import ProtocolError, ReadTimeoutError
import shapely
from scipy.ndimage import binary_erosion
from shapely.ops import transform

HERE=Path(__file__).resolve().parent
PUBLIC=HERE.parent
sys.path.insert(0,str(PUBLIC/'independent_cphd_band_preflight'))
from preflight import PULSES, effective_subband, MetadataReader, footprint, geometry, water_mask
from lock import (alerts, domain_geometry, digest, ring_sum, score_grid, spectrum_at, phases,
                  calculate, C, Transformer, pvp_array, metadata, view_readout)

PROTOCOL = HERE/"RETRY_PROTOCOL_ZH.md"
DAY = "2025-02-15"
BINS = 2048
ARMS = ("true","opposite","shift16")


def write(p, v):
    with p.open("x",encoding="utf-8") as f:
        json.dump(v, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def subband(cfg, offsets, total, etag):
    limit = 85
    begin = time.monotonic()
    deadline = begin + limit
    lane = local()
    stop = Event()
    guard = Lock()
    failures = []
    bytes_per = BINS * 8
    assert len(offsets) == PULSES and all(b - a >= bytes_per for a, b in zip(offsets, offsets[1:]))
    tally = {
        "requests_issued": 0, "valid_complete_ranges": 0,
        "bytes_verified": 0, "received_unique_body_bytes": 0,
        "rows_with_resumed_requests": 0,
        "phase_window_offsets_sha256": hashlib.sha256(np.asarray(offsets, dtype="<i8").tobytes()).hexdigest(),
        "tolerance": "at most 3 requests per preset row, any resume begins immediately after last received byte",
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
            for attempt in range(3):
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
                        return np.frombuffer(body, dtype=">c8").astype(np.complex128)
                except (requests.ConnectionError, requests.Timeout, OSError, ProtocolError, ReadTimeoutError) as error:
                    if attempt == 2 or stop.is_set():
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
        write(HERE/"corrected_terminal.json", dict(**tally, status="no complete signal window",
              terminal_reason=failures[0] if failures else type(error).__name__, formal_confirmation_scored=False))
        return None
    tally["elapsed_seconds"] = round(time.monotonic() - begin, 3)
    assert tally["bytes_verified"] == tally["received_unique_body_bytes"] == PULSES * bytes_per
    return signal, tally


def run(scratch):
    scratch.mkdir(exist_ok=False)
    admission_path=HERE/"source.json"
    cfg=json.loads(admission_path.read_bytes())
    assert cfg["pulse_count"]==PULSES and cfg["band_count"]==BINS
    radar=MetadataReader(cfg["public_cphd"])
    domain,stac_bytes=footprint({"stac":cfg["provider_public_stac"]})
    epsg=32618
    wet_cache=PUBLIC.parent/"newark_phase_history"
    county=("34013","34017","34039","36085")
    assert all((wet_cache/f"tl_2024_{c}_areawater.zip").exists() for c in county)
    water,water_meta=water_mask(wet_cache,county)
    ecef=Transformer.from_crs(4978,epsg,always_xy=True)
    nad83=Transformer.from_crs(4269,epsg,always_xy=True)
    wgs=Transformer.from_crs(4326,epsg,always_xy=True)
    mapped=transform(nad83.transform,water).buffer(-20).intersection(transform(wgs.transform,domain))
    assert not mapped.is_empty
    try:
        p=metadata(radar)
        _,xml,blocks,sign,fmt=p
        assert fmt=="CF8" and radar.etag==cfg["asset_etag"]
        first=cfg["cphd_row_first_index"]
        channel,fields=pvp_array(radar,p,first,PULSES)
        row_samples=int(channel.findtext("NumSamples"))
        assert row_samples==cfg["full_row_frequency_samples"]
        assert (fields["SIGNAL"]==1).all() and (np.diff(fields["TxTime"])>0).all()
        starts,n=effective_subband(fields,row_samples,BINS)
        assert n==BINS
        shifted=dict(fields,SC0=fields["SC0"]+starts*fields["SCSS"])
        xyz,basis,active=geometry(xml)
        wet=active.copy()
        for dx,dy in ((-1,-1),(-1,1),(1,-1),(1,1)):
            q=xyz+(dx*basis[0]+dy*basis[1])*6
            x,y,_=ecef.transform(*np.moveaxis(q,-1,0))
            wet &= shapely.contains_xy(mapped,x,y)
        if not wet.any():
            write(HERE/"corrected_terminal.json",dict(status="no eligible water cells",requests_issued=0,
                  bytes_verified=0,formal_confirmation_scored=False))
            return
        base,n=blocks["SIGNAL"]
        offsets=base+int(channel.findtext("SignalArrayByteOffset"))+(
            (first+np.arange(PULSES,dtype=np.int64))*row_samples+starts)*8
        assert (offsets>=base).all() and (offsets+BINS*8<=base+n).all()
        observed = hashlib.sha256(offsets.astype("<i8").tobytes()).hexdigest()
        prior = json.loads((HERE/"retry_terminal.json").read_bytes())
        if observed != prior["phase_window_offsets_sha256"]:
            raise ValueError("Regenerated CPHD intervals differ from the previous attempt")
        clock=np.datetime64(xml.findtext("Global/Timeline/CollectionStart").rstrip("Z"),"ns")
        tx=[str(clock+np.timedelta64(round(v*1e9),"ns"))+"Z" for v in
            (fields["TxTime"][0],fields["TxTime"].mean(),fields["TxTime"][-1])]
        # Metadata is materially preserved independently of signal or association success.
        write(HERE/"corrected_wet_preflight.json",dict(source_etag=radar.etag,wet_grid_cells=int(wet.sum()),
              charted_water_20m_eroded_km2=mapped.area/1e6,census=water_meta,
              metadata_bytes=radar.count+stac_bytes,actual_fx_band_samples=BINS,actual_short_window_utc=tx))
        print("Wet grid admitted",int(wet.sum()),"cells; one bounded range stage",flush=True)
        incoming=subband(cfg,offsets.tolist(),radar.size,radar.etag)
        if incoming is None:
            print("Signal range stage stopped without a complete window",flush=True)
            return
        z,tally=incoming
        assert np.isfinite(z).all() and z.real.any() and z.imag.any()
        z*=shifted.get("AmpSF",np.ones(PULSES))[:,None]
        spec=calculate(sign,z,shifted)
        frequency,tau=phases(xyz[wet],shifted,spec["centered_carrier_hz"],sign)
        freq,ra=spec["doppler_hz"],2*spec["relative_range_m"]/C
        vals=np.stack([spectrum_at(grid,query,tau,freq,ra) for grid,query in
                     ((spec["power"],frequency),(spec["power"],-frequency),
                      (np.roll(spec["power"],-16,axis=0),frequency))])
        check=np.linspace(0,len(tau)-1,57,dtype=int)
        baseline=view_readout(xyz[wet][check],np.zeros((1,3)),shifted["TxTime"].mean(),shifted,spec,sign)[0]
        np.testing.assert_allclose(vals[0,check],baseline,equal_nan=True,rtol=2e-6,atol=1e-8)
        valid=wet.copy()
        valid[wet]&=np.all(np.isfinite(vals)&(vals>0),axis=0)
        counts=ring_sum(valid.astype("i4"))
        core=valid&(counts>=36)&binary_erosion(active)
        maps={}
        for arm,v in zip(ARMS,vals,strict=True):
            values=np.full(valid.shape,np.nan,"f4")
            values[wet]=v
            maps[arm]=score_grid(values,valid,core,counts)
        core &= np.logical_and.reduce([np.isfinite(m) for m in maps.values()])
        if not core.any():
            write(HERE/"corrected_terminal.json",dict(**tally,status="no jointly scorable water cells",
                  formal_confirmation_scored=False))
            return
        x,y,_=ecef.transform(*np.moveaxis(xyz,-1,0))
        xy=np.stack((x,y),axis=-1)
        eval_domain,area=domain_geometry(xy,core)
        rankings={k:alerts(a,core,xy) for k,a in maps.items()}
        bank=scratch/"rank_bank.npz"
        with bank.open("xb") as f:
            np.savez_compressed(f,domain_wkb=np.frombuffer(shapely.to_wkb(eval_domain),dtype="u1"),
                power=spec['power'],doppler=spec['doppler_hz'],range_m=spec['relative_range_m'],
                carrier=spec['centered_carrier_hz'],sign=sign,tx=shifted['TxPos'],rx=shifted['RcvPos'],
                srp=shifted['SRPPos'],clock=shifted['TxTime'],**rankings)
        write(HERE/"corrected_lock.json",dict(protocol_sha256=digest(PROTOCOL),candidate_bank_sha256=digest(bank),
               source_manifest_sha256=digest(admission_path),lock_program_sha256=digest(Path(__file__)),
               valid_water_km2=area/1e6, valid_water_cells=int(core.sum()),pvp_clock=tx,
               source_etag=radar.etag,signal_transfer=tally,physical_mapping_crosscheck_points=len(check),
               doppler_step_hz=float(np.diff(freq).mean()),relative_range_step_m=float(np.diff(ra).mean()*C/2),
               candidates={k:dict(total=len(a),top20=min(20,len(a)),z4=int((a[:,0]>=4).sum())) for k,a in rankings.items()},
               reference_read_before_lock=False,formal_confirmation_scored=False))
        print("Sealed independent water rankings",int(core.sum()),flush=True)
    finally:
        radar.session.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("scratch",type=Path)
    run(p.parse_args().scratch)

