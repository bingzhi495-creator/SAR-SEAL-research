"""Repeat the fixed static RD readout on the independent September Newark window."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import runpy
import sys

import numpy as np
import pandas as pd
import shapely
from scipy.ndimage import binary_erosion
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from shapely.ops import transform

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path[:0] = [str(PUBLIC / "long_beach_feb02_official_ais_all_types")]
import probe as reference

sept = runpy.run_path(str(PUBLIC / "newark_sep21_native_civil_reference/probe.py"))
first = runpy.run_path(str(PUBLIC / "long_beach_feb02_native_reference/probe.py"))
from lock import alerts, domain_geometry, footprint, nominal_band, phases, ring_sum, score_grid, spectrum_at
from preflight import effective_subband, geometry, water_mask
from sample import C, calculate, metadata, pvp_array
from pyproj import Transformer

ARMS = ("true", "opposite", "shift16")
PULSES = 64
BINS = 2048
RADII = (50, 120, 200)


def mask_water(xyz, active, basis, ecef, wet):
    use = active.copy()
    for dx, dy in ((-1,-1),(-1,1),(1,-1),(1,1)):
        shifted = xyz + (dx*basis[0] + dy*basis[1])*6
        x,y,_ = ecef.transform(*np.moveaxis(shifted,-1,0))
        use &= shapely.contains_xy(wet,x,y)
    return use


def measurement(config):
    ecef = Transformer.from_crs(4978,32618,always_xy=True)
    wgs = Transformer.from_crs(4326,32618,always_xy=True)
    nad83 = Transformer.from_crs(4269,32618,always_xy=True)
    stac, _ = footprint(dict(stac=config["stac"]))
    water, _ = water_mask(PUBLIC.parent/"newark_phase_history",("34013","34017","34039","36085"))
    wet = transform(nad83.transform,water).buffer(-20).intersection(transform(wgs.transform,stac))
    rd = first["SAMPLE"]
    source = rd["PublicFile"](config["cphd"])
    source.session.trust_env = False
    try:
        meta = metadata(source)
        _,xml,blocks,sign,fmt = meta
        assert (source.etag,source.size,fmt)==(config["etag"],config["cphd_bytes"],"CF8")
        start = config["cphd_row_first_index"]
        channel,p = pvp_array(source,meta,start,PULSES)
        ns = int(channel.findtext("NumSamples"))
        offset, count = effective_subband(p,ns,BINS)
        assert count==BINS and np.all(p["SIGNAL"]==1) and np.all(np.diff(p["TxTime"])>0)
        offsets = blocks["SIGNAL"][0]+int(channel.findtext("SignalArrayByteOffset"))+(
            (start+np.arange(PULSES,dtype=np.int64))*ns+offset)*8
        assert sha256(offsets.astype("<i8").tobytes()).hexdigest()==config["signal_offsets_sha256"]
        with ThreadPoolExecutor(max_workers=6) as workers:
            chunks = list(workers.map(lambda o:first["public_part"](
                config["cphd"],o,BINS*8,source.size,source.etag),offsets))
        waveform = b"".join(chunks)
        old = reference.read(PUBLIC/"newark_sep21_native_civil_reference/receipt.json")["native"]
        assert len(waveform)==1_048_576 and sha256(waveform).hexdigest()==old["sha256_native_range_bodies_in_aperture_order"]
        signal = np.frombuffer(waveform,dtype=">c8").astype("c16").reshape(PULSES,BINS)
        signal *= p.get("AmpSF",np.ones(PULSES))[:,None]
        p["SC0"] += offset*p["SCSS"]
        spec = calculate(sign,signal,p)
        assert list(spec["power"].shape)==old["range_Doppler_shape"]
        xyz,basis,active = geometry(xml)
        mask = mask_water(xyz,active,basis,ecef,wet)
        delay_b,carrier,bands = nominal_band(p,BINS)
        frequency,tau = phases(xyz[mask],p,carrier,sign)
        geometrically_eligible = mask.copy()
        geometrically_eligible[mask] &= (tau>=delay_b[0])&(tau<delay_b[-1])
        model = geometrically_eligible & (ring_sum(geometrically_eligible.astype("i4"))>=36)&binary_erosion(active)
        assert model.sum()==config["count_common_modeled_core"]==15087
        freq,t = spec["doppler_hz"],2*spec["relative_range_m"]/C
        vals = np.stack([spectrum_at(z,f,tau,freq,t) for z,f in
            ((spec["power"],frequency),(spec["power"],-frequency),(np.roll(spec["power"],-16,0),frequency))])
        valid = mask.copy()
        valid[mask] &= np.all(np.isfinite(vals)&(vals>0),axis=0)
        n = ring_sum(valid.astype("i4"))
        core = valid&(n>=36)&binary_erosion(active)
        maps = {}
        for arm,values in zip(ARMS,vals,strict=True):
            power = np.full(mask.shape,np.nan,"f4")
            power[mask] = values
            maps[arm] = score_grid(power,valid,core,n)
        core &= np.logical_and.reduce([np.isfinite(v) for v in maps.values()])
        x,y,_ = ecef.transform(*np.moveaxis(xyz,-1,0))
        xy = np.stack((x,y),axis=-1)
        domain,area = domain_geometry(xy,core)
        ranks = {arm:alerts(z,core,xy) for arm,z in maps.items()}
        epoch = np.datetime64(xml.findtext("Global/Timeline/CollectionStart").rstrip("Z"),"ns")
        stamp = [str(epoch+np.timedelta64(round(t0*1e9),"ns"))+"Z" for t0 in
            (p["TxTime"][0],p["TxTime"].mean(),p["TxTime"][-1])]
        assert stamp==config["pvp_clock"]==old["actual_PVP_UTC"]
        report = dict(model_cells=int(model.sum()), actual_common_cells=int(core.sum()),
                      model_area_km2=config["area_common_modeled_core_km2"], actual_common_area_km2=area/1e6,
                      times=stamp, waveform_bytes=len(waveform), etag=source.etag,
                      dt=spec["aq"], observed_band_bins=bands, example_rule={"z":4,"top":20},
                      spectra_shape=list(spec["power"].shape),
                      candidates={a:dict(total=len(v),top20=min(len(v),20),z4=int((v[:,0]>=4).sum()))
                                  for a,v in ranks.items()},
                      reference_read_for_this_lock=False, protocol_sha256=digest(HERE/"PROTOCOL_ZH.md"),
                      no_row_positions_saved=True, formal_confirmation_scored=False)
        report["anonymous_content_lock"] = sha256(
            b"".join(np.asarray(ranks[a],dtype="<f8").tobytes() for a in ARMS)
            +shapely.to_wkb(domain)).hexdigest()
        return report,domain,ranks,stac,wgs
    finally:
        source.close()


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def match(distance, radius):
    if 0 in distance.shape:
        return 0
    m = distance <= radius
    a,b = linear_sum_assignment(~m)
    return int(m[a,b].sum())


def score(lock,domain,ranks,stac,wgs):
    prior = reference.read(PUBLIC/"newark_sep21_native_civil_reference/receipt.json")
    rows, receipt = sept["public_day"](pd.Timestamp(lock["times"][1]).timestamp(),stac.bounds)
    assert receipt == prior["full_controlled_NOAA_archive"]
    frame = pd.DataFrame(rows,columns=reference.BASE)
    frame["timestamp"] = pd.to_datetime(frame.timestamp,unit="s",utc=True)
    typed, _ = reference.cohorts(frame)
    frame = typed["all_typed_civilian"].assign(vessel_type=70)
    groups,_ = reference.extract_reference(frame,None,stac,clock=lock["times"])
    nominal,_ = reference.extract_reference(frame,None,stac,clock=prior["official_nominal_aperture"])
    groups["nominal_aperture_direct"] = nominal["direct_interval"]
    results = {}
    for name, records in groups.items():
        points = np.column_stack(wgs.transform([p.lon for p in records],[p.lat for p in records]))
        use = points[shapely.covers(domain,shapely.points(points))]
        result = {}
        for arm,z in ranks.items():
            distances = cdist(use,z[:,1:])
            result[arm] = {str(r):dict(top20=match(distances[:,:20],r),
                                      z4=match(distances[:,z[:,0]>=4],r),
                                      any=match(distances,r)) for r in RADII}
        results[name] = dict(nominal=len(points), common_supported=len(use), count_by_arm=result)
    expected = prior["cohorts"]["all_typed_civilian"]["fixed_roles"]
    assert all((v["nominal"],v["common_supported"]) == (expected[k]["official_nominal_footprint"],
                expected[k]["common_modeled_water"]) for k,v in results.items())
    return dict(cohorts=results, verified_official_md5=receipt["verified_whole_md5"],
                decoded_day_rollup=receipt, formal_confirmation_scored=False,
                true_nonship_or_total_vessel_labels_available=False)


def write(path, row):
    import json
    with path.open("x",encoding="utf8") as out:
        out.write(json.dumps(row,indent=2,sort_keys=True,allow_nan=False)+"\n")


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--validate-radar", action="store_true")
    settings = args.parse_args()
    lock,domain,ranks,stac,wgs = measurement(reference.read(sept["LOCK"]))
    path = HERE/"lock.json"
    if path.exists():
        assert reference.read(path)==lock
    else:
        write(path,lock)
    print("Exact score arrays privately locked", lock["actual_common_cells"], lock["candidates"], flush=True)
    if settings.validate_radar:
        return
    result = score(lock,domain,ranks,stac,wgs)
    result["lock_sha256"] = digest(path)
    write(HERE/"results.json",result)
    print({k:v["common_supported"] for k,v in result["cohorts"].items()},flush=True)


if __name__=="__main__":
    main()
