"""Freeze a single exact public Umbra window before reading independent references."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
PUBLIC=HERE.parent
PROJECT=Path("E:/SAR/seal/research_notes/sar_rd_goal_20261201")
sys.path[:0]=[str(PROJECT/"tools_local"),str(PROJECT/"denmark_rd_blind_search"),str(PUBLIC/"public_motion_rd_transfer")]
from measure import geometry, alerts, spectrum_at, view_readout, water_mask
from sample import C, PublicFile, metadata, pvp_array, calculate
from search import ring_sum, score_grid, domain_geometry
from scipy.ndimage import binary_erosion
from pyproj import Transformer
import numpy as np
import requests
import shapely
from shapely.geometry import shape
from shapely.ops import transform

INPUT=HERE/"source.json"
PLAN=HERE/"PROTOCOL_ZH.md"
PULSES=64
ARMS=("true","opposite","shift16")
CACHE=PUBLIC.parent/"newark_phase_history"
GRID=24
META_CAP=256 << 10


def digest(path): return sha256(path.read_bytes()).hexdigest()


def write(path,note):
    with path.open("x",encoding="utf-8") as f:
        f.write(json.dumps(note,indent=2,sort_keys=True,allow_nan=False)+"\n")


class ExactArchive(PublicFile):
    def __init__(self,url):
        super().__init__(url)
        self.session.trust_env=False
        self.meta_bytes=0
        self.waveform_bytes=0

    def part(self,start,amount):
        if self.meta_bytes+amount > META_CAP:
            raise ValueError("Exceeded limited XML and PVP transfer")
        data=super().part(start,amount)
        self.meta_bytes+=amount
        return data

    def waveform_once(self,start,amount,expected):
        if self.waveform_bytes or amount != expected:
            raise ValueError("Exactly one registered 64-vector read is permitted")
        self.waveform_bytes=amount
        return super().part(start,amount)


def footprint(config):
    with requests.Session() as s:
        s.trust_env=False
        s.auth=lambda request:request
        with s.get(config["stac"],timeout=(8,14),stream=True,allow_redirects=False) as r:
            r.raise_for_status()
            body=r.raw.read(24_001)
    assert len(body)<=24_000
    return shape(json.loads(body)["geometry"]),len(body)


def phases(points,pvp,carrier,sign):
    tx,rx,srp=[pvp[k] for k in ("TxPos","RcvPos","SRPPos")]
    ranges=np.linalg.norm(tx-srp,axis=1)+np.linalg.norm(rx-srp,axis=1)
    t=pvp["TxTime"]-pvp["TxTime"].mean()
    slope=t/(t@t)
    doppler,delay=np.empty(len(points)),np.empty(len(points))
    for first in range(0,len(points),512):
        q=slice(first, first+512)
        x=points[q,None]
        tau=(np.linalg.norm(tx-x,axis=-1)+np.linalg.norm(rx-x,axis=-1)-ranges)/C
        doppler[q]=sign*carrier*(tau@slope)
        delay[q]=tau.mean(axis=1)
    return doppler,delay


def nominal_band(p,n):
    spacing=p["SCSS"]; origin=p["SC0"]
    df=float(np.median(spacing))
    assert np.max(np.abs(spacing-df))/df<=2e-5
    low=np.max(np.maximum(origin,p["FX1"]))
    high=np.min(np.minimum(origin+(n-1)*spacing,p["FX2"]))
    base=np.maximum(np.ceil((low-origin)/spacing-1e-10).astype(int),0)
    last=np.minimum(np.floor((high-origin)/spacing+1e-10).astype(int),n-1)
    m=int(np.min(last-base+1))
    assert m>=64
    dt=np.fft.fftshift(np.fft.fftfreq(m,df))
    valid=(dt>=p["TOA1"].max())&(dt<=p["TOA2"].min())
    assert int(valid.sum())>=64
    return dt[valid],float(np.median(origin+base*spacing)),m


def run(tmp):
    tmp.mkdir(exist_ok=False)
    cfg=json.loads(INPUT.read_bytes())
    raw_foot,stac_bytes=footprint(cfg)
    polygons=[]
    for num in cfg["water_county_fips"]:
        path=CACHE/f"tl_2024_{num}_areawater.zip"
        assert path.is_file(), "Ordinary Census AREAWATER archive unavailable"
        polygons.append(digest(path))
    geo,water_note=water_mask(CACHE,tuple(cfg["water_county_fips"]))
    ecef=Transformer.from_crs(4978,32618,always_xy=True)
    nad83=Transformer.from_crs(4269,32618,always_xy=True)
    wgs=Transformer.from_crs(4326,32618,always_xy=True)
    mapped=transform(nad83.transform,geo).buffer(-20).intersection(transform(wgs.transform,raw_foot))
    assert mapped.is_valid and not mapped.is_empty
    raster=ExactArchive(cfg["cphd"])
    try:
        m=metadata(raster)
        _,xml,block,sign,fmt=m
        assert raster.etag==cfg["etag"] and fmt=="CF8"
        assert xml.find("SceneCoordinates/ReferenceSurface/Planar") is not None
        ch,p=pvp_array(raster,m,cfg["first_index"],PULSES)
        assert int(ch.findtext("NumVectors"))==cfg["expected_vector_count"]
        bands=int(ch.findtext("NumSamples"))
        assert bands==cfg["expected_range_samples"]
        assert (p["SIGNAL"]==1).all() and (np.diff(p["TxTime"])>0).all()
        assert all(np.isfinite(x).all() for x in p.values())
        xyz,basis,active=geometry(xml)
        wet=active.copy()
        for dx,dy in ((-1,-1),(-1,1),(1,-1),(1,1)):
            pt=xyz+(dx*basis[0]+dy*basis[1])*(GRID/4)
            x,y,_=ecef.transform(*np.moveaxis(pt,-1,0))
            wet &= shapely.contains_xy(mapped,x,y)
        assert wet.any(), "No radar plane pixels in mapped wet area"
        delay_b,carrier,band_n=nominal_band(p,bands)
        frequency,tau=phases(xyz[wet],p,carrier,sign)
        theoretical=wet.copy()
        theoretical[wet]&=(tau>=delay_b[0])&(tau<delay_b[-1])
        count=ring_sum(theoretical.astype("i4"))
        eligible=theoretical & (count>=36) & binary_erosion(active)
        epoch=np.datetime64(xml.findtext("Global/Timeline/CollectionStart").rstrip("Z"),"ns")
        tx=[str(epoch+np.timedelta64(round(v*1e9),"ns"))+"Z" for v in
            (p["TxTime"][0],p["TxTime"].mean(),p["TxTime"][-1])]
        preflight=dict(wet_plane_centers=int(wet.sum()),predicted_common_range_support=int(theoretical.sum()),
                       predicted_scoreable_water_centers=int(eligible.sum()), charted_water_before_rd_support_km2=mapped.area/1e6,
                       actual_64_window_tx=tx, projected_band_count=band_n,
                       census_archives={c:dict(water_note[c],sha256=h) for c,h in zip(cfg["water_county_fips"],polygons)},
                       metadata_bytes=raster.meta_bytes,stac_bytes=stac_bytes,
                       required_signal_bytes=cfg["signal_budget_bytes"], cphd_geometry_registration="WGS84 IPP ground plane")
        write(HERE/"preflight.json",preflight)
        print("Independent public water support",int(eligible.sum()),"cells",flush=True)
        if not eligible.any():
            raise ValueError("Zero predicted scoreable water cells; no waveform acquired")
        base,size=block["SIGNAL"]
        offset=int(ch.findtext("SignalArrayByteOffset"))+cfg["first_index"]*bands*8
        bytes_=PULSES*bands*8
        assert offset+bytes_<=size
        signal=raster.waveform_once(base+offset,bytes_,cfg["signal_budget_bytes"])
        z=np.frombuffer(signal,dtype=">c8").reshape(PULSES,bands).astype("c16")
        del signal
        z*=p.get("AmpSF",np.ones(PULSES))[:,None]
        assert np.isfinite(z).all() and z.real.any() and z.imag.any()
        spec=calculate(sign,z,p)
        del z
        assert abs(spec["centered_carrier_hz"]-carrier)<1e-4
        freq,ra=spec["doppler_hz"],2*spec["relative_range_m"]/C
        vals=np.stack([spectrum_at(grid,query,tau,freq,ra) for grid,query in
                     ((spec["power"],frequency),(spec["power"],-frequency),(np.roll(spec["power"],-16,axis=0),frequency))])
        sample=np.linspace(0,len(tau)-1,57,dtype=int)
        expected=view_readout(xyz[wet][sample],np.zeros((1,3)),p["TxTime"].mean(),p,spec,sign)[0]
        np.testing.assert_allclose(vals[0,sample],expected,equal_nan=True,rtol=2e-6,atol=1e-8)
        valid=wet.copy()
        valid[wet]&=np.all(np.isfinite(vals)&(vals>0),axis=0)
        n=ring_sum(valid.astype("i4"))
        core=valid&(n>=36)&binary_erosion(active)
        maps={}
        for label,v in zip(ARMS,vals,strict=True):
            pic=np.full(core.shape,np.nan,"f4")
            pic[wet]=v
            maps[label]=score_grid(pic,valid,core,n)
        core &= np.logical_and.reduce([np.isfinite(v) for v in maps.values()])
        x,y,_=ecef.transform(*np.moveaxis(xyz,-1,0))
        xy=np.stack((x,y),axis=-1)
        domain,area=domain_geometry(xy,core)
        assert area>0 and domain.is_valid
        ranks={k:alerts(v,core,xy) for k,v in maps.items()}
        bank=tmp/"rank_bank.npz"
        with bank.open("xb") as stream:
            np.savez_compressed(stream,domain_wkb=np.frombuffer(shapely.to_wkb(domain),dtype="u1"),**ranks)
        write(HERE/"lock.json",dict(protocol_sha256=digest(PLAN),source_sha256=digest(INPUT),bank_sha256=digest(bank),
                                    code_sha256=digest(Path(__file__)),valid_water_area_km2=area/1e6,
                                    valid_water_cells=int(core.sum()),source_clock=tx,waveform_bytes=raster.waveform_bytes,
                                    provider_etag=raster.etag,one_way_range_and_time_transform=spec["aq"],
                                    doppler_bin_spacing_hz=float(np.diff(freq).mean()),overlap_checks=57,
                                    candidates={k:dict(total=len(v),top20=min(20,len(v)),z4=int((v[:,0]>=4).sum()))
                                                for k,v in ranks.items()},reference_read_during_lock=False,
                                    formal_confirmation_scored=False))
        print("Frozen independent rank bank",int(core.sum()),flush=True)
    finally:
        raster.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("temporary_directory",type=Path)
    run(p.parse_args().temporary_directory)

