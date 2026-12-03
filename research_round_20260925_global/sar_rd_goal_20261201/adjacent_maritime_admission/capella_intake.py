from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import struct,sys,time
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import requests
import shapely
from scipy.interpolate import CubicHermiteSpline
from scipy.ndimage import binary_erosion
from shapely.geometry import shape
from shapely.ops import transform

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path[:0]=[str(PUBLIC/p) for p in ("independent_harbor_cphd_intake","physical_motion_data_access")]
import intake as intake
from intake import (MetadataReader, PULSES, physical_delays, nominal_band, effective_subband, geometry,
                    metadata, pvp_array, ring_sum, domain_geometry, Transformer, counts, water)
from verify_port_fourchon import fit_ephemeris
intake.ARCHIVE=intake.ARCHIVE.replace("2025.zip","2024.zip")
intake.ALTERNATE=intake.ALTERNATE.replace("2025.zip","2024.zip")
intake.ARCSIZE=521436964

CASES=[
("Savannah","CAPELLA_C14_SS_CPHD_HH_20241001004845_20241001004900"),
("Savannah","CAPELLA_C13_SS_CPHD_HH_20241005065729_20241005065743"),
("Newark","CAPELLA_C13_SM_CPHD_HH_20241005051612_20241005051629"),
("Savannah","CAPELLA_C10_SS_CPHD_HH_20241008004154_20241008004208")]
CENSUS={"Savannah":32617,"Newark":32618}
BUCKET="https://capella-open-data.s3.us-west-2.amazonaws.com"
MAX_AIS=8*1024**2-2_933_085

# Recover real ZIP records from the public archive, independently of any ship information.
def members():
    ledger={"ais_body_bytes":0}
    delta=43000
    chunk=intake.grab(intake.ARCSIZE-delta,delta,time.monotonic()+60,ledger)
    seen={}
    ptr=chunk.find(b"PK\x01\x02")
    while ptr>=0 and chunk[ptr:ptr+4]==b"PK\x01\x02":
        crc,size,plain=struct.unpack_from("<3I",chunk,ptr+16)
        a,b,c=struct.unpack_from("<3H",chunk,ptr+28)
        offset=struct.unpack_from("<I",chunk,ptr+42)[0]
        name=chunk[ptr+46:ptr+46+a].decode()
        day=name.split("pings_")[-1].split(".")[0]
        if day in ("2024-10-01","2024-10-05","2024-10-08"):
            seen[day]=(offset,size,plain,f"{crc:08x}")
        ptr+=46+a+b+c
    assert len(seen)==3 and sum(v[1]+73 for v in seen.values())+delta<=MAX_AIS
    # Original public reader fixes the partition year and provenance, so adapt it explicitly.
    return seen,ledger

def read_day(day, fields):
    import zlib
    from io import BytesIO
    import pyarrow.parquet as pq
    tally={"ais_body_bytes":0}
    loc,packed,plain,crc=fields
    deadline=time.monotonic()+135
    try:
        desc=intake.grab(loc,30,deadline,tally)
        assert desc[:4]==b"PK\x03\x04" and struct.unpack_from("<H",desc,8)[0]==8
        a,b=struct.unpack_from("<2H",desc,26)
        name=intake.grab(loc+30,a,deadline,tally).decode()
        assert name==f"year=2024/month=10/pings_{day}.parquet"
        first=loc+30+a+b
        raw=zlib.decompress(intake.grab(first,packed,deadline,tally),-15)
        assert len(raw)==plain and zlib.crc32(raw)==int(crc,16)
        columns=["mmsi","timestamp","lon","lat","vessel_type","sog","source_file"]
        frame=pq.ParquetFile(BytesIO(raw)).read(columns=columns).to_pandas()
        assert set(frame.source_file)=={f"ais-{day}.csv.zst"}
        return frame,dict(day=day,member=name,member_data_range=[first,first+packed-1],
              crc=crc,rows=len(frame),**tally)
    except Exception as exc:
        return None,dict(day=day,terminal=type(exc).__name__,**tally)

def url(stem):
    date=stem.split("_")[-2][:8]
    y,m,d=date[:4],date[4:6],date[6:8]
    directory=f"/stac/capella-open-data-by-datetime/capella-open-data-{y}/capella-open-data-{y}-{m}/capella-open-data-{y}-{m}-{d}/"
    return f"{BUCKET}{directory}{stem}/{stem}.json"

def official(asset,suffix):
    address=asset.replace("capella-open-data.s3.amazonaws.com","capella-open-data.s3.us-west-2.amazonaws.com")
    check=urlparse(address)
    assert check.scheme=="https" and check.hostname==urlparse(BUCKET).hostname and check.path.endswith(suffix) and not check.query
    return address

class CapellaReader(MetadataReader):
    def __init__(self, asset):
        self.url=official(asset,".cphd")
        self.session=requests.Session()
        self.session.trust_env=False
        self.size=self.etag=None
        self.count=0
        self.limit=None
    def part(self,start,amount):
        if start<0 or (self.limit is not None and start+amount>self.limit):
            raise ValueError("Signal range guarded")
        block=super().part(start,amount)
        if self.limit is None:
            fields=dict(row.split(" := ",1) for row in block.partition(b"\x0c\n")[0].decode("ascii").splitlines() if " := " in row)
            self.limit=int(fields["SIGNAL_BLOCK_BYTE_OFFSET"])
            if start+amount>self.limit: raise ValueError("Unexpected overlapping header")
        return block

def assess(port,stem,shore,*,staged_input=False):
    epsg=CENSUS[port]
    cp_url=url(stem);gec_url=url(stem.replace("_CPHD_","_GEC_"))
    state=dict(port=port,stem=stem,stac=cp_url,gec_stac=gec_url,waveform_bytes=0)
    with requests.Session() as s:
        s.trust_env=False
        def js(endpoint):
            with s.get(endpoint,headers={"Accept-Encoding":"identity"},stream=True,timeout=(5,15),allow_redirects=False) as req:
                req.raise_for_status()
                body=req.raw.read(337921)
                assert len(body)<=337920
                return json.loads(body)
        cp=js(cp_url)
        gec=js(gec_url)
        assert cp["properties"]["capella:collect_id"]==gec["properties"]["capella:collect_id"]
        outline=shape(cp["geometry"]).intersection(shape(gec["geometry"]))
        state["public_cphd"]=official(cp["assets"]["HH"]["href"],".cphd")
        geometad=official(gec["assets"]["metadata"]["href"],".json")
        state["gec_orbit_metadata"]=geometad
        orbit=js(geometad)["collect"]
    r=CapellaReader(state["public_cphd"])
    try:
        meta=metadata(r)
        _,xml,blocks,sign,fmt=meta
        assert r.limit==blocks["SIGNAL"][0]
        n=int(xml.findtext("Data/Channel/NumVectors"))
        first=n//2-PULSES//2
        ch,pvp=pvp_array(r,meta,first,PULSES)
        assert (np.diff(pvp["TxTime"])>0).all() and (pvp.get("SIGNAL",np.ones(PULSES))==1).all()
        row=int(ch.findtext("NumSamples"))
        bpc={"CI2":2,"CI4":4,"CF8":8}[fmt]
        bins=(1024*1024)//(bpc*PULSES)
        starts,used=effective_subband(pvp,row,bins)
        assert bins==used
        sigbase=r.limit+int(ch.findtext("SignalArrayByteOffset"))
        offsets=sigbase+((first+np.arange(PULSES,dtype="i8"))*row+starts)*bpc
        assert (offsets>=r.limit).all() and (offsets+bins*bpc<=sum(blocks["SIGNAL"])).all()
        epoch=pd.Timestamp(xml.findtext("Global/Timeline/CollectionStart"))
        alignment=orbit["state"]
        if alignment["coordinate_system"]["type"]!="ecef":
            raise ValueError("Unexpected GEC orbit coordinate system")
        vectors=alignment["state_vectors"]
        ts=(pd.to_datetime([v["time"] for v in vectors],utc=True)-epoch).total_seconds()
        curve=CubicHermiteSpline(ts,[v["position"] for v in vectors],[v["velocity"] for v in vectors],axis=0,extrapolate=False)
        tr=[]
        for i in (0,n//4,n//2,n*3//4,n-1):
            _,row_data=pvp_array(r,meta,i,1)
            tr.append({key:np.atleast_1d(row_data[key][0]) for key in ("TxTime","RcvTime","TxPos","RcvPos")})
        tx=fit_ephemeris(curve,ts,epoch,tr,"TxTime","TxPos")
        rx=fit_ephemeris(curve,ts,epoch,tr,"RcvTime","RcvPos")
        end=pd.Timestamp(rx["orbit_aligned_first_middle_last_utc"][-1])
        end_residual=abs((end-pd.Timestamp(orbit["stop_timestamp"])).total_seconds())
        assert max(tx["four_held_out_position_residual_max_m"],rx["four_held_out_position_residual_max_m"])<0.02
        assert end_residual<0.001
        align=tx["offset_fitted_only_at_center_seconds"]
        clock=[(epoch+pd.to_timedelta(align+x,unit="s")).isoformat().replace("+00:00","Z")
               for x in (pvp["TxTime"][0],pvp["TxTime"].mean(),pvp["TxTime"][-1])]
        xyz,basis,active=geometry(xml)
        wgs=Transformer.from_crs(4326,epsg,always_xy=True)
        ecef=Transformer.from_crs(4978,epsg,always_xy=True)
        shoregeom,source=shore.result()
        mapped=shoregeom.intersection(transform(wgs.transform,outline))
        shapely.prepare(mapped)
        wet=active.copy()
        for dx,dy in ((-1,-1),(-1,1),(1,-1),(1,1)):
            point=xyz+(dx*basis[0]+dy*basis[1])*6
            x,y,_=ecef.transform(*np.moveaxis(point,-1,0))
            admitted=np.zeros_like(wet)
            shapely.contains_xy(mapped,x,y,out=admitted,where=wet)
            wet &= admitted
        tau,gradient=physical_delays(xyz[wet],pvp,basis)
        adjusted=dict(pvp,SC0=pvp["SC0"]+starts*pvp["SCSS"])
        narrow,_,_=nominal_band(adjusted,bins)
        full,_,_=nominal_band(pvp,row)
        good=(tau>=narrow[0])&(tau<narrow[-1]);wide=(tau>=full[0])&(tau<full[-1])
        ok=wet.copy()
        ok[wet] &=good & wide
        active_water=ok & (ring_sum(ok.astype("i4"))>=36) & binary_erosion(active)
        assert active_water.any()
        x,y,_=ecef.transform(*np.moveaxis(xyz,-1,0))
        domain,area=domain_geometry(np.stack((x,y),axis=-1),active_water)
        fwhm=float(np.max(1.44/((bins*np.median(pvp["SCSS"]))*gradient[good & wide])))
        state.update(etag=r.etag,pvp_utc=clock,full_utc=tx["orbit_aligned_first_middle_last_utc"],
             max_orbit_residual_m=max(tx["four_held_out_position_residual_max_m"],rx["four_held_out_position_residual_max_m"]),
             clock_offset_s=align,sample=row,format=fmt,central_vector_first=first,central_bins=bins,
             planned_signal_bytes=(bins*PULSES*bpc),modeled_water_centers=int(active_water.sum()),
             modeled_water_area_km2=area/1e6,modeled_max_hann_fwhm_m=fwhm,phase_metadata_bytes=r.count,
             census_counties=source)
        standard=(state,outline,domain,wgs)
        if staged_input:
            return standard,dict(xyz=xyz,active=active,wet=wet,basis=basis,offsets=offsets,
                                 pulses=adjusted,sign=sign,object_bytes=r.size,planned_core=active_water)
        return standard
    finally:
        r.session.close()

def run():
    table,directory=members()
    deadline_output=dict(ref=directory,cases=[])
    with ThreadPoolExecutor(6) as pool:
        shores={k:pool.submit(water,k) for k in CENSUS}
        data={k:pool.submit(read_day,k,v) for k,v in table.items()}
        jobs=[pool.submit(assess,p,s,shores[p]) for p,s in CASES]
        print("AIS preregistered",table,flush=True)
        for job,(name,stem) in zip(jobs,CASES):
            day=stem.split("_")[-2][:8]
            day=day[:4]+"-"+day[4:6]+"-"+day[6:]
            try:
                result,geog,domain,prj=job.result()
                frame,receipt=data[day].result()
                result["reference_day"]=receipt
                if frame is not None:
                    result["coverage"]=counts(frame,geog,domain,prj,result["pvp_utc"])
            except Exception as exc:
                result=dict(port=name,stem=stem,terminal=type(exc).__name__,artifact_identified=True,
                            cphd_stac=url(stem),error=str(exc)[:200])
            print("CAPELLA RESULT",json.dumps(result,allow_nan=False),flush=True)
            deadline_output["cases"].append(result)
        deadline_output["ais_days"]=[value.result()[1] for value in data.values()]
    print(json.dumps(deadline_output,allow_nan=False),flush=True)

if __name__ == "__main__":
    run()
