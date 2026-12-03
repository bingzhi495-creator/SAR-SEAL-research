"""Score sealed Newark proposals against independent AIS and public historical lights."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
from importlib.util import module_from_spec,spec_from_file_location
from io import BytesIO
import json
from pathlib import Path
import re,sys
from zipfile import ZipFile

from lock import HERE,PUBLIC,INPUT,PLAN,ARMS,digest,footprint,write
import numpy as np
import pyarrow.parquet as pq
from pyproj import Geod,Transformer
import requests
import shapely
from shapely.geometry import Point
from shapely.ops import transform
from scipy.spatial.distance import cdist

DATE="2025-03-19"
RADII=(50,120,200)
AIS_URL="https://zenodo.org/api/records/22169952/files/national_port_ais_2025.zip/content"
AIS_ZIP_N=490136859
MEMBER="year=2025/month=03/pings_2025-03-19.parquet"


def module(name,path):
    spec=spec_from_file_location(name,path)
    m=module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def vessels(cfg,domain):
    sys.path.insert(0,str(PUBLIC/"charleston_civil_ais_reference"))
    from ais_reference import ARM_NAMES,extract_reference,RangedZip

    class BudgetZip(RangedZip):
        def read(self,n=-1):
            remain=self.size-self.position
            proposed=remain if n<0 else min(n,remain)
            assert self.body_bytes+proposed<=2<<20
            return super().read(n)

    with requests.Session() as s:
        s.trust_env=False
        s.auth=lambda req:req
        source=BudgetZip(s,AIS_URL,AIS_ZIP_N)
        with ZipFile(source) as arc:
            member=arc.getinfo(MEMBER)
            assert (member.CRC,member.compress_size)==(0x04a5d4b9,1279601)
            p=pq.ParquetFile(BytesIO(arc.read(member)))
            speed="sog" if "sog" in p.schema_arrow.names else None
            cols=["mmsi","timestamp","lon","lat","vessel_type","source_file"]+([speed] if speed else [])
            day=p.read(columns=cols).to_pandas()
        assert len(day)==128573 and set(day.source_file)=={"ais-2025-03-19.csv.zst"}
    foot,_=footprint(cfg)
    times=cfg["full_aperture_first_mid_last_utc"]
    groups,detail=extract_reference(day,speed,foot,clock=times)
    project=Transformer.from_crs(4326,32618,always_xy=True)
    output={}
    for k in ARM_NAMES:
        pts=groups[k]
        p=np.column_stack(project.transform([v.lon for v in pts],[v.lat for v in pts]))
        within=shapely.covers(domain,shapely.points(p))
        output[k]=(p,within)
    detail.update(archive_public_url=AIS_URL,archive_bytes=source.body_bytes,day_records=len(day),
                  compared_to_actual_full_aperture_clock=times,
                  actual_center_64_direct_supported_by_source_resolution=False,
                  source_report_time_quantization="integer seconds",
                  per_group_target_counts_by_evaluation_domain={k:int(q.sum()) for k,(_,q) in output.items()})
    return output,detail


def chart(cfg,domain):
    import fitz
    chart_folder=PUBLIC/"newark_charted_aids"
    ordinary=PUBLIC.parent/"newark_charted_aids/private"
    receipt=json.loads((chart_folder/"sources.json").read_bytes())["files"]
    # This is the ordinary public USCG archive copy used for the reproducible January study.
    used=("annual2025.pdf",*(f"current{i}.geojson" for i in range(1,11)))
    if not all((ordinary/x).is_file() for x in used):
        return {},dict(status="ordinary verified public chart snapshots unavailable")
    assert all(digest(ordinary/x)==receipt[x]["sha256"] for x in used)
    sys.path.insert(0,str(chart_folder))
    code=module("historical_public_uscg_parser",chart_folder/"intake.py")
    foot,_=footprint(cfg)
    with fitz.open(ordinary/"annual2025.pdf") as pdf:
        assert "01/02/2025" in pdf[2].get_text()
        old=code.annual(pdf,foot)
    sample=defaultdict(list)
    roster={x[0] for x in old}
    for name in used[1:]:
        for item in json.loads((ordinary/name).read_bytes())["features"]:
            ident=str(item["properties"]["LIGHT_LIST_NUMBER"])
            if ident in roster:
                sample[ident].append(item)
    projection=Transformer.from_crs(4326,32618,always_xy=True)
    geod=Geod(ellps="WGS84")
    groups={k:[] for k in ("fixed","moored")}
    for ident,label,role,lon,lat in old:
        if role not in groups or len(sample[ident])!=1:
            continue
        rec=sample[ident][0]
        attrs=rec["properties"]
        kind={"fixed":"FX","moored":"FL"}[role]
        if (attrs["AID_SUBTYPE"]!=kind or attrs["INACTIVE"]!="0" or code.textkey(label)!=code.textkey(attrs["NAME"])
                or attrs["SEASON_FROM"] or attrs["SEASON_TO"] or
                any(word in label.casefold() for word in ("naval","navy","military","coast guard","ammunition"))):
            continue
        q=rec["geometry"]["coordinates"][:2]
        if geod.inv(lon,lat,*q)[2]<=20:
            groups[role].append(projection.transform(lon,lat))
    out={}
    for name,seq in groups.items():
        p=np.array(seq,dtype=float).reshape(-1,2)
        out[name]=(p,shapely.covers(domain,shapely.points(p)))
    return out,dict(status="public documented two-period location checks, no contemporaneous imagery",
                    source_first="https://www.navcen.uscg.gov/sites/default/files/pdf/lightLists/LightList_V1_2025.pdf",
                    source_later_public_links=[receipt[x]["url"] for x in used[1:]],
                    names_or_coordinates_saved=False, precise_at_contemporaneous_instant=False,
                    march_local_notices_tested=False,
                    nominal_chart_records_in_exact_stac_footprint={k:len(v) for k,v in groups.items()},
                    actually_water_supported={k:int(q.sum()) for k,(_,q) in out.items()})


def report(tmp):
    lock=HERE/"lock.json"
    bank=tmp/"rank_bank.npz"
    r=json.loads(lock.read_bytes())
    assert lock.stat().st_mtime_ns>=bank.stat().st_mtime_ns>=PLAN.stat().st_mtime_ns
    assert r["bank_sha256"]==digest(bank) and r["protocol_sha256"]==digest(PLAN) and r["source_sha256"]==digest(INPUT)
    assert r["code_sha256"]==digest(HERE/"lock.py") and r["reference_read_during_lock"] is False
    cfg=json.loads(INPUT.read_bytes())
    with np.load(bank,allow_pickle=False) as cached:
        water=shapely.from_wkb(cached["domain_wkb"].tobytes())
        ais,receipt=vessels(cfg,water)
        sites,official=chart(cfg,water)
        from importlib.util import spec_from_file_location,module_from_spec
        rule=module("official_fixed_cardinality",PUBLIC/"charleston_native_rd_trial/rules.py")
        out={}
        for name,(pts,supported) in dict(ais,**sites).items():
            use=pts[supported]
            by_arm={}
            for arm in ARMS:
                rank=cached[arm]
                d=cdist(use,rank[:,1:3])
                result={}
                for radius in RADII:
                    close=d<=radius
                    any_rank=np.flatnonzero(np.any(close,axis=0))
                    result[str(radius)]=dict(top20=rule.match_count(d[:,:20],radius),
                                            z4=rule.match_count(d[:,rank[:,0]>=4],radius),
                                            any_peak=rule.match_count(d,radius),
                                            first_rank=int(any_rank[0]+1) if len(any_rank) else None)
                by_arm[arm]=result
            out[name]=dict(nominal=len(pts), actual_supported=len(use), results=by_arm)
    write(HERE/"results.json",dict(lock_sha256=digest(lock),bank_sha256=digest(bank),vessel_reference=receipt,
                                    fixed_and_moored_reference=official,cohorts=out,formal_confirmation_scored=False,
                                    coordinates_saved=False, completeness_proven=False))
    print("AIS and documentary site groups",{k:v["actual_supported"] for k,v in out.items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("scratch",type=Path)
    report(p.parse_args().scratch)

