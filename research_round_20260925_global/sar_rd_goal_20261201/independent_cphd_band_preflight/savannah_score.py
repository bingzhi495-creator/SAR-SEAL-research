"""Verify the blind seal, then read and score sealed Savannah candidates against same-day AIS."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pyarrow.parquet as pq
import requests
from pyproj import Transformer
import shapely
from scipy.spatial.distance import cdist

from savannah_lock import HERE, PUBLIC, DAY, ARMS, PROTOCOL, footprint, digest, write

sys.path[:0]=[str(PUBLIC/"charleston_civil_ais_reference"),
              str(PUBLIC/"charleston_native_rd_trial")]
from ais_reference import extract_reference, RangedZip
from rules import match_count

ARCHIVE = "https://zenodo.org/api/records/22169952/files/national_port_ais_2025.zip/content"
SIZE=490136859
MEMBER="year=2025/month=08/pings_2025-08-03.parquet"


class BudgetZip(RangedZip):
    def read(self,n=-1):
        remain=self.size-self.position
        planned=remain if n<0 else min(n,remain)
        if self.body_bytes+planned>2<<20:
            raise ValueError("Approved one-day reference transfer cap exceeded")
        return b"".join(RangedZip.read(self, min(65536, planned-i)) for i in range(0,planned,65536))


def read_vessels(cfg, sealed):
    with requests.Session() as session:
        session.trust_env=False
        session.auth=lambda r:r
        z=BudgetZip(session,ARCHIVE,SIZE)
        with ZipFile(z) as archive:
            member=archive.getinfo(MEMBER)
            assert (member.CRC,member.compress_size)==(0x7a9cf437,1281394)
            p=pq.ParquetFile(BytesIO(archive.read(member)))
            cols=["mmsi","timestamp","lon","lat","vessel_type","source_file"]
            speed="sog" if "sog" in p.schema_arrow.names else None
            frame=p.read(columns=cols+([speed] if speed else [])).to_pandas()
        assert len(frame)==132369 and set(frame.source_file)=={f"ais-{DAY}.csv.zst"}
    geom,_=footprint({"stac":cfg["provider_public_stac"]})
    intake=json.loads((PUBLIC/"us_port_cphd_reference_screen/intake.json").read_bytes())
    entry=next(x for x in intake["cases_2025"] if DAY in x["utc_start_center_stop"][0] and x["port"]=="Savannah")
    nominal=entry["utc_start_center_stop"]
    actual=sealed["pvp_clock"]
    clock=[nominal[0],actual[1],nominal[-1]]
    groups,_=extract_reference(frame,speed,geom,clock=clock)
    axes,receipt=extract_reference(frame,speed,geom,clock=actual)
    groups["nominal_aperture_direct"]=groups.pop("direct_interval")
    groups["actual_short_aperture_direct"]=axes["direct_interval"]
    receipt.update(archive=ARCHIVE,archive_read_bytes=z.body_bytes,rows_in_published_day=len(frame),
                   member_crc32=f"{member.CRC:08x}",nominal_interval=[nominal[0],nominal[-1]],
                   actual_pvp_clock=actual)
    return groups,receipt


def score(scratch):
    path=HERE/"savannah_lock.json"
    lock=json.loads(path.read_bytes())
    bank=scratch/"rank_bank.npz"
    assert digest(bank)==lock["candidate_bank_sha256"]
    assert digest(HERE/"savannah_lock.py")==lock["lock_program_sha256"]
    assert digest(PROTOCOL)==lock["protocol_sha256"] and lock["reference_read_before_lock"] is False
    cfg=next(x for x in json.loads((HERE/"results.json").read_bytes())["results"] if x["date"]==DAY)
    projection=Transformer.from_crs(4326,32617,always_xy=True)
    with np.load(bank,allow_pickle=False) as f:
        eval_area=shapely.from_wkb(f["domain_wkb"].tobytes())
        groups,source=read_vessels(cfg,lock)
        compared={}
        for role,points in groups.items():
            loc=np.column_stack(projection.transform([x.lon for x in points],[x.lat for x in points]))
            keep=shapely.covers(eval_area,shapely.points(loc))
            shortlist={}
            for mode in ARMS:
                proposals=f[mode]
                d=cdist(loc[keep], proposals[:,1:3])
                shortlist[mode]={str(r):dict(top20=match_count(d[:,:20],r),
                    z4=match_count(d[:,proposals[:,0]>=4],r),
                    any_peak=match_count(d,r),
                    first_rank=(int(hit[0]+1) if (hit:=np.flatnonzero(np.any(d<=r,axis=0))).size else None))
                                 for r in (50,120,200)}
            compared[role]=dict(nominal=len(points),water_supported=int(keep.sum()),ranked=shortlist,
                                water_supported_speed_ge_1kn=sum(bool(x.speed_kn is not None and x.speed_kn>=1)
                                    for x,k in zip(points,keep,strict=True) if k))
    write(HERE/"savannah_score.json",dict(lock_sha256=digest(path),candidate_bank_sha256=digest(bank),
          cohort_results=compared,ais_receipt=source,no_coordinates_published=True,
          full_truth_or_false_alarm_rate_proven=False,formal_confirmation_scored=False))
    for name,v in compared.items():
        print(name,v["nominal"],v["water_supported"],[v["ranked"][b]["120"]["top20"] for b in ARMS],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("scratch",type=Path)
    score(p.parse_args().scratch)

