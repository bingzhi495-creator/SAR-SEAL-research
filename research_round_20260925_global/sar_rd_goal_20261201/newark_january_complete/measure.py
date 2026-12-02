"""Compare archives and repeat the frozen anonymous short-aperture associations."""
from collections import Counter
import csv
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import io
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
from shapely.geometry import Point, shape
import zstandard

from archive import HERE, DATA, BASE, PREFIX, KNOWN, TOTAL, digests

SEARCH = HERE.parent / "newark_january_search"
REFERENCE = HERE.parent / "newark_january_reference"
OLD = BASE / SEARCH.name
REFDATA = BASE / REFERENCE.name / "private"
sys.path[:0] = [str(SEARCH), str(REFERENCE), "E:/SAR/seal/research_notes/sar_rd_goal_20261201/tools_local"]
import score
from pyproj import Geod, Transformer

def module_at(name, path):
    spec = spec_from_file_location(name, path)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

# The previous coast already fixed civilian codes, conflicting-stamp exclusions and identity matching.
ROSTER = module_at("ordinary_roster", HERE.parent / "savannah_reference_complete" / "roster.py")
read = lambda path: json.loads(path.read_bytes())
GEOD = Geod(ellps="WGS84")
GATES = (20, 50, 120)

def clocks():
    radar = read(REFERENCE/"radar.json")
    start = pd.Timestamp(radar["start_utc"])
    first,last = [start+pd.Timedelta(seconds=s) for s in radar["tx_first_last_s"]]
    short = tuple(pd.Timestamp(s) for s in read(SEARCH/"plane.json")["first_mid_last_transmit_utc"])
    return {"full_aperture":(first,first+(last-first)/2,last), "short_aperture":short}, (first,last)

def stream(path, common, windows, full):
    low = min(v[1].floor("s") for v in windows.values())-pd.Timedelta(seconds=180)
    high = max(v[1].floor("s") for v in windows.values())+pd.Timedelta(seconds=180)
    lo,hi = [v.strftime("%Y-%m-%d %H:%M:%S") for v in (low,high)]
    x0,y0,x1,y1 = common.bounds
    dec = zstandard.ZstdDecompressor().decompressobj()
    records = []; collected = 0; rows = 0; total_bytes = 0; tail=b""; header=None
    earliest="9999";latest=""
    with path.open("rb") as f:
        params = zstandard.get_frame_parameters(f.read(18))
        f.seek(0)
        for buf in iter(lambda:f.read(2**20),b""):
            text=dec.decompress(buf);total_bytes+=len(text)
            text=tail+text
            if b"\n" not in text:
                tail=text
                continue
            lines,tail=text.rsplit(b"\n",1)
            parts=csv.reader(io.StringIO(lines.decode("utf-8-sig")))
            if header is None:
                header=next(parts)
                idx=[header.index(c) for c in ("mmsi","base_date_time","longitude","latitude","vessel_type")]
            for row in parts:
                assert len(row)==len(header)
                rows+=1; t=row[idx[1]]
                earliest=min(earliest,t);latest=max(latest,t)
                if t<lo or t>hi:
                    continue
                collected+=1
                x,y=float(row[idx[2]]),float(row[idx[3]])
                if x0-.04<=x<=x1+.04 and y0-.04<=y<=y1+.04:
                    code=ROSTER.navigation_class(int(row[idx[4]])) if row[idx[4]] else "unconfirmed"
                    records.append((row[idx[0]],pd.Timestamp(t,tz="UTC"),x,y,code))
    if full:
        assert dec.eof and not dec.unused_data and not tail.strip() and total_bytes==params.content_size
    else:
        assert not dec.eof
    assert earliest.startswith("2025-01-23") and latest.startswith("2025-01-23")
    return records, dict(complete_rows=rows,total_decompressed_bytes=total_bytes,declared_uncompressed_bytes=params.content_size,
                 eof=dec.eof,source_frame_has_checksum=params.has_checksum,trailing_bytes=len(tail),region_rows=len(records),
                 window_rows=collected,earliest_utc=earliest,latest_utc=latest)

def geometry():
    assert sha256((OLD/"water_blind.npz").read_bytes()).hexdigest()==score.LOCK
    with np.load(OLD/"plane_cache.npz") as z,patch.object(score.association,"DATA",OLD),patch.object(score.association,"HERE",SEARCH),patch.object(score.association,"LOCKS",{18:("","blind.json",score.LOCK)}):
        _,domain,fields,_,_=score.association.mesh(18,32618,(z["xyz"],z["basis"],float(z["spacing"])))
    common=shape(read(REFDATA/"newark/common_geometry.geojson"))
    prj,chart=score.intake.water(common)
    utm=Transformer.from_crs(4326,32618,always_xy=True).transform
    wet=lambda x,y:chart.covers(Point(prj(x,y)))
    inside=lambda x,y:domain.covers(Point(utm(x,y)))
    return common,wet,inside,fields

def hits(table,fields):
    refs=[row[0] for row in table.values() if row[2][3]]
    out={}
    for arm,arr in fields.items():
        ll=score.association.project(arr,32618,4326) if len(arr) else arr
        dist=np.empty((len(refs),len(ll)))
        for i,p in enumerate(refs):
            if len(ll):
                dist[i]=GEOD.inv(np.full(len(ll),p[0]),np.full(len(ll),p[1]),*ll.T)[2]
        out[arm]={str(g):score.association.counts(dist,g)["matched"] for g in GATES}
    return out

def main():
    archive=read(HERE/"archive.json")
    final=DATA/"20250123.csv.zst"
    assert digests(final)==(archive["whole_sha256"],archive["verified_whole_content_md5_base64"])
    assert final.stat().st_size==TOTAL and digests(PREFIX)[0]==KNOWN
    epochs,full=clocks()
    common,wet,inside,fields=geometry()
    p,small=stream(PREFIX,common,epochs,False)
    f,large=stream(final,common,epochs,True)
    assert set(p)<=set(f)
    old=read(SEARCH/"results.json")
    admission=read(REFERENCE/"references.json")
    populations={};tables={};old_check_count=0;changed=0
    for clock,times in epochs.items():
        before,_=ROSTER.qualify(p,times,full,common,wet,inside,clock)
        after,_=ROSTER.qualify(f,times,full,common,wet,inside,clock)
        populations[clock]={}
        for rule,bt in before.items():
            at=after[rule]
            scopes={}
            for idx,scope in enumerate(ROSTER.SCOPES):
                a={k for k,row in bt.items() if row[2][idx]}
                b={k for k,row in at.items() if row[2][idx]}
                moves=[GEOD.inv(*bt[k][0],*at[k][0])[2] for k in a&b]
                scopes[scope]=dict(prefix=len(a),complete=len(b),retained=len(a&b),added=len(b-a),removed=len(a-b),
                                   retained_displaced_count=sum(not np.array_equal(bt[k][0],at[k][0]) for k in a&b),
                                   retained_max_displacement_m=max(moves,default=None))
            populations[clock][rule]=scopes
            if clock=="short_aperture":
                assert [r["prefix"] for r in scopes.values()]==list(old["reference"][rule].values())
                prior=hits(bt,fields);daily=hits(at,fields)
                assert prior==old["matched_one_to_one"][rule]
                old_check_count+=len(fields)*len(GATES)
                changed+=sum(daily[arm][str(g)]!=prior[arm][str(g)] for arm in daily for g in GATES)
                tables[rule]=daily
            else:
                key="direct" if rule.startswith("direct") else rule[7:]
                assert [scopes[s]["prefix"] for s in ROSTER.SCOPES[:2]]==[admission["counts"][key][s] for s in ("nominal","water")]
    assert old_check_count==270
    output=dict(archive_sha256=archive["whole_sha256"],frozen_blind_sha256=score.LOCK,
        prefix=small,complete=large,prefix_rows_subset_of_full=True,exposure_clipped_km2=old["area_and_qa"]["exact_common_chart_clipped_geodesic_km2"],
        reference=populations,short_aperture_matches=tables,matched_tables_prefix_reproduced=old_check_count,changed_match_counts=changed,
        alarm_counts=old["number_alarms"],no_global_ship_census=True,precision=None,all_ship_recall=None,verified_false_alarm_density=None)
    (HERE/"results.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n",encoding="utf8")

if __name__=="__main__":
    main()
