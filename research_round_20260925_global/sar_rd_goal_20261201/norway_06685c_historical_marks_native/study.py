"""Verify an actual dated public civil chart and compare reference-projected native RD with old held alerts."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
BLIND = BASE/"norway_06685c_blind_OS_CFAR"
RETENTION = BASE/"norway_06685c_blind_hydrographic_retention"
MATCHED = BASE/"norway_06685c_hydrographic_matched_water"
HYDRO = BASE/"norway_06685c_hydrographic_echo_transfer"
MARKS = BASE/"norway_06685c_chart_controls"
JOIN = BASE/"norway_06685c_blind_chart_match"
ARCHIVE = ("https://www.kystverket.no/contentassets/16cc4e376f04416aae83c3c5e15dd571/2024/"
           "merkeliste-troms-og-finnmark-pr.-05.01.2024.pdf")
MARKHASH = "4cce63bbd8dffa69078b8416e0300673574a6008852903cf48df0db300260555"
CLASS = {"Stang":"SG - Stang", "Varde":"VA - Varde", "Båke":"BK - Båke", "Jernsøyle":"JS - Jernsøyle"}
TOLERANCES = {"main":(2,1), "sensitivity":(4,2)}
RADII = (120,200,240)
Z_OFF = np.array([0.,5.,15.])


def sha(body):
    return sha256(body).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(name,data):
    p=HERE/name
    b=(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    if p.exists() and p.read_bytes()!=b:
        raise ValueError("Immutable experiment receipt differs")
    if not p.exists():
        p.write_bytes(b)
    return sha(b)


def archive_rows(hydro):
    b, source = hydro["get"](ARCHIVE,400000)
    if len(b)!=201076 or sha(b)!=MARKHASH or not b.startswith(b"%PDF"):
        raise ValueError("January 2024 author's archive bytes changed")
    t=subprocess.run(["pdftotext","-layout","-enc","UTF-8","-","-"],input=b,check=True,capture_output=True).stdout.decode()
    pages=[p for p in t.split("\f") if p.strip()]
    if len(pages)!=18 or sum("5. jan. 2024" in p for p in pages)!=17:
        raise ValueError("Original pagination/date could not be verified")
    fields=Counter()
    marks=[]
    pair=re.compile(r"(?<![\d,])(\d{2},\d{3,})\s+(\d{2},\d{3,})(?![\d,])")
    for i,page in enumerate(pages[1:],2):
        lines=page.splitlines()
        header=next(f for f in lines if all(k in f for k in ("Klasse","Område","Status","Eier","Lengdegrad")))
        start,end=header.index("Klasse"),header.index("Område")
        left,right=header.index("Status"),header.index("Eier")
        for line in lines:
            pos=pair.search(line)
            if pos is None:
                continue
            lat,lon=(float(x.replace(",",".")) for x in pos.groups())
            if not 69.88<=lat<=70.48 or not 21.23<=lon<=23.77:
                continue
            typ=line[start:end].strip()
            op=line[left:right].strip()
            fields[typ]+=1
            if typ in CLASS and op=="Operativ":
                code=re.search(r"\b\d{5}M\b",line)
                if code is None:
                    raise ValueError("Fixed archive row lacks its exact original mark identifier")
                marks.append((code.group(),CLASS[typ],lon,lat,i))
    if fields!=dict(Stang=75,Stake=4,Varde=4,Båke=1) or len(marks)!=80 or (
            len({x[0] for x in marks})!=len(marks)):
        raise ValueError("Original broad archival point admission could not be verified")
    return marks,dict(website=source,publication_date="2024-01-05",total_pages=18,bounded_rows_by_class=dict(fields),
                      regional_operational_fixed_records=len(marks))


def admit(rows, detector, fixed):
    proj=detector["P"]["FORWARD"]
    cells={g:{tuple(x):int(s) for x,s in zip(r[0],r[2])} for g,r in fixed.items()}
    marks=[]
    for code,tag,lon,lat,page in rows:
        x,y=proj.transform(lon,lat)
        c=int(x//250),int(y//250)
        windows={g:cells[g][c] for g in cells if c in cells[g]}
        if windows:
            marks.append(dict(code=code,tag=tag,coord=(lon,lat),xy=(x,y),windows=windows,original_pdf_page=page))
    return marks


def compare_register(now, historical):
    if not historical:
        return dict(pairs=0)
    distances=np.full((len(now),len(historical)),np.inf)
    for j,(tag,xy,groups) in enumerate(now):
        for i,m in enumerate(historical):
            if tag==m["tag"] and set(groups)&m["windows"].keys():
                distances[j,i]=np.linalg.norm(np.array(xy)-m["xy"])
    ii,jj=linear_sum_assignment(np.where(distances<=25,distances,1e6))
    values=[float(distances[i,j]) for i,j in zip(ii,jj) if distances[i,j]<=25]
    return dict(pairs=len(values),in_2024_archive_scope=len(historical),in_previous_live_scope=len(now),
                projected_distance_m_min_max=[min(values),max(values)] if values else None)


def summarize(mask, d):
    i,j=linear_sum_assignment(np.where(mask,d,1e6))
    return dict(alerts=int(mask.any(axis=1).sum()),marks=int(mask.any(axis=0).sum()),
                pairs=int(mask.sum()),one_to_one=int(mask[i,j].sum()))


def assess(detector, hydro, datum, gauges, raw, marks, geo, data, fixed, retained):
    distances=np.full((len(raw),len(marks)),np.inf)
    same_window=np.zeros(distances.shape,dtype=bool)
    fits={name:{variant:np.zeros(distances.shape,dtype=bool) for variant in TOLERANCES}
          for name in ("EGM96","HREF_tide")}
    src=detector["S"]
    prod=data["production"]
    memo={}
    for i,(_,g,first,fr,lr,x,y) in enumerate(raw):
        cfg=geo[g]
        h=data["packets"][g][0]
        origin=fixed[g][-1][0 if g==30 else 1]
        dr=src.C/(2*src.FS)
        for j,m in enumerate(marks):
            if g not in m["windows"]:
                continue
            d=np.hypot(x-m["xy"][0],y-m["xy"][1])
            distances[i,j]=d
            if d>max(RADII):
                continue
            same_window[i,j]=first==m["windows"][g]
            k=g,first,j
            if k not in memo:
                ll=m["coord"]
                receive=cfg["times"][first:first+64]
                t_abs=src.SOURCE.EPOCH.timestamp()+receive.mean()
                datums=dict(EGM96=float(detector["CORE"]["altitude"](cfg["heights"],*ll)),
                            HREF_tide=float(datum.transform(*ll,0.,errcheck=True)[2])+hydro["tide_at"](gauges,ll,t_abs)[0])
                freq={}
                for kind,z in datums.items():
                    targets=src.GEO.xyz(np.full(3,ll[0]),np.full(3,ll[1]),z+Z_OFF)
                    trials=[]
                    for tx in cfg["aperture"][0]:
                        t=tx[first:first+64]
                        dt=t-t.mean()
                        distance,_=src.GEO.two_way(prod["orbit"],targets,t)
                        f=(-2*prod["carrier"]/src.C)*(distance@dt)/(dt@dt)
                        x_rd=(distance.mean(axis=-1)-origin)/dr
                        if x_rd.min()<4 or x_rd.max()+4>=20313:
                            raise ValueError("Marker projected outside measured guarded RD array")
                        trials.extend(zip(x_rd,(f*h["pri"]+.5)*64))
                    freq[kind]=trials
                memo[k]=freq
            for kind,first_guess in memo[k].items():
                for variant,(range_tol,freq_tol) in TOLERANCES.items():
                    fits[kind][variant][i,j]=any(abs(lr-r)<=range_tol and abs((fr-f+32)%64-32)<=freq_tol for r,f in first_guess)
    by_select={}
    for name,select in (("original_all",np.ones(len(raw),bool)),("hydro_retained",retained)):
        by_radius={}
        for radius in RADII:
            nearby=(distances<=radius)&select[:,None]
            intersect={kind:{variant:dict(any_original_alert_window=summarize(nearby&test,distances),
                                         also_same_mark_registered_window=summarize(nearby&test&same_window,distances))
                             for variant,test in criteria.items()} for kind,criteria in fits.items()}
            by_radius[radius]=dict(ground_proximity=summarize(nearby,distances),native_compatibility=intersect)
        by_select[name]=by_radius
    return by_select


def run(cache):
    detector=runpy.run_path(str(BLIND/"detect.py"))
    retention=runpy.run_path(str(RETENTION/"study.py"))
    matched=runpy.run_path(str(MATCHED/"study.py"))
    hydro=runpy.run_path(str(HYDRO/"study.py"))
    chart=runpy.run_path(str(MARKS/"check_historic_controls.py"))
    prior_join=runpy.run_path(str(JOIN/"replay_match.py"))
    raw_prior=read(BLIND/"blind.json")
    last=read(RETENTION/"audit.json")
    match_prior=read(MATCHED/"audit.json")
    match_lock=read(MATCHED/"prelock.json")
    eligible=cache.resolve(strict=True)
    if eligible.name!="private" or eligible.parent.name!="norway_rd_search":
        raise ValueError("Use approved ordinary named public source")
    src=detector["S"]
    original=src.SOURCE.read
    emod=match_prior["EMODnet_actual_chart_receipt"]

    def get(url,*a,**k):
        try:
            body,r=detector["retry"](original,url,*a,**k)
        except ValueError as error:
            if url!=emod["url"] or not any(str(error).endswith(f"({v})") for v in (502,503,504)):
                raise
            body,r=detector["retry"](original,url,*a,**(k|{"params":k["params"]|{"transport_check":"dec06"}}))
        if url==emod["url"] and r["sha256"]!=emod["sha256"]:
            raise ValueError("Exact historical chart raster unavailable")
        return body,r

    labels,pdf=archive_rows(hydro)
    with TemporaryDirectory(prefix="norway_mark_height_") as folder:
        gauges,g_receipt=hydro["read_tide"]()
        datum,datum_receipt=hydro["height_model"](Path(folder)/"href.tif")
        if [g_receipt["sha256"],datum_receipt["sha256"]]!=match_lock["public_hydrographic_sources"]:
            raise ValueError("Known official hydrography differs")
        with patch.object(src.SOURCE,"read",get):
            data,geo,proof,_=detector["geometry"]()
            prod=data["production"]
            fixed={g:detector["lock_windows"](geo[g],prod) for g in src.GROUPS}
            for g,(ids,_,starts,*_) in fixed.items():
                raw_code=np.column_stack((ids,starts)).astype("<i8").tobytes()
                if sha(raw_code)!=match_lock["window_support_only_sha256"][str(g)]:
                    raise ValueError("Fixed common acquisition water apertures changed")
            marks=admit(labels,detector,fixed)
            alive=prior_join["load_marks"](chart,read(MARKS/"receipt.json"),detector,eligible,
                                           {g:set(map(tuple,b[0])) for g,b in fixed.items()})
            join=compare_register(alive[0],marks)
            locking=write("prelock.json",dict(protocol_sha256=sha((HERE/"PROTOCOL.md").read_bytes()),
                study_executable_sha256=sha(Path(__file__).read_bytes()),prior_historical_alerts_sha256=
                    sha((RETENTION/"audit.json").read_bytes()),archive_source_sha256=pdf["website"]["sha256"],
                archive_fixed_marks_in_old_blind_domain=len(marks),preexisting_dated_live_cohort=join,
                date_window_plan_sha256=sha(json.dumps(marks,sort_keys=True,separators=(",",":")).encode()),
                previous_wave_data_opened=False))
            print(f"Dated operational archival marks verified and committed, n={len(marks)}.",flush=True)
            raw=[]
            sig={}
            for g in src.GROUPS:
                packet=data["packets"][g][0]
                inventory,_=detector["inventory"](g)
                rc,r=detector["range_data"](eligible,g,packet,inventory)
                a,_,_=detector["detect_group"](g,geo[g],prod,packet,rc)
                del rc
                if r["ordered_group_sha256"]!=raw_prior["public_group_physics_and_source"][str(g)]["source"]["ordered_group_sha256"]:
                    raise ValueError("Registered ordinary source SHA differs")
                sig[g]=r["ordered_group_sha256"]
                raw.extend(a)
        final,counters=detector["dedup"](raw)
        if counters!=raw_prior["dedup"] or sha(np.asarray(final,dtype="<f8").tobytes())!=raw_prior["anonymous_blind_alert_commitment"]:
            raise ValueError("Old alert array failed authoritative measured commitment")
        print("All 512 waveform hashes and 2,686-alert native array commitment reproduced before new tests.",flush=True)
        scored={}
        for g in src.GROUPS:
            scored.update(retention["bounds_for_alarms"](matched,hydro,detector,geo,data,prod,fixed[g],g,
                                                        [r for r in raw if r[1]==g],gauges,datum))
        retained=np.array([all(scored[r][k] for k in ("same_range_bin","same_folded_doppler_bin","passes_requested_Q")) for r in final])
        if int(retained.sum())!=last["historical_final"]["fully_retained_same_bin_at_recounted_original_Q"]:
            raise ValueError("Historical hydrographic retention did not reproduce")
        observations=assess(detector,hydro,datum,gauges,final,marks,geo,data,fixed,retained)
        response=dict(prelock_sha256=locking,historical_archive=pdf,archival_controls_known=len(marks),
            controls_per_group={g:sum(g in m["windows"] for m in marks) for g in src.GROUPS},
            historical_scope_by_class=dict(Counter(m["tag"] for m in marks)),
            old_current_register_receipt=alive[3],old_current_register_comparison=join,observed=observations,
            measured_original_alert_count=len(final),hydro_retained_alert_count=int(retained.sum()),
            raw_exact_burst_sha256=sig,geometry_bytes=sum(q["bytes"] for q in proof),new_peak_search=False,
            original_payload_writes=False,absolute_scatterer_identity_confirmed=False,formal_confirmation_scored=False)
        write("audit.json",response)
        print(json.dumps({"archival_controls":len(marks),"agreement":join,"observations":observations},sort_keys=True),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("ordinary_RFInject_cache",type=Path)
    run(p.parse_args().ordinary_RFInject_cache)
