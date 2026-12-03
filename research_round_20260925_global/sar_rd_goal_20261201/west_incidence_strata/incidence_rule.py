"""Replay a July-locked, public radar incidence adjustment on ordinary West candidates."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
import requests
from scipy.interpolate import RegularGridInterpolator

HERE=Path(__file__).resolve().parent
PUBLIC=HERE.parent
sys.path[:0]=[str(PUBLIC/"west_grd_tile_recovery"),str(PUBLIC/"west_grd_novelty")]
from study_edge import (EARLY,EXPECTED_TRAIN_AND_LOCK,LATE,MODES,RETRO,SCOPES,ORIGINAL_HIGH,
                        audit,earlier_score,points,rank_inputs,read_calls,references,scene_for,sphere,two_dates)
from raster import ANNOTATION_LIMIT,RasterGeometry,inverse_utm,ordinary_file,public_asset

ARMS=("base","coast","coverage","actual","scrambled")
DELTA=(-1.,-.5,-.25,0.,.25,.5,1.)
BREAKS=(34.,40.)
OLD_STRICT=-.6399296522140503


def read_geometry(asset, archive):
    product=asset["product"]
    url=public_asset(asset["annotation"],product,"annotation/iw-vh.xml")
    cache=ordinary_file(archive/product/"vh.xml")
    if cache is not None:
        if not 0<cache.stat().st_size<=ANNOTATION_LIMIT:
            raise ValueError("Invalid local public annotation size")
        raw=cache.read_bytes()
        remote=0
    else:
        with requests.Session() as session:
            session.trust_env=False
            with session.get(url,headers={"Accept-Encoding":"identity"},stream=True,timeout=(8,20)) as response:
                response.raise_for_status()
                size=int(response.headers["Content-Length"])
                if not 0<size<=ANNOTATION_LIMIT or response.url!=url:
                    raise ValueError("Unexpected public annotation endpoint or size")
                raw=response.raw.read(size)
        if len(raw)!=size:
            raise ValueError("Public annotation response was truncated")
        remote=len(raw)
    root=ET.fromstring(raw)
    mission=root.findtext(".//adsHeader/missionId")
    abstract_time=(root.findtext(".//adsHeader/startTime") or "")[:19].replace("-","").replace(":","")
    orbit=int(root.findtext(".//adsHeader/absoluteOrbitNumber") or "-1")
    fields=product.split("_")
    if (mission!=fields[0] or abstract_time!=fields[4] or orbit!=int(fields[6])
            or root.findtext(".//productInformation/pass","").upper()!="DESCENDING"):
        raise ValueError("Native annotation identity disagrees with the current acquisition")
    raster=RasterGeometry(raw)
    geo=sorted((int(p.findtext("line")),int(p.findtext("pixel")),float(p.findtext("incidenceAngle")))
               for p in root.findall(".//geolocationGridPoint"))
    rows,cols=np.meshgrid(raster.rows,raster.cols,indexing="ij")
    incidence=np.asarray(geo,dtype=float)
    if not np.array_equal(incidence[:,:2],np.column_stack((rows.ravel(),cols.ravel()))):
        raise ValueError("Lengths of native geometry and incidence grids disagree")
    degrees=incidence[:,2].reshape(rows.shape)
    if not np.isfinite(degrees).all() or degrees.min()<20 or degrees.max()>55:
        raise ValueError("Invalid native incidence angles")
    read=RegularGridInterpolator((raster.rows,raster.cols),degrees,bounds_error=False)
    return raster,read,dict(product=product,public_xml_bytes=remote,annotation_sha256=sha256(raw).hexdigest(),
                           source=url,public_native_grid_nodes=len(incidence))


def scramble(actual, xy, band, score):
    placed=actual.copy()
    indexes=np.arange(len(placed))
    donors=indexes.copy()
    for water in np.unique(band):
        eligible=indexes[(band==water) & np.isfinite(actual)]
        order=eligible[np.argsort(score[eligible],kind="stable")]
        for part in np.array_split(order,10):
            if len(part)<2:
                continue
            geographical=part[np.lexsort((xy[part,1],xy[part,0]))]
            partner=np.roll(geographical,len(part)//2)
            placed[geographical]=actual[partner]
            donors[geographical]=partner
    np.testing.assert_array_equal(np.isfinite(placed),np.isfinite(actual))
    distances=np.linalg.norm(xy[donors]-xy,axis=1)
    use=np.isfinite(actual)
    return placed,dict(candidates_moved=int((donors!=indexes).sum()),
                       median_donor_distance_m=float(np.median(distances[use])) if use.any() else None,
                       donors_at_least_5km=int((distances>=5000.).sum()))


def read_scope(data, project, day, scope, raster, draw):
    calls,zone,origin=read_calls(data,project,day,scope)
    yy,xx=calls[:,1:].T
    xy=origin+20*np.column_stack((xx+.5,-yy-.5))
    key="calibration" if day in EARLY else "full_supported" if scope=="full" else "external_supported"
    src=audit.ordinary(data/"coastal_working_point"/f"{day}_{key}.npz")
    with np.load(src,allow_pickle=False) as store:
        np.testing.assert_array_equal(store["score"],calls[:,0])
        np.testing.assert_array_equal(store["coordinates"],calls[:,1:])
        region=store["band"]
    rc=raster.pixel(inverse_utm(xy,zone))
    angle=np.full(len(calls),np.nan)
    valid=np.isfinite(rc).all(axis=1)
    angle[valid]=draw(rc[valid])
    valid=np.isfinite(angle)
    sham,receipt=scramble(angle,xy,region,calls[:,0])
    geo=lambda a: np.where(valid,np.clip((a-37.5)/9.,-1.,1.),0.)
    signals=dict(base=np.zeros(len(calls)),coast=valid&(region==1),
                 coverage=valid,actual=geo(angle),scrambled=geo(sham))
    high=calls[:,0]>=ORIGINAL_HIGH
    stamp=dict(candidates=len(calls),measured=int(valid.sum()),raw_high=int(high.sum()),
               measured_raw_high=int((valid&high).sum()),**receipt)
    return calls,origin,region,angle,signals,stamp


def build_graph(record,data,project,day,scope):
    calls,origin,*_=record
    if day in EARLY:
        sys.path.insert(0,str(project))
        from score_ground import mark_scene
        truth,grid=references(project,data,day)
        xy=sphere(calls,grid)
        catalog=two_dates(project,xy)
        def emit(new):
            selected=~catalog
            marks,merged=mark_scene(truth,[(float(score),point,0) for score,point in
                                           zip(new[selected,0],xy[selected],strict=True)])
            assert not merged and len(marks)==int(selected.sum())
            return marks
        size=sum(k=="ship" for k,_ in truth)
    else:
        truth=audit.references(project,data,day,origin)[scope]
        graph=scene_for(calls,truth,origin)
        catalog=two_dates(project,graph.positions)
        def emit(new):
            return graph.mark(new[~catalog])
        size=len(graph.ship_ids)
    return emit,size


def selected(trials,mode):
    ok=[x for x in trials if x[mode] is not None]
    if not ok:
        return dict(strength=0.,point=None)

    def key(x):
        tp,fp=x[mode]["tp"],x[mode]["fp"]
        tiebreak=abs(x["strength"]),x["strength"]
        return (-tp,fp,*tiebreak) if mode=="cal_strict" else (fp,-tp,*tiebreak)

    best=min(ok,key=key)
    return dict(strength=best["strength"],point=best[mode])


def recalc(records, scorers, arm, amount):
    result={}
    for day,record in records.items():
        calls=record[0].copy()
        calls[:,0]+=amount*record[4][arm]
        result[day]=scorers[day][0](calls)
    return result


def baseline_strata(record, scorer, catalogue_strict):
    calls,_,region,incidence,*_=record
    stats={}
    for score,role,_,index in scorer[0](calls):
        if score<ORIGINAL_HIGH:
            break
        band=int(np.digitize(incidence[index],BREAKS)) if np.isfinite(incidence[index]) else -1
        location=f"coast{int(region[index])}_angle{band}"
        for m,ok in (("original_high",True),("original_strict",score>=OLD_STRICT),
                     ("catalogue_strict",score>=catalogue_strict)):
            if ok:
                stats.setdefault(m,{}).setdefault(location,Counter())[role]+=1
    return stats


def record_json(path,body,check=False):
    file=HERE/path
    serialized=json.dumps(body,indent=2,allow_nan=False)+"\n"
    if check:
        assert file.read_text(encoding="utf8")==serialized
    else:
        file.write_text(serialized,encoding="utf8")
    return sha256(file.read_bytes()).hexdigest()


def run(data,project,archive,check=False):
    sources=audit.read(PUBLIC/"west_grd_novelty"/"sources.json")
    days = (*EARLY,*LATE)
    with ThreadPoolExecutor(max_workers=2) as workers:
        geometry={d:workers.submit(read_geometry,sources[d]["groups"][2][0],archive) for d in days}
        geo={d:future.result() for d,future in geometry.items()}
    raw={scope:{d:read_scope(data,project,d,scope,*geo[d][:2])
             for d in (days if scope=="full" else LATE)} for scope in SCOPES}
    early={d:raw["full"][d] for d in EARLY}
    calibrate={d:build_graph(v,data,project,d,"full") for d,v in early.items()}
    n,area=EXPECTED_TRAIN_AND_LOCK
    assert sum(k[1] for k in calibrate.values())==n
    old=audit.read(PUBLIC/"west_grd_tile_recovery"/"lock.json")["locked"]["catalogue"]
    views={}
    for arm in ARMS:
        values=(0.,) if arm=="base" else DELTA
        trials=[]
        for amount in values:
            got=rank_inputs(recalc(early,calibrate,arm,amount))
            trials.append(dict(strength=amount,**points(got,n,area,MODES)))
        views[arm]=dict(trials=trials,selected={m:selected(trials,m) for m in MODES})
    if views["base"]["selected"]!=old:
        raise ValueError("Prior ordinary catalogue calibration did not replay exactly")
    lock=record_json("lock.json",dict(only_july_fit_or_threshold_selection=True,retrained_detector=False,
                    arms=views,geometry={d:geo[d][-1] for d in EARLY},
                    scope_coverage={d:early[d][-1] for d in EARLY}),check)
    scopes={}
    assert all(d not in calibrate for d in LATE)
    prior=audit.read(PUBLIC/"west_grd_tile_recovery"/"results.json")["scopes"]
    for scope,(area,n) in SCOPES.items():
        late={d:raw[scope][d] for d in LATE}
        scorers={d:build_graph(v,data,project,d,scope) for d,v in late.items()}
        assert sum(v[1] for v in scorers.values())==n
        arms={}
        for arm in ARMS:
            locked,curves={},{}
            for m,v in views[arm]["selected"].items():
                q=rank_inputs(recalc(late,scorers,arm,v["strength"]))
                locked[m]=earlier_score.snapshot(q,v["point"]["threshold"] if v["point"] else None,n,area)
                curves[m]=points(q,n,area,RETRO)
            arms[arm]=dict(locked=locked,same_late_recall_and_area=curves)
        assert arms["base"]["locked"]==prior[scope]["methods"]["catalogue"]["locked"]
        scopes[scope]=dict(methods=arms,coverage={d:v[-1] for d,v in late.items()},
                           fixed_old_cut_strata={d:baseline_strata(late[d],scorers[d],
                               views["base"]["selected"]["cal_strict"]["point"]["threshold"]) for d in LATE})
    return dict(scopes=scopes,lock_sha256=lock,formal_confirmation_scored=False,
                geometry={d:geo[d][-1] for d in days},
                actual_public_xml_bytes=sum(x[-1]["public_xml_bytes"] for x in geo.values()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("project",type=Path)
    p.add_argument("archive",type=Path)
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    record_json("results.json",run(a.data,a.project,a.archive,a.check), a.check)

