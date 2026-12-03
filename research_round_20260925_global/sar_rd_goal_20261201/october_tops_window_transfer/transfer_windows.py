"""Check TOPS window selection by a fixed transfer to the measured October sea grid."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np
from scipy import ndimage
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
METHODS = ("all85", "common81", "middle16", "empirical16",
           "empirical_minus_prf", "empirical_plus_prf", "anchored16")
COUNT = 16
BUDGETS = (13, 56, 280)


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n",
                    encoding="utf8", newline="\n")


def anchor_centers(power, times, prf, slope):
    """Estimate a phase intercept on each half-range with the official sweep rate."""
    _, bins, ncol = power.shape
    phase = np.exp(2j * np.pi * (np.arange(bins) - bins//2) / bins)
    x = times - times.mean()
    centers, qual = [], []
    columns = np.arange(300, ncol-300, 11)
    for candidate in np.array_split(columns, 2):
        moments = []
        for i in range(len(x)):
            p = power[i][:, candidate].astype(float)
            moments.append(np.mean((phase @ p) / np.maximum(p.sum(axis=0), 1.e-20)))
        moment = np.asarray(moments) * np.exp(-2j*np.pi*slope*x/prf)
        avg = np.mean(moment)
        concentration = float(abs(avg) / max(np.mean(abs(moment)), 1.e-20))
        bias = float(np.angle(avg) * prf/(2*np.pi))
        residual = float(np.quantile(abs(np.angle(moment * np.exp(-2j*np.pi*bias/prf))), .9)*prf/(2*np.pi))
        centers.append(slope*x+bias)
        qual.append(dict(coherent_fraction=concentration, residual_p90_hz=residual, intercept_alias_hz=bias,
                         passes=concentration>=.3 and residual<=.22*prf))
    return np.asarray(centers) if all(q["passes"] for q in qual) else None, qual


def sample_power(power, freq, cols, pri):
    steps, nbins, nrange = power.shape
    i = np.arange(steps)
    r0 = np.floor(cols).astype(int)
    a = cols-r0
    valid = (r0>=0) & (r0<nrange-1)
    r = np.clip(r0, 0, nrange-2)
    signed = freq*pri*nbins+nbins/2
    k = np.floor(signed).astype(int)
    f = signed-k
    k0,k1 = k%nbins,(k+1)%nbins
    lo = (1-f)*power[i,k0,r] + f*power[i,k1,r]
    hi = (1-f)*power[i,k0,r+1] + f*power[i,k1,r+1]
    return (1-a)*lo+a*hi, valid


def average(y, valid, fallback):
    n = valid.sum(axis=1)
    out = (y*valid).sum(axis=1) / np.maximum(n,1)
    return np.where(n>0,out,fallback)


def best_windows(y, valid, distance, base):
    ids = np.argsort(np.where(valid,distance,np.inf),axis=1,kind="stable")[:,:COUNT]
    return average(np.take_along_axis(y,ids,axis=1),np.take_along_axis(valid,ids,axis=1),base)


def fields(xyz, power, clock, geo, orbit, guides, geometry):
    t = np.asarray(clock["centres_s"])
    pri = clock["pri_s"]
    q = xyz.reshape(-1,3)
    results = np.empty((len(METHODS),len(q)))
    counts = np.zeros(3,dtype="i8")
    common = slice(2,-2)
    for offset in range(0,len(q),384):
        read_slice = slice(offset,min(offset+384,len(q)))
        tau,f = geometry(q[read_slice],t,clock["rank_swst_s"],orbit,geo["carrier_hz"])
        r = (tau-geo["physical_range_origin_s"])*geo["fs"]
        values,valid = sample_power(power,f,r,pri)
        assert np.all(valid.any(axis=1))
        all85 = average(values,valid,0.)
        v, ok, c = values[:,common],valid[:,common],t[common]
        middle = average(v,ok,all85)
        fixed = best_windows(v,ok,abs(c[None,:]-c.mean()),all85)
        half = (np.mean(r,axis=1) < power.shape[2]/2).astype(int)
        for i,(center,shift) in enumerate(((guides[0],0.),(guides[0],-1/pri),
                                            (guides[0],1/pri),(guides[1],0.)),start=3):
            if center is None:
                results[i,read_slice] = all85
            else:
                distance = abs(f[:,common]-center[half]-shift)
                results[i,read_slice] = best_windows(v,ok,distance,all85)
        results[:3, read_slice] = (all85,middle,fixed)
        n = ok.sum(axis=1)
        counts += (len(n),np.count_nonzero(n<COUNT),np.count_nonzero(n==0))
    y = results.reshape(len(METHODS),*xyz.shape[:2]).mean(axis=1)
    return y,dict(zip(("original_subpoints","common_fewer_than_16","common_no_range_support"),counts.tolist()))


def build(project,data,work):
    from shapely.geometry import shape
    from shapely.ops import unary_union
    from search import domain_geometry,ring_sum,score_grid,suppress
    sys.path.insert(0,str(PUBLIC/"norway_beam_window_gate"))
    from gate import guide
    sys.path.insert(0,str(PUBLIC/"norway_aperture_compare"))
    from projector import geometry as calculate_geometry, C
    path = project/"october_independent_pass"
    sys.path.insert(0,str(path))
    from map_pass import roster,centres,geo,read_orbit
    sys.path.insert(0,str(PUBLIC/"finnish_independent_sea"))
    from blind import frozen_models, neural_peaks

    root = data/"october_independent_pass/private"
    instrument_dir = data/"october_echo_intake/private"
    xml_paths = sorted(root.glob("official_xml/*/annotation_vv.xml"))
    orbit_name = read(path/"geocheck.json")["orbit_product"]
    orbit = read_orbit(root/orbit_name)
    old = read(path/"domain.json")
    historical_classic = read(path/"classical.json")["methods"]["rd_z4"]["alarms"]
    prior,models,old_cutoffs = frozen_models(project,data)
    models = {"sea_background":models["sea_background"]}
    source_threshold = old_cutoffs["sea_background_rd"]["source"]
    mapping, ocean = roster()
    peaks, domains, groups = defaultdict(list), {}, {}
    clocks = {}
    n_core = 0
    for record in old["parts"]:
        g = record["group"]
        raw = instrument_dir if g==1 else instrument_dir/"groups"/str(g)
        packets = read(raw/"timing.json")
        clock = read(raw/f"power_clock_{g}.json")
        assert len(clock["centres_s"])==85
        power = np.load(raw/f"power_{g}.npy",mmap_mode="r",allow_pickle=False)
        part0 = next(xml for xml in xml_paths if record["parts"][0]["suffix"]==xml.parent.name[-4:])
        config = geo(packets,part0,part0.parent/"manifest.safe")
        xml = root/(config["instrument_model"]+"_instrument.xml")
        node, = (n for n in ET.parse(xml).iter("swathParams") if n.findtext("swath")=="IW3")
        speed = float(node.findtext("radarParams/azimuthSteeringRate"))
        clocks[g] = clock["rank_swst_s"]
        times = np.asarray(clock["centres_s"])[2:-2]
        prf = 1/clock["pri_s"]
        expected = 2*config["carrier_hz"]/C*np.median(np.linalg.norm(orbit(times,1),axis=1))*np.deg2rad(speed)
        empirical_detail = None
        try:
            empirical,empirical_detail = guide(power[2:-2],times,prf)
        except ValueError as exc:
            if str(exc) != "Measured spectral-center trend does not support a physical gate":
                raise
            empirical = None
        anchored, anchored_detail = anchor_centers(power[2:-2],times,prf,expected)
        info = dict(official_absolute_rate_hz_s=float(expected), official_speed_deg_s=speed,
                    empirical=empirical_detail, empirical_used=empirical is not None,
                    anchored=anchored_detail, anchored_used=anchored is not None, parts={})
        pieces = []
        poly = shape(mapping[g]["geometry"])
        water = poly.intersection(ocean)
        for i,item in enumerate(sorted(record["parts"],key=lambda x:x["suffix"])):
            key = item["suffix"]
            annotation, = (p for p in xml_paths if p.parent.name[-4:]==key)
            source = root/str(g)/f"sea_{key}.npz"
            with np.load(source,allow_pickle=False) as z:
                mask, rd, fo = z["mask"],z["power"],z["reference"]
                xy = np.full((*mask.shape,2),np.nan)
                xy[mask]=z["xy"]
            mask_geo,xyz,_,_ = centres(annotation,poly,water,12,intensity_reader=lambda _, y, x:np.ones((len(y),len(x))))
            assert mask_geo.shape==mask.shape and mask_geo[mask].all()
            config = geo(packets,annotation,annotation.parent/"manifest.safe")
            out,counts = fields(xyz[:,mask[mask_geo]],power,clock,config,orbit,(empirical,anchored),calculate_geometry)
            np.testing.assert_allclose(out[0],rd[mask],rtol=2.e-12,atol=0.)
            count=ring_sum(mask.astype("i4"))
            core=ndimage.binary_erosion(mask,structure=np.ones((3,3))) & (count>=100)
            assert int(core.sum())==item["searched_cells"]
            n_core+=int(core.sum())
            ground,_=domain_geometry(xy,core)
            pieces.append(ground)
            focus=score_grid(fo,mask,core,count)[core]
            info["parts"][key]=dict(window_support=counts,correlation_with_focused={})
            for method,y in zip(METHODS,out):
                array=np.full(mask.shape,np.nan)
                array[mask]=y
                score=score_grid(array,mask,core,count)
                info["parts"][key]["correlation_with_focused"][method]=float(spearmanr(score[core],focus).statistic)
                loc=core & (score>0) & (score==ndimage.maximum_filter(score,3,mode="constant",cval=-np.inf))
                name="contrast_"+method
                peaks[name].extend((name,float(score[a,b]),g,i,int(a),int(b),*xy[a,b]) for a,b in zip(*np.nonzero(loc)))
                for name, rows in neural_peaks(array,core,xy,models,prior,i,g,method):
                    peaks[name].extend(rows)
        domain=unary_union(pieces)
        assert abs(domain.area/1e6-record["group_union_km2"])<1.e-6
        domains[g]=domain
        groups[g]=info
        print(g, "empirical", info["empirical_used"], "anchored", info["anchored_used"], flush=True)
    area=unary_union(list(domains.values())).area/1.e6
    assert n_core==old["summed_searched_native_cells"] and abs(area-old["combined_exposure_km2"])<1.e-6
    result, locations={},{}
    for name, candidates in peaks.items():
        ordered=suppress(candidates)
        t=4. if name.startswith("contrast_") else source_threshold
        refs={str(n):ordered[:n] for n in BUDGETS}
        refs["threshold"]=[q for q in ordered if q[1]>=t]
        refs["all_peaks"]=ordered
        result[name]={k:len(a) for k,a in refs.items()}
        locations[name]={k:np.array([[z[2],*z[-2:]] for z in a],dtype=float).reshape(-1,3) for k,a in refs.items()}
    assert result["contrast_all85"]["threshold"]==historical_classic
    save(work/"lock.json",dict(physical_input_groups=old["groups"],assigned_workpoints=BUDGETS,
         area_km2=area,core_cells=n_core,groups=groups,thresholds=dict(contrast=4.,sea_background=source_threshold),
         report_counts=result,geometry_matches_original=True,reference_used_in_mapping=False,
         protocol_sha256=sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),formal_confirmation_scored=False))
    return locations,domains,orbit,clocks,config["carrier_hz"]


def score_historical(project,data,work,locations,domains,orbit,clocks,carrier):
    from associate import associate
    from pyproj import Transformer
    sys.path.insert(0,str(PUBLIC/"october_motion_diagnostic"))
    from physical import slope,make_site
    from score import collect,read_instrument,references

    binding=(work/"lock.json").read_bytes()
    assert not json.loads(binding)["reference_used_in_mapping"]
    inst=read_instrument(data/"october_focus_reference/private/matched_bursts.geojson",domains.keys())
    observed,crc,rows=collect(data/"independent_pass_inventory/catalog_cache/aisdk-2024-10-26.zip",[t for _,t in inst.values()])
    wgs=Transformer.from_crs(4326,3035,always_xy=True).transform
    ground,cohort=references(observed,inst,domains,wgs)
    old=read(project/"october_reference_scoring/results.json")
    assert cohort==old["cohort"] and crc==old["day_archive_crc32"] and rows==old["rows_streamed"]
    apparent={}
    for name,contacts in ground.items():
        apparent[name]={}
        for g,xy in contacts.items():
            epoch=inst[g][1]
            motion,_=slope(observed[name],epoch)
            assert motion is not None
            s=make_site(g,epoch,xy,motion[0],orbit,clocks[g],carrier)
            apparent[name][g]=s.project_delta(s.delta(s.en))
    sets={"ground":ground,"apparent":apparent}
    answers={}
    for name, points in locations.items():
        answers[name]={}
        for point, alerts in points.items():
            answers[name][point]=dict(alarms=len(alerts),matches={
                reference:{str(r):len(associate(alerts,cohort,r)[0]) for r in (120,200,240)}
                for reference,cohort in sets.items()
            })
    save(work/"results.json",dict(ground_reference=len(ground),cohort=cohort,apparent_reference=len(apparent),
                                  working_points=answers,formal_confirmation_scored=False,
                                  whole_sea_precision=None,whole_sea_true_false_alarm_rate=None,
                                  lock_sha256=sha256(binding).hexdigest()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("data",type=Path)
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    names=("lock.json","results.json")
    if not args.verify and any((HERE/name).exists() for name in names):
        raise FileExistsError("Existing fixed historical experiment")
    os.environ["SAR_RD_RESEARCH_ROOT"]=str(args.project)
    os.environ["SAR_RD_DATA_ROOT"]=str(args.data)
    sys.path.insert(0,str(args.project/"denmark_rd_blind_search"))
    with TemporaryDirectory(prefix="october_tops_transfer_",dir=args.data) as t:
        work=Path(t)
        outputs=build(args.project,args.data,work)
        print("October TOPS working points written before historical AIS.",flush=True)
        score_historical(args.project,args.data,work,*outputs)
        if args.verify:
            digests={}
            for name in names:
                payload=(work/name).read_bytes()
                if payload!=(HERE/name).read_bytes():
                    raise ValueError(f"Independent repeat differs in {name}")
                digests[name]=sha256(payload).hexdigest()
            save(HERE/"verification.json",dict(byte_exact=digests,formal_confirmation_scored=False))
        else:
            for name in names:
                (work/name).replace(HERE/name)


if __name__=="__main__":
    main()
