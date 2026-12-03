"""Fuse two historical physical observations with a prior frozen West workpoint."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
READ_FLOOR = -1.70
CAP = 16 << 20
TILES = frozenset(("N59E004","N59E005","N59E006","N60E005","N07E003","N06E004","N07E004","N06E005"))
WIDTHS = (0.,.25,.5,1.,2.,8.)
ARMS = ("joint","joint_rotated_peaks","joint_shifted_coherence","repeat_only","coherence_only")
NAMES = ("explicit_nonship","unmatched","duplicate","ignored","tp")
NEIGHBOR = np.array([(y,x) for y in (-1,0,1) for x in (-1,0,1)],dtype=int)
SIDES = np.arange(9)!=4


def conjunction(values, coherence):
    seen = np.isfinite(values).all(-1)&np.isfinite(coherence).all(axis=(1,2))
    strong = (values[:,:2]>=8.).all(-1)
    local, displaced = ((coherence[:,:,4]>=10.) &
        (coherence[:,:,4]-np.median(coherence[:,:,SIDES],axis=-1)>=2.)).T
    repeat = strong&(values[:,2]<=60.)
    rotated = strong&(values[:,3]<=60.)
    flags = dict(zip(ARMS,(repeat&local,rotated&local,repeat&displaced,repeat,local),strict=True))
    for flag in flags.values():
        flag &= seen
    return seen,flags


def read_history_tiles(data, ordinary, day, points, source, common, reread):
    from raster_fast import FastGRD

    def extract(asset):
        reader = FastGRD(asset["product"],asset["measurement"],asset["annotation"],source["zone"],
                         ordinary,fetch=True,max_network_bytes=CAP)
        power = reader.points(points)
        return power, {"product":asset["product"],"bytes":reader.network_bytes,
                       "finite_grid_pts":int(np.isfinite(power).sum()),"local_tiles":reader.local_tiles,
                       "failed_requests":reader.network_failures}
    with ThreadPoolExecutor(max_workers=2) as pool:
        groups = []
        for lag, assets in zip((12,24),source["groups"][:2],strict=True):
            common["verify_source"](day,lag,assets,source)
            groups.append([pool.submit(extract,asset) for asset in assets])
        supported_views,receipts = [],[]
        for jobs in groups:
            estimate = np.full(points.shape[:-1],np.nan)
            for job in jobs:
                values,receipt = job.result()
                np.copyto(estimate,values,where=~np.isfinite(estimate))
                receipts.append(receipt)
            supported_views.append(estimate)
    return common["moments"](np.asarray(supported_views),reread),receipts


def coordinates(calls,origin):
    return origin + 20*np.column_stack((calls[:,2]+.5,-calls[:,1]-.5))


def old_peaks(data, day, full, origin, high, scope, audit):
    with np.load(audit.ordinary(data/"historical_image_repeat"/f"{day}.npz"),allow_pickle=False) as source:
        nref,nmain,ngrid = map(int,source["counts"])
        assert nmain==int(high.sum()) and nref+nmain+ngrid==len(source["xy"])
        block = slice(nref,nref+nmain)
        centers = coordinates(full[high],origin)
        tree = cKDTree(source["xy"][block])
        distance,order = tree.query(centers)
        assert max(distance)<=.01 and len(np.unique(order))==len(order)
        measured = source["values"][block][order]
    ids = {tuple(row): i for i,row in enumerate(full[high,1:])}
    return measured[[ids[tuple(row)] for row in scope[:,1:]]]


class Readouts:
    def __init__(self,data,project,ordinary):
        from source_candidates import candidates
        import local_shape
        from study_edge import EARLY, LATE, ORIGINAL_HIGH, SCOPES, audit
        self.data,self.project,self.ordinary = data,project,ordinary
        self.daily,self.measured_tiles,self.tile_payloads = {},{},{}
        self.history = runpy.run_path(str(PUBLIC/"west_july_strict_repeat/measure_july.py"))
        self.sources = audit.read(PUBLIC/"west_grd_novelty/sources.json")
        self.disk,self.offsets = self.history["repeat_offsets"]()
        self.candidates,self.shape,self.audit = candidates,local_shape,audit
        self.early,self.late,self.scopes = EARLY,LATE,SCOPES
        self.high_cut = ORIGINAL_HIGH

    def levels(self,center,zone):
        delta = np.array([[0,0],[1000,0]])
        ll = self.shape.probe.inverse_utm((center[:,None,:]+delta).reshape(-1,2),zone)
        grids = self.shape.global_cells(ll)[:,None,:]+NEIGHBOR
        required = (set(self.shape.tile_codes(grids).ravel()) & TILES)-set(self.tile_payloads)
        order = sorted(required)
        with ThreadPoolExecutor(max_workers=4) as pool:
            current = dict(zip(order,pool.map(self.shape.probe.read_tile,order),strict=True))
        self.tile_payloads.update({name:value[0] for name,value in current.items()})
        self.measured_tiles.update({name:value[1] for name,value in current.items()})
        return self.shape.sample(grids,self.tile_payloads).reshape(-1,2,9)

    def shot(self,day,scope):
        calls,zone,origin = self.candidates(self.data,self.project,day,scope)
        sampled = calls[:,0]>=READ_FLOOR
        centered = coordinates(calls[sampled],origin)
        levels = self.levels(centered,zone)
        if day in self.early:
            points = centered[:,None,:]+self.offsets
            peaks,receipts = read_history_tiles(self.data,self.ordinary,day,points,self.sources[day],
                                               self.history,self.disk)
        else:
            full,_,_ = self.candidates(self.data,self.project,day,"full")
            peaks = old_peaks(self.data,day,full,origin,full[:,0]>=self.high_cut,calls[sampled],self.audit)
            receipts = None
        checked,tests = conjunction(peaks,levels)
        votes = {}
        for key,result in tests.items():
            votes[key] = np.zeros(len(calls),bool)
            votes[key][sampled] = result
        self.daily[day+"_"+scope] = {"eligible_positions":int(sampled.sum()),
            "peak_measured":int(np.isfinite(peaks).all(-1).sum()),
            "coherence_common":int(np.isfinite(levels).all(axis=(1,2)).sum()),
            "common":int(checked.sum()),"flags":{k:int(v.sum()) for k,v in votes.items()},
            "range_reads":receipts}
        print(day,scope,self.daily[day+"_"+scope]["common"],"/",int(sampled.sum()),flush=True)
        return calls,origin,votes


def attach(data,project,day,scope,shot,is_early):
    from study_edge import audit, references, scene_for, sphere, two_dates
    from study_fusion import scene
    calls,origin,votes = shot
    if is_early:
        refs,grid = references(project,data,day)
        graph,_ = scene(calls,sphere(calls,grid),refs)
    else:
        refs = audit.references(project,data,day,origin)[scope]
        graph = scene_for(calls,refs,origin)
    keep = ~two_dates(project,graph.positions)
    return calls,graph,votes,keep


def tags(shots,arm,width,cut):
    out = {}
    for day,(calls,graph,votes,keep) in shots.items():
        voted = calls[keep].copy()
        voted[:,0] -= width*votes[arm][keep]
        out[day] = graph.mark(voted[voted[:,0]>=cut])
    return out


def metric(shots,arm,width,cut,ships,area):
    from study_edge import earlier_score, rank_inputs
    marks = tags(shots,arm,width,cut)
    ranked = rank_inputs(marks)
    limits = earlier_score.summarize(ranked,ships,area)
    result = {k:earlier_score.snapshot(ranked,limits[k],ships,area)
              for k in ("cal_strict","cal_recall80","area","area_precision90")}
    result["high"] = earlier_score.snapshot(ranked,cut,ships,area)
    return result,ranked,marks


def choose(report):
    strict = report["result"]["cal_strict"]
    order = (0,0,0) if strict is None else (-strict["tp"],strict["breakdown"].get("explicit_nonship",0),strict["fp"])
    return (*order,report["width"])


def saves(output,name,content):
    raw=(json.dumps(content,indent=2,allow_nan=False)+"\n").encode()
    (output/name).write_bytes(raw)
    return sha256(raw).hexdigest()


def run(data,project,output):
    from study_edge import audit, EXPECTED_TRAIN_AND_LOCK, earlier_score, SCOPES
    with TemporaryDirectory(prefix="ordinary_west_repeat_coh_",dir=data) as scratch:
        extractor = Readouts(data,project,Path(scratch))
        initial = {d:extractor.shot(d,"full") for d in extractor.early}
        early_receipt = saves(output,"early_measurement.json",{"input_floor":READ_FLOOR,
            "range_cap_per_product":CAP,"reads":extractor.daily.copy(),
            "public_coherence_tiles":extractor.measured_tiles.copy(),"early_reference_roles_read":False})
        early = {d:attach(data,project,d,"full",base,True) for d,base in initial.items()}
        del initial
        ships,area = EXPECTED_TRAIN_AND_LOCK
        cut = extractor.high_cut
        orig,_,_ = metric(early,ARMS[0],0.,cut,ships,area)
        floor = {d:row["tp"] for d,row in orig["high"]["days"].items()}
        document = audit.read(PUBLIC/"west_grd_tile_recovery/lock.json")["locked"]["catalogue"]["cal_strict"]["point"]
        assert orig["cal_strict"]==document
        specs = {}
        for arm in ARMS:
            trials = [{"width":width,"result":metric(early,arm,width,cut,ships,area)[0]} for width in WIDTHS]
            admissible = [x for x in trials if all(x["result"]["high"]["days"][d].get("tp",0)>=hit
                                                   for d,hit in floor.items())]
            specs[arm] = {"trials":trials,"selected":min(admissible,key=choose)}
        lock_hash = saves(output,"lock.json",{"early_measurement_sha256":early_receipt,
            "per_date_high_floors":floor,"original":orig,"arms":specs,"late_reference_read_before_lock":False})
        print("July locked",lock_hash,{k:v["selected"]["width"] for k,v in specs.items()},flush=True)
        folds = {}
        for scope,(area,ships) in SCOPES.items():
            sampled = {d:extractor.shot(d,scope) for d in extractor.late}
            late = {d:attach(data,project,d,scope,x,False) for d,x in sampled.items()}
            baseline,ranks,marks = metric(late,ARMS[0],0.,cut,ships,area)
            same = {(d,k) for d,row in marks.items() for _,role,k,_ in row if role=="tp"}
            old_cut = document["threshold"]
            strict_original = earlier_score.snapshot(ranks,old_cut,ships,area)
            if scope=="full":
                assert (strict_original["tp"],strict_original["fp"])==(23,11)
                assert (baseline["high"]["tp"],baseline["high"]["fp"])==(135,479)
            out = {}
            for arm,item in specs.items():
                selected = item["selected"]
                width = selected["width"]
                retro,new,tagged = metric(late,arm,width,cut,ships,area)
                _,same_width,_ = metric(late,arm,1.,cut,ships,area)
                _,hard,_ = metric(late,arm,8.,cut,ships,area)
                point = selected["result"]["cal_strict"]
                matched = {(d,k) for d,row in tagged.items() for _,role,k,_ in row if role=="tp"}
                out[arm] = {"selected_width":width,"original_high":retro["high"],
                    "july_strict":earlier_score.snapshot(new,point["threshold"] if point else None,ships,area),
                    "fixed_cut_width1":earlier_score.snapshot(same_width,old_cut,ships,area),
                    "fixed_cut_hard":earlier_score.snapshot(hard,old_cut,ships,area),
                    "turnover_original_high":{"lost":len(same-matched),"gained":len(matched-same)},
                    "retrospective":retro}
            folds[scope] = {"reference_count":ships,"area_km2":area,"original_strict":strict_original,
                            "original":baseline,"arms":out}
        assert not any(Path(scratch).iterdir())
        saves(output,"results.json",{"lock_sha256":lock_hash,"scopes":folds,"reads":extractor.daily,
              "public_coherence_tiles":extractor.measured_tiles,"formal_confirmation_scored":False})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data",type=Path)
    cli.add_argument("project",type=Path)
    cli.add_argument("--out",type=Path,default=HERE)
    args=cli.parse_args()
    sys.path[:0]=[str(args.project/name) for name in ("tools_local","power_rd_projection","")]
    sys.path[:0]=[str(PUBLIC/name) for name in ("west_coherence_local_shape","west_current_grd_support",
        "west_grd_novelty","west_grd_tile_recovery","west_rd_focused_fusion")]
    run(args.data,args.project,args.out)
