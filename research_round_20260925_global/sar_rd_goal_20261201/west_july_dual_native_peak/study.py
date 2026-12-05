"""Measure registered VV/VH peak agreement on fixed July proposal queues."""
import argparse
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
PARENT = PUBLIC/"west_july_polar_proposal_complement"
spec = spec_from_file_location("july_dual_ordinary_proposals",PARENT/"study.py")
base = module_from_spec(spec)
spec.loader.exec_module(base)
import vh_reader as reader

ARMS = ("real_single_union","displaced_union","original_low")
WIDTH = 32
SHIFT_RANGE = 24
SHIFT_FREQ = 16
CONTROLS = ("same_place","shifted_range_samples","shifted_frequency_bins")
GATES = ("slant","doppler","joint")
SOURCE = ("later_polar_transfer","private")


def peak(samples):
    power = np.abs(np.fft.fft(samples*np.hanning(64)[None,:,None],axis=1,norm="ortho"))**2
    along_range = np.lib.stride_tricks.sliding_window_view(power,3,axis=2).mean(axis=3)[:,:,3:12]
    cells = (along_range+np.roll(along_range,1,axis=1)+np.roll(along_range,-1,axis=1))/3
    k = cells.reshape(len(samples),-1).argmax(axis=1)
    return np.column_stack(np.divmod(k,9))


def agreement(vh,vv):
    dk = abs(vh[:,0]-vv[:,0])
    return np.column_stack((abs(vh[:,1]-vv[:,1])<=1,np.minimum(dk,64-dk)<=1))


def both_peaks(vh,vv,moved):
    left = peak(vh)
    right = peak(vv)
    control = right.copy()
    control[:,0] = (control[:,0]+SHIFT_FREQ)%64
    values = (agreement(left,right),agreement(left,peak(moved)),agreement(left,control))
    return np.stack([np.column_stack((x,x.all(axis=1))) for x in values],axis=1)


def synthetic_check():
    tone = np.exp(2j*np.pi*np.arange(64)/8)
    x = np.zeros((1,64,17),np.complex64)
    x[0,:,8] = tone
    np.testing.assert_array_equal(both_peaks(x,x,np.roll(x,3,axis=2))[0],
                                  [[True,True,True],[False,True,False],[True,False,False]])


def indexed_sample(raw,geo,center,col,pulses,width):
    times = center[:,None]+np.arange(-pulses//2,pulses//2)
    ranges = col[:,None]+np.arange(-(width//2),width//2+1)
    inside = (times[:,0]>=0)&(times[:,-1]<len(raw))&(ranges[:,0]>=0)&(ranges[:,-1]<raw.shape[1])
    ids = np.flatnonzero(inside)
    ids = ids[geo.valid(times[ids,:,None],ranges[ids,None,:]).all(axis=(1,2))]
    measured = raw[times[ids,:,None],ranges[ids,None,:]]
    ok = np.isfinite(measured).all(axis=(1,2)) & np.any(measured[:,1:-1,:]!=0,axis=(1,2))
    result = np.zeros((len(center),pulses,width),dtype=np.complex64)
    result[ids[ok]] = measured[ok]
    support = np.zeros(len(center),dtype=bool)
    support[ids[ok]] = True
    return result,support


def raw_partners(project,day,day_paths):
    vv_root = project.joinpath(*SOURCE,day,"native_vv")
    paths = {}
    for path in day_paths:
        key = path.name.rsplit("VD_",1)[1].partition("_")[0]
        partner = vv_root/(key+".npy")
        if partner.is_file() and not partner.is_symlink():
            paths[path] = partner
    return paths


def geometry(r,project,data,day,locations):
    radar = r.native.radar
    vh_root = reader.BASE.source_dir(project,day)
    paths = sorted(vh_root.glob("*-vh-*-VD_*_rescaled.npy"))
    inventory = raw_partners(project,day,paths)
    native_vh = base.support_only(r,project,data,day,locations,pulses=64,columns=17)
    n = len(locations)
    registered = np.zeros(n,bool)
    short = np.zeros(n,bool)
    long = np.zeros(n,bool)
    full = np.full((n,3,3),-1,dtype=np.int8)
    margin = np.full(n,-np.inf)
    checked_chips = 0
    if not inventory:
        return dict(source_vh=len(paths),native_pairs=0,overlapping_metadata_pairs=0,
                    local_native_vv_available=False),native_vh,registered,short,long,full
    world,lon,lat,zone = reader.ground_positions(r,project,data,day,locations)
    tree = cKDTree(world)
    verify = runpy.run_path(str(PUBLIC/"complex_pol_support/check.py"))["verify_safe"]
    annotated = {}
    for vhp,vvp in inventory.items():
        parsed = radar.PATTERN.fullmatch(vhp.name)
        ident,beam = parsed[7],int(parsed[6])
        meta = ET.parse(vhp.with_name(f"DB_OPENSAR_VD_{ident}.xml")).getroot()
        product = meta.findtext("SARData/SARProduct")
        if product.split("_")[5][:8]!=day:
            raise ValueError("Ordinary chip product outside the admitted date")
        raw_vh = np.load(vhp,mmap_mode="r",allow_pickle=False)
        hv = radar.sensor_parameters(meta,radar.SAFE[1],len(raw_vh))
        geo_vh = hv[0]
        edge = reader.utm(geo_vh.longitudes,geo_vh.latitudes,zone)
        middle = edge.mean(axis=0)
        ids = np.asarray(tree.query_ball_point(middle,np.linalg.norm(edge-middle,axis=1).max()+100),dtype=int)
        if not len(ids):
            continue
        row,col = radar.inverse_bilinear(geo_vh,lat[ids],lon[ids])
        inside = (row>=0)&(row<=511)&(col>=0)&(col<=511)
        ids,row,col = ids[inside],row[inside],col[inside]
        if not len(ids):
            continue
        raw_vv = np.load(vvp,mmap_mode="r",allow_pickle=False)
        if raw_vv.shape!=raw_vh.shape or raw_vh.dtype!=np.complex64 or raw_vv.dtype!=np.complex64:
            raise ValueError("Measured polarized chip lost registered shape or dtype")
        vv = radar.sensor_parameters(meta,radar.SAFE[0],len(raw_vv))
        geo_vv = vv[0]
        first = int(meta.findtext("ProcessingData/Corner_Coord/SARData_Line").split()[0])
        burst_key = (product,beam,(first-1)//len(geo_vh.first_valid),geo_vh.safe_path)
        if burst_key not in annotated:
            ann = [ET.parse(p/product/f"IW{beam}.xml") for p in radar.SAFE]
            same,_ = verify(ann,parsed,beam,first)
            annotated[burst_key] = all(same.values())
        # Only exact declared time/sample-grid agreement is used for spectral comparison.
        if (not annotated[burst_key] or hv[1:4]!=vv[1:4] or abs(hv[5]-vv[5])>1e-9
                or geo_vh.cropped_start!=geo_vv.cropped_start or geo_vh.first_sample!=geo_vv.first_sample):
            continue
        checked_chips += 1
        c1 = np.rint(geo_vh.pulse(row)+.5).astype(int)
        c2 = np.rint(geo_vv.pulse(row)+.5).astype(int)
        x1 = np.rint(radar.phase_coordinates(hv,c1-.5,row,col)[0]).astype(int)
        x2 = np.rint(radar.phase_coordinates(vv,c2-.5,row,col)[0]).astype(int)
        same = (c1==c2)&(x1==x2)&geo_vh.valid(c1,x1)&geo_vv.valid(c2,x2)
        ids,row,c,x = ids[same],row[same],c1[same],x1[same]
        if not len(ids):
            continue
        registered[ids] = True
        room = np.minimum.reduce((row,511-row,c,len(raw_vh)-1-c,x,511-x,
                                  x+SHIFT_RANGE,511-x-SHIFT_RANGE))
        _,vh128 = indexed_sample(raw_vh,geo_vh,c,x,128,33)
        _,vv128 = indexed_sample(raw_vv,geo_vv,c,x,128,33)
        long[ids[vh128&vv128]] = True
        vh,vh64 = indexed_sample(raw_vh,geo_vh,c,x,64,17)
        centered,vv64 = indexed_sample(raw_vv,geo_vv,c,x,64,17)
        short[ids[vh64&vv64]] = True
        moved,vv_moved = indexed_sample(raw_vv,geo_vv,c,x+SHIFT_RANGE,64,17)
        take = np.flatnonzero(vh64&vv64&vv_moved&(room>margin[ids]))
        if len(take):
            full[ids[take]] = both_peaks(vh[take],centered[take],moved[take])
            margin[ids[take]] = room[take]
    if not np.all(native_vh[short]):
        raise ValueError("Dual-window coverage must have single-channel support")
    return dict(source_vh=len(paths),native_pairs=len(inventory),overlapping_metadata_pairs=checked_chips,
                local_native_vv_available=True),native_vh,registered,short,long,full


def prepare(r,project,data,day,src):
    pack = base.prepare(r,project,data,day,src["original_cutoffs"]["raw_high"])
    baseline,lanes,_,_,proof = pack
    if json.loads(json.dumps(proof))!=src["by_day"][day]:
        raise ValueError("Original candidate sets did not reproduce")
    queues = {name:base.spread(lanes["near_old_pool"][name],WIDTH) for name in ARMS}
    coords = np.unique(np.vstack([q[:,1:] for q in queues.values()]),axis=0).astype(int)
    ix = {tuple(p):k for k,p in enumerate(coords)}
    coverage,vh,reg,short,long,full = geometry(r,project,data,day,coords)
    report = {}
    for name,q in queues.items():
        i = np.array([ix[tuple(p)] for p in q[:,1:]])
        readout = full[i]
        report[name] = dict(candidates=len(q),vh_only_source_supported=int(vh[i].sum()),
                            co_registered_centers=int(reg[i].sum()),dual_short=int(short[i].sum()),
                            dual_long=int(long[i].sum()),short_only=int((short[i]&~long[i]).sum()),
                            long_only=int((long[i]&~short[i]).sum()),
                            common_short_with_displaced=int((readout[:,0,0]>=0).sum()),
                            unnamed_peak_agreement={
                                method:{g:int((readout[:,k,j]==1).sum()) for j,g in enumerate(GATES)}
                                for k,method in enumerate(CONTROLS)})
    print(day,coverage,report,flush=True)
    return coverage,baseline,queues,ix,full,report,(vh,reg,short,long)


def evaluate(r,project,data,day,prepared,cuts):
    _,baseline,queues,ix,full,_,(_,_,short,long) = prepared
    rows = base.unique(np.vstack((baseline,*queues.values())))
    refs,grid = r.engine.references(project,data,day)
    graph,_ = r.engine.scene(rows,r.engine.sphere(rows,grid),refs)
    reachable = graph.potential(base.neighbor_slots(graph,baseline))
    starts = {m:baseline[baseline[:,0]>=c] for m,c in cuts.items()}
    original = {mode:dict(Counter(x[1] for x in graph.mark(q))) for mode,q in starts.items()}
    outcome = {}
    for name,q in queues.items():
        i = np.array([ix[tuple(p)] for p in q[:,1:]])
        readiness = {"short_only":short[i]&~long[i],"short_all":short[i],"long_all":long[i],
                     "common":full[i,0,0]>=0}
        scope = {k:len(q[readiness[k]]) for k in readiness}
        near = {}
        for m,mask in readiness.items():
            near[m] = dict(Counter("ship_neighbor" if graph.neighbors[k][0] else graph.neighbors[k][1]
                                   for k in base.neighbor_slots(graph,q[mask])))
        variants = {}
        for j,method in enumerate(CONTROLS):
            variant = q[full[i,j,2]==1]
            variants[method] = {mode:base.append(graph,start,variant[:12],reachable)
                                for mode,start in starts.items()}
        outcome[name] = dict(candidates_by_support=scope,geometry_roles_by_support=near,added_at_most12=variants)
    return dict(known_ships=len(graph.ship_ids),original=original,cohorts=outcome)


def run(project,data,output):
    synthetic_check()
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project/x) for x in ("tools_local","power_rd_projection","local_rd_input","")]
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC/"rd_native_spectral_filter/rd_filter.py")))
    src = base.read(PARENT/"lock.json")
    packs = {day:prepare(r,project,data,day,src) for day in base.DAYS}
    lock = output/"lock.json"
    base.write(lock,dict(protocol_sha256=base.sha(HERE/"PROTOCOL_ZH.md"),prior_lock_sha256=base.sha(PARENT/"lock.json"),
                         by_day={day:dict(source=pack[0],queued=pack[5]) for day,pack in packs.items()},
                         ranked_and_measured_before_reference_scores=True,formal_confirmation_scored=False))
    cases = {day:evaluate(r,project,data,day,pack,src["original_cutoffs"]) for day,pack in packs.items()}
    base.write(output/"results.json",dict(lock_sha256=base.sha(lock),by_day=cases,
                                         formal_confirmation_scored=False,new_training=False))


def main():
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("project",type=Path)
    cmd.add_argument("data",type=Path)
    cmd.add_argument("--verify",action="store_true")
    args = cmd.parse_args()
    files = ("lock.json","results.json")
    if any((HERE/f).exists()!=args.verify for f in files):
        raise ValueError("Use --verify to reproduce the original aggregate records")
    with TemporaryDirectory(prefix="west_july_dual_peak_",dir=HERE) as temp:
        scratch = Path(temp)
        run(args.project,args.data,scratch)
        if args.verify:
            for f in files:
                if (HERE/f).read_bytes()!=(scratch/f).read_bytes():
                    raise ValueError(f"Independent replay differs in {f}")
            base.write(HERE/"verification.json",dict(byte_exact={f:base.sha(HERE/f) for f in files},
                                                       formal_confirmation_scored=False))
        else:
            for f in files:
                (scratch/f).replace(HERE/f)


if __name__=="__main__":
    main()
