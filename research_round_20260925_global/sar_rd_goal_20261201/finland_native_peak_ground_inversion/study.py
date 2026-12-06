"""Replay the fixed Finnish detections with reference-free native peak relocalization."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "finland_eb0c_partial_reference_diagnosis"
FILES = ("location_lock.json", "result.json")
N = 64
STEP = 250
SPEED = (-2., 0., 2.)
SAMPLES = np.linspace(25,225,5)
RADII = (120,200,240)


def integer_key(row, start):
    return (start,int(row[3]),int(row[4]))


def wrap(value):
    return (value + N/2) % N - N/2


def fit_native(row, plans, geo, prod, native, start, cell_rows):
    geometry = plans[start]
    point = np.asarray(geometry["grid"],dtype=int)[cell_rows]
    boxes = np.asarray(geometry["limits"])[cell_rows]
    mid = (boxes[:,::2]+boxes[:,1::2])/2
    width = np.maximum((boxes[:,1::2]-boxes[:,::2])/2,1)
    f, s = row[3:5]
    residual = np.column_stack((s-mid[:,0],wrap(f-mid[:,1]))) / width
    best = int(np.argmin(np.sum(residual**2,axis=1)))
    representative = point[best]*STEP+STEP/2
    subrange = point[:,None,None,:]*STEP + np.stack(np.meshgrid(SAMPLES,SAMPLES),axis=-1)[None]
    projected = subrange.reshape(-1,2)
    gt = geo.xyz(*geo.inverse(*projected.T))
    q = native["q"]
    measured = native["t"][start:start+N] - q["rank"]*q["pri"]
    distance_bin = geo.C / (2*geo.FS)
    freq_scale = 2*prod["carrier"]/geo.C
    labels = {}
    for label, ticks in (("original_clock",measured),("alternative_clock",measured-q["swst"])):
        centered = ticks - ticks.mean()
        ran,_ = geo.two_way(prod["orbit"],gt,ticks)
        rbin = (ran[:,N//2]-geometry["origin"])/distance_bin
        df = (-freq_scale*(ran@centered)/(centered@centered)*q["pri"] + .5)*N
        selected = []
        for v in SPEED:
            sdr = wrap(f - df - v*freq_scale*q["pri"]*N)
            error = (rbin-s)**2 + sdr**2
            i = int(error.argmin())
            selected.append((projected[i],float(error[i])))
        labels[label] = selected
    return representative, labels


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(name, value):
    path = HERE / name
    body = (json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    if path.exists() and path.read_bytes()!=body:
        raise ValueError("Fixed localization result changed: "+name)
    if not path.exists():
        path.write_bytes(body)
    return digest(path)


def run(data):
    outer = runpy.run_path(str(PARENT/"study.py"))["run"]
    shared = outer.__globals__

    def evaluate(fi,src,geo,prod,native,broad,strict,plans,nor,gate,candidates,data):
        slices = shared["_CAPTURE"]
        from pyproj.enums import TransformDirection
        inverse = lambda x,y: fi["GRID_LOCAL"].transform(x,y,direction=TransformDirection.INVERSE)
        base = {}
        receipt = {}
        for start,(_,alarms,_clock) in slices.items():
            lookup = {cell:i for i,cell in enumerate(plans[start]["grid"])}
            keys = defaultdict(list)
            for row in alarms:
                # Back-project the existing center to its exact original EPSG:6933 cell.
                cell = tuple(np.floor(np.asarray(inverse(row[5],row[6]))/STEP).astype(int))
                if cell not in lookup:
                    raise ValueError("Measured alarm did not map to its physical source grid")
                keys[integer_key(row,start)].append(lookup[cell])
            receipt[start] = keys
        for method,alarms in candidates["measured"].items():
            for row in alarms:
                key = integer_key(row,row[2])
                if key in base:
                    continue
                base[key] = fit_native(row,plans,geo,prod,native,row[2],receipt[row[2]][key])
        plans_hash = digest(PARENT/"blind_replay.json")
        methods = {}
        for name, rows in candidates["measured"].items():
            dig = sha256()
            counts = defaultdict(int)
            for row in rows:
                key = integer_key(row,row[2])
                rep, predictions = base[key]
                resident = len(receipt[row[2]][key])
                counts[resident] += 1
                positions = [rep,*[x for value in predictions.values() for x,_ in value]]
                dig.update(np.asarray(positions, dtype="<f8").tobytes())
            methods[name] = dict(locked_peak_count=len(rows),unique_cells_per_peak=dict(counts),
                                  proposed_location_sha256=dig.hexdigest())
        lock=write("location_lock.json",dict(blind_replay_sha256=plans_hash,methods=methods,
                   protocol_sha256=digest(HERE/"PROTOCOL_ZH.md"),reference_read_before_lock=False))
        ref,_ = shared["unique_reference"](data,fi,src,geo,broad,native)
        win,cell,pnt,*_ = ref
        geod = fi["EARTH"]

        def dist(ll):
            return float(geod.inv(*ll,*pnt)[2])

        def add(distances):
            vals = np.asarray(distances,float)
            return dict(nearest_m=round(float(vals.min()),6) if len(vals) else None,
                        within={r:int((vals<=r).sum()) for r in RADII})

        out = {}
        for name, rows in candidates["measured"].items():
            out[name] = {}
            subset = [row for row in rows if row[2]==win]
            out[name]["old_representative"] = add([dist(fi["WGS_LOCAL"].transform(row[5],row[6],direction=TransformDirection.INVERSE)) for row in subset])
            out[name]["native_rectangle_midpoint"] = add([dist(geo.inverse(*base[integer_key(row,win)][0]))
                                                         for row in subset])
            for timebasis in ("original_clock","alternative_clock"):
                for idx,v in enumerate(SPEED):
                    xy = [base[integer_key(row,win)][1][timebasis][idx][0] for row in subset]
                    out[name][f"{timebasis}/{v}"] = add([dist(geo.inverse(*pos)) for pos in xy])
            old = shared["score_boxes"](shared["detector_power"](slices[win][0]),
                [plans[win]["limits"][plans[win]["grid"].index(cell)]],nor,gate)[0]
            key=(win,old["native_frequency"],old["native_range"])
            rep,pred = base[key]
            out[name]["same_known_box_peak"] = dict(old_shared=len(receipt[win][key]),
                         native_rectangle_midpoint_distance_m=round(dist(geo.inverse(*rep)),6),
                         modes={k:[dict(speed=v,distance_m=round(dist(geo.inverse(*xy)),6),cost=round(cost,6))
                                   for v,(xy,cost) in zip(SPEED,p)] for k,p in pred.items()})
        write("result.json",dict(lock_sha256=lock,original_echo_objects=116,methods=out,
                                 source_peak_identity_verified=False,formal_confirmation_scored=False))
        inherited = shared["read"](PARENT/"diagnosis.json")
        inherited.pop("blind_replay_sha256")
        return inherited

    # Keep the existing published readouts intact. The original wrapper is used only for
    # its public waveform and pre-AIS phase. Its two anonymous output calls are validated.
    original_save = shared["save"]
    def read_only(name,value):
        existing=PARENT/name
        before=shared["read"](existing)
        if json.loads(json.dumps(value))!=before:
            raise ValueError("Inherited measured receipt changed: "+name)
        return digest(existing)
    shared["analyze"] = evaluate
    shared["save"] = read_only
    outer(data)
    shared["save"] = original_save


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    args=parser.parse_args()
    run(args.data)
