"""Bound a historical civilian matched-facility versus water native echo contrast."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from scipy.signal import fftconvolve
from shapely.geometry import Polygon, Point, shape
import zstandard

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"borneo_3aed_fixed_range_controls"))
import controls

source=controls.source
GROUPS=(28,31)
COUNT=64
CAP=4*1024**2
SEARCH=48
RADII=(380,580,800,1100)
ANGLES=np.arange(0,360,15)
MAX_MATCH_RANGE_M=130
MAX_MATCH_ANGLE_DEG=.045
CARRIER=5405000454.33435
# Same production AUX_INS lag corrections, with the same nominal VH replica delay.
TIMING_ADJUST_S=1.06567992548971e-6-4.331205e-7+8.2256909e-9
SHIFT_BINS=8


def stamp(t):
    return datetime.fromisoformat(t.replace("Z","+00:00"))


def write(name,value):
    payload=(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+"\n").encode("utf-8")
    (HERE/name).write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def load_record(folder):
    data=(HERE.parent/folder/"receipt.json").read_bytes()
    return json.loads(data),hashlib.sha256(data).hexdigest()


def geometries(group, props, points, ocean):
    with source.Reader() as reader:
        dt = [stamp(t) for t in props["pulse_utc"]]
        (nrows,width),(rows,cols)=(props["physical_packet_count_from_counters"],props["fast_time_samples"]),props["chunk_shape"]
        echo=source.ECHO.replace("burst_28",f"burst_{group}")
        b,head=reader.fetch(echo+"zarr.json?instrument_prefix=8192",8192,span=(0,8191))
        tx=next(controls.read_packets(b))
        if source.stamp(tx)!=dt[0] or tx["pri_count"]!=props["first_pri_count"]:
            raise ValueError("Current physical first header disagrees with verified predecessor")
        b,echo_shape=reader.fetch(echo+"echo/zarr.json",4096)
        m=json.loads(b)
        if (m["shape"]!=[nrows,width] or m["chunk_grid"]["configuration"]["chunk_shape"]!=[rows,cols]
                or m["data_type"]!="complex64" or [q["name"] for q in m["codecs"]]!=["bytes","zstd"]
                or m["codecs"][0]["configuration"]["endian"]!="little"):
            raise ValueError("Measurement array geometry changed")
        b,cat=reader.fetch(source.CMR,10000,params={"concept_id":props["slc_catalog_id"]})
        (entry,)=json.loads(b)["feed"]["entry"]
        if entry["id"]!=props["slc_catalog_id"]:
            raise ValueError("ASF burst identity changed")
        footprint=Polygon(np.array(entry["polygons"][0][0].split(),float).reshape(-1,2)[:,::-1])
        all_sea=footprint.intersection(ocean)
        pri=tx["pri"]
        elapsed=np.arange(nrows)*pri
        elapsed[-1]=(dt[-1]-dt[0]).total_seconds()
        p,v,orb=source.orbit(reader,[dt[0]+timedelta(seconds=float(t)) for t in elapsed])
        bearing=np.deg2rad(ANGLES)
        fs=4*37.53472224e6*4/11
        range_tick=source.C/(2*fs)
        rel_origin=source.C*(tx["rank"]*pri+tx["swst"]+TIMING_ADJUST_S)/2
        steer=(elapsed-elapsed[-1]/2)*controls.NOMINAL_IW2_STEERING_DEG_S
        g={"group":group,"echo":echo,"times":dt,"positions":p,"velocity":v,
           "first":tx,"head":head,"echo_shape":echo_shape,"catalog":cat,"orbit":orb,"pri":pri,"fs":fs,
           "origin":rel_origin,"sample_spacing":range_tick,"chirp":round(fs*tx["tx_pulse_length"]),
           "array_shape":[nrows,width],"chunk_shape":[rows,cols],"elapsed":elapsed,"steer":steer,"candidates":[]}
        for ix,where in enumerate(points):
            lon,lat=where
            if not all_sea.covers(Point(lon,lat)):
                continue
            dx,dy=111320*np.cos(np.deg2rad(lat)),110650
            pairs=np.concatenate([np.column_stack((lon+r*np.cos(bearing)/dx,lat+r*np.sin(bearing)/dy)) for r in RADII])
            sites_ecef=source.ecef(points)
            nearby_ecef=source.ecef(pairs)
            enough_distance=(np.linalg.norm(nearby_ecef[:,None,:]-sites_ecef[None,:,:],axis=2).min(axis=1)>=350)
            wet=np.array([all_sea.covers(Point(*point).buffer(120/min(dx,dy))) for point in pairs])
            water=pairs[wet&enough_distance]
            ground=source.ecef(np.vstack((where,water)))
            ranges,angle,_=project(ground,p,v)
            g["candidates"].append((ix,ground,ranges,angle))
        g["meta_body_bytes"]=reader.total
    return g


def project(ground,p,v):
    displacement=ground[:,None,:]-p[None,:,:]
    ranges=np.linalg.norm(displacement,axis=2)
    radial=np.einsum("ijk,jk->ij",displacement,v)
    sq=np.rad2deg(np.arcsin(radial/(ranges*np.linalg.norm(v,axis=1))))
    doppler=2*CARRIER/source.C*radial/ranges
    return ranges,sq,doppler


def row_options(g,angle_band):
    rows,cols=g["chunk_shape"]
    n,gwidth=g["array_shape"]
    items={}
    for st in range(g["first"]["rank"],n-COUNT+1):
        if st//rows!=(st+COUNT-1)//rows:
            continue
        en=st+COUNT
        pairs={}
        steer=g["steer"][st:en]
        extra=0.
        for idx,earth,ranges,angles in g["candidates"]:
            mr=ranges[:,st:en]
            ma=angles[:,st:en]
            land_diff=ma-steer
            fits=((land_diff>=angle_band[0])&(land_diff<=angle_band[1])).all(axis=1)
            if len(fits)<3 or not fits[0]:
                continue
            fit_range=np.max(abs(mr-mr[0]),axis=1)<=MAX_MATCH_RANGE_M
            fit_angle=np.max(abs(ma-ma[0]),axis=1)<=MAX_MATCH_ANGLE_DEG
            passed=np.flatnonzero((fits&fit_range&fit_angle)[1:])+1
            if len(passed)<2:
                continue
            picked=[int(passed[0])]
            for i in passed[1:]:
                if np.linalg.norm(earth[i]-earth[picked[0]])>=200:
                    picked.append(int(i))
                    break
            if len(picked)!=2:
                continue
            ids=[0]+picked
            fine=(mr[ids]-g["origin"])/g["sample_spacing"]
            lo=int(np.floor(fine.min()))-SEARCH-2
            hi=int(np.ceil(fine.max()))+SEARCH+g["chirp"]+1
            if lo<0 or hi>=gwidth:
                continue
            margin=float(np.min(np.minimum(land_diff[ids]-angle_band[0],angle_band[1]-land_diff[ids])))
            pairs[idx]=(earth[ids],lo//cols,hi//cols,margin)
            extra+=margin
        if pairs:
            # Retain the strongest geometry-only timing for each group row and facility subset.
            key=(st//rows,tuple(pairs))
            columns={c for _,l,h,_ in pairs.values() for c in range(l,h+1)}
            record={"g":g["group"],"start":st,"row":st//rows,"pairs":pairs,
                    "columns":columns,"merit":(extra,-len(columns),-st)}
            if key not in items or record["merit"]>items[key]["merit"]:
                items[key]=record
    return list(items.values())


def select(geos,band):
    outputs=[row_options(g,band) for g in geos]
    combos=itertools.product(*([None]+x for x in outputs))
    best,chosen=None,None
    for combo in combos:
        opts=[x for x in combo if x]
        sites={}
        for x in opts:
            for i,z in x["pairs"].items():
                if i not in sites or z[-1]>sites[i]["pairs"][i][-1]:
                    sites[i]=x
        groups={x["g"] for x in sites.values()}
        count_cols=sum(len({c for i,u in sites.items() if u is x
                           for c in range(x["pairs"][i][1],x["pairs"][i][2]+1)}) for x in opts)
        merit=(len(sites),-len(groups),-count_cols,sum(x["pairs"][i][-1] for i,x in sites.items()))
        if best is None or merit>best:
            best,chosen=merit,sites
    if not chosen:
        raise ValueError("No geometric paired sites passed in two selected storage rows")
    rows=[]
    for g in GROUPS:
        selected=[(i,x) for i,x in chosen.items() if x["g"]==g]
        if not selected:
            continue
        template=selected[0][1]
        pairs={i:x["pairs"][i] for i,x in selected}
        by_index={i:z[0] for i,z in pairs.items()}
        cols=sorted({c for _,l,h,_ in pairs.values() for c in range(l,h+1)})
        rows.append(template | {"pairs":by_index,"columns":list(range(min(cols),max(cols)+1))})
    return rows


def prove_row(g,row,band):
    start=row["start"]
    a=max(0,start*1743-20000); b=(start+COUNT)*1743+20000
    with source.Reader() as reader:
        blob,header=reader.fetch(g["echo"]+f"zarr.json?contrast={a}-{b}",b-a+1,span=(a,b))
        first=g["first"]
        verified={p["pri_count"]:p for p in controls.read_packets(blob)}
        packets=[verified[first["pri_count"]+i] for i in range(start,start+COUNT)]
        keys=("rank","pri","swst","tx_pulse_start_freq","tx_ramp_rate","tx_pulse_length",
              "swath_number","range_decimation","samples_per_line","instrument_configuration_id")
        if any(any(q[k]!=first[k] for k in keys) or not q["sync_marker_valid"] or q["error_flag"]
               or q["signal_type_name"]!="echo" or q["ssb_flag"] for q in packets):
            raise ValueError("Prelocked exact pulse headers did not validate")
        times=[source.stamp(q) for q in packets]
        t=np.array([(s-g["times"][0]).total_seconds() for s in times])
        if np.max(abs(t-g["elapsed"][start:start+COUNT]))>20e-6:
            raise ValueError("Measured per-pulse time differs from geometry by more than 20 µs")
        p,v,orb=source.orbit(reader,times)
        steer=(t-g["elapsed"][-1]/2)*controls.NOMINAL_IW2_STEERING_DEG_S
        refined={}
        for i,xyz in row["pairs"].items():
            ranges,angles,fd=project(xyz,p,v)
            look=angles-steer
            matched=((look>=band[0])&(look<=band[1])).all()
            if not matched or np.max(abs(ranges-ranges[0]))>MAX_MATCH_RANGE_M or np.max(abs(angles-angles[0]))>MAX_MATCH_ANGLE_DEG:
                raise ValueError("Exact-clock water and facility aperture failed predeclared checks")
            refined[i]=((ranges-g["origin"])/g["sample_spacing"],fd,look,ranges,angles)
        urls=source.TREE.replace("burst_28",f"burst_{g['group']}")
        urls=urls.rsplit("/",1)[0]+"/"+str(row["row"])
        data,inventory=reader.fetch(urls,14000,params={"limit":20,"recursive":"false"})
        incl={int(v["path"].rsplit("/",1)[-1]):v["size"] for v in json.loads(data) if v["type"]=="file"}
        stock={c:incl[c] for c in row["columns"]}
        if not stock:
            raise ValueError("No exact objects can be bound")
        group_record={"group":g["group"],"row":row["row"],"start_pulse_index":start,"pulses":COUNT,
                      "pulse_utc":[times[0].isoformat(),times[-1].isoformat()],"geometry_contrast_facilities":len(refined),
                      "column_bytes":stock,"column_inventory_receipt":inventory,
                      "exact_selected_headers_receipt":header,"orbit_receipt":orb,
                      "facility_counts_by_offset_per_same_window":[
                          int(sum(np.all((z[2][0]-bias>=band[0])&(z[2][0]-bias<=band[1])) for z in refined.values()))
                          for bias in controls.POINTING_OFFSETS_DEG]}
        return row | {"support":refined,"stock":stock,"verified":group_record,"ancillary":reader.total}


def score(g,row):
    pieces=[]
    receipts=[]
    rows,cols=g["chunk_shape"]
    with source.Reader() as reader:
        for col,cost in row["stock"].items():
            url=g["echo"]+f"echo/c/{row['row']}/{col}"
            b,record=reader.fetch(url,cost,exact=cost)
            q=zstandard.ZstdDecompressor().decompress(b,max_output_size=8*rows*cols)
            pieces.append(np.frombuffer(q,dtype="<c8").reshape(rows,cols))
            receipts.append(record | {"column":col})
    local=row["start"]%rows
    raw=np.hstack(pieces)[local:local+COUNT].astype(np.complex128)
    if raw.shape[0]!=COUNT or not np.isfinite(raw).all() or not raw.real.any() or not raw.imag.any():
        raise ValueError("Actual selected complex samples are invalid")
    t=np.arange(g["chirp"])/g["fs"]
    p=g["first"]
    tx=np.exp(2j*np.pi*(p["tx_pulse_start_freq"]*t+.5*p["tx_ramp_rate"]*t**2))/np.sqrt(g["chirp"])
    rc=fftconvolve(raw,tx[::-1].conj()[None,:],mode="valid")
    w=np.hanning(COUNT)
    ftest=11
    direct_rc=np.vdot(tx,raw[17,ftest:ftest+g["chirp"]])
    dft=np.fft.fft(rc[:,ftest]*w,norm="ortho")
    test_bin=21
    direct_dft=np.dot(rc[:,ftest]*w,np.exp(-2j*np.pi*test_bin*np.arange(COUNT)/COUNT))/np.sqrt(COUNT)
    errors=[float(abs(rc[17,ftest]-direct_rc)/np.abs(rc).max()),float(abs(dft[test_bin]-direct_dft)/np.abs(dft).max())]
    if max(errors)>2e-12:
        raise ValueError("Independent complex transform checks disagree")
    values=[]
    for _,(lag,fd,_,_,_) in sorted(row["support"].items()):
        lin=lag-row["columns"][0]*cols
        bins=lin[:,:,None]+np.arange(-SEARCH,SEARCH+1)
        floor=np.floor(bins).astype(int)
        if floor.min()<0 or floor.max()+1>=rc.shape[1]:
            raise ValueError("Prelocked range or interpolation did not land inside decoded samples")
        fractional=bins-floor
        trace=rc[np.arange(COUNT)[None,:,None],floor]*(1-fractional)+rc[np.arange(COUNT)[None,:,None],floor+1]*fractional
        accum=np.pad(np.cumsum((fd[:,1:]+fd[:,:-1])*.5*g["pri"],axis=1),((0,0),(1,0)))
        corr=trace*np.exp(-2j*np.pi*accum[:,:,None])
        wrong=np.exp(-2j*np.pi*SHIFT_BINS*np.arange(COUNT)/COUNT)
        def peak(x):
            return np.max(np.abs(np.sum(x*w[None,:,None],axis=1)/w.sum())**2,axis=1)
        foreground=peak(corr)
        wrong_phase=peak(corr*wrong[None,:,None])
        energy=np.max(np.sum(np.abs(trace)**2*w[None,:,None],axis=1)/w.sum(),axis=1)
        def db(delta,reference):
            return float(10*np.log10(delta/reference))
        values.append((db(foreground[0],np.median(foreground[1:])),
                       db(foreground[0],wrong_phase[0]),
                       db(energy[0],np.median(energy[1:])),
                       db(np.median(foreground[1:]),np.median(wrong_phase[1:]))))
    return values,{"group":g["group"],"row":row["row"],"chunks":receipts,"raw_matrix_shape":list(raw.shape),
                   "finite_nonzero_raw_cells":int(np.count_nonzero(raw)),"direct_range_and_dft_relative_errors":errors,
                   "compressed_echo_bytes":sum(x["body_bytes"] for x in receipts)}


def run(ocean_path):
    bytes_=ocean_path.read_bytes()
    if hashlib.sha256(bytes_).hexdigest()!=source.OCEAN_SHA256:
        raise ValueError("Unexpected public Natural Earth snapshot")
    ocean=shape(json.loads(bytes_)["features"][0]["geometry"])
    points,chart=controls.chart()
    beam,beam_sha=load_record("borneo_3aed_fixed_calibrated_pattern")
    band=beam["iw2_vh_aux_cal"]["gain_intervals_deg_on_table_grid"]["3"]
    records=beam["measured_pattern_projected_window_replay"]
    geos=[None,None]
    with ThreadPoolExecutor(2) as ex:
        geos=list(ex.map(lambda k:geometries(k[0],k[1],points,ocean),zip(GROUPS,records,strict=True)))
    rows=select(geos,band)
    by_group={g["group"]:g for g in geos}
    with ThreadPoolExecutor(2) as ex:
        rows=list(ex.map(lambda r:prove_row(by_group[r["g"]],r,band),rows))
    expense=sum(sum(q["stock"].values()) for q in rows)
    if len(rows)>2 or expense>CAP:
        raise ValueError("Prelocked objects exceed two storage rows or 4 MiB")
    lock={"source_product":source.PRODUCT,"waveform_polarization":"VH","selected_rows":[q["verified"] for q in rows],
          "independent_historical_chart":chart,"pointing_offset_deg":0.,"production_gain_band_deg":band,
          "candidate_aperture_pulses":COUNT,"range_peak_half_width_bins":SEARCH,"wrong_doppler_bin_offset":SHIFT_BINS,
          "known_facilities_covered":sum(len(r["pairs"]) for r in rows),"planned_compressed_echo_bytes":expense,
          "raw_echo_cap_bytes":CAP,"protocol_sha256":hashlib.sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
          "source_code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"measured_beam_receipt_sha256":beam_sha,
          "no_waveform_read_when_locked":True}
    digest=write("LOCK.json",lock)
    print("Pre-waveform lock",digest,[(r["g"],r["row"],len(r["pairs"]),r["columns"]) for r in rows],expense,flush=True)
    with ThreadPoolExecutor(2) as ex:
        readout=list(ex.map(lambda r:score(by_group[r["g"]],r),rows))
    all_values=np.array([item for values,_ in readout for item in values])
    summaries={}
    for label,column in zip(("facility_over_matched_water_db","facility_over_its_wrong_phase_db",
                              "facility_over_matched_water_incoherent_db","water_right_over_wrong_phase_db"),all_values.T,strict=True):
        summaries[label]={"min_median_max":np.quantile(column,[0,.5,1]).tolist(),"positive":int((column>0).sum())}
    result={"pre_waveform_lock_sha256":digest,"brief":{"groups":len(rows),"facilities":len(all_values),
                      "same_window_matched_water_windows":2*len(all_values),"summary":summaries},
            "real_waveform":[r for _,r in readout],"real_measured_echo_bytes":expense,
            "ordinary_ancillary_bytes":chart["body_bytes"]+sum(q["ancillary"] for q in rows)+sum(g["meta_body_bytes"] for g in geos),
            "detector_scores_present":False,"activity_at_charted_facilities_verified_independently":False,
            "water_absence_of_vessels_verified":False,"waveform_or_coordinates_written":False}
    write("receipt.json",result)
    print(json.dumps(result["brief"],allow_nan=False),flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]))
