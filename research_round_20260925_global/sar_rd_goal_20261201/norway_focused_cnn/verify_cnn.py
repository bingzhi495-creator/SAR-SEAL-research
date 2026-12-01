"""Independently verify the historical focused-source CNN experiment, offline, in aggregate."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
from functools import lru_cache
from io import BytesIO
from itertools import product
import json
from pathlib import Path
from xml.etree import ElementTree as ET
import zlib

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from pyproj import Geod, Transformer
from scipy.interpolate import CubicHermiteSpline, LinearNDInterpolator, RegularGridInterpolator
from scipy.spatial import cKDTree
from scipy.special import expit
import shapely
from shapely.geometry import Point, Polygon, shape
from shapely.ops import transform, unary_union
import torch
from torch import nn
import tifffile
import zstandard

HERE = Path(__file__).resolve().parent
GROUPS = (30, 33)
MODES = ("true", "permuted")
SEEDS = (11, 29, 47)
ARMS = ("true_rd", "permuted_rd", "true_focused", "permuted_focused")
RULES = ("one_per_100", "one_per_20", "source_p50", "source_p90")


def read(path):
    return json.loads(path.read_bytes())


def verified_networks(folder):
    nets = {}
    for mode, seed in product(MODES, SEEDS):
        state = torch.load(folder / f"{mode}_{seed}.pt", map_location="cpu", weights_only=True)
        net = nn.Sequential(nn.Conv2d(1, 8, 3), nn.ReLU(), nn.Flatten(), nn.Linear(8, 1)).eval()
        net.load_state_dict(state, strict=True)
        assert [a.dtype for a in state.values()] == [torch.float32]*4
        assert sum(p.numel() for p in net.parameters()) == 89
        nets[mode, seed] = net, [a.detach().numpy() for a in state.values()]
    return nets


def predict(raw, nets):
    decibels = 10*np.log10(raw.astype("f8"))
    assert np.isfinite(decibels).all()
    vectors = np.clip((decibels - np.median(decibels, axis=(-1, -2), keepdims=True))/12, -1, 1)
    vectors = vectors.astype("f4").reshape(-1, 9)
    output, numpy_outputs, errors = {}, {}, {}
    for mode in MODES:
        torch_preds, np_preds = [], []
        for seed in SEEDS:
            net, (w, b, h, c) = nets[mode, seed]
            # Float64 evaluation of the learned coefficients, independently of the framework.
            hidden = np.maximum(np.einsum("ij,kj->ik", vectors.astype("f8"), w.reshape(8, 9)) + b, 0)
            nominal = expit(hidden @ h.ravel() + c[0])
            with torch.inference_mode():
                reference = np.concatenate([
                    net(torch.from_numpy(vectors[i:i+16384].reshape(-1, 1, 3, 3))).flatten().sigmoid().numpy()
                    for i in range(0, len(vectors), 16384)
                ])
            error = float(np.max(np.abs(nominal-reference)))
            assert error < 2e-6
            errors[f"{mode}_{seed}"] = error
            torch_preds.append(reference)
            np_preds.append(nominal)
        output[mode] = np.mean(torch_preds, axis=0)
        numpy_outputs[mode] = np.mean(np_preds, axis=0)
    return output, numpy_outputs, errors


def native_indices(xml, ll):
    doc = ET.parse(xml)
    head = doc.find(".//adsHeader")
    assert head.findtext("polarisation") == "VH" and head.findtext("productType") == "GRD"
    a = np.asarray(sorted(tuple(float(v.findtext(k)) for k in ("line","pixel","longitude","latitude"))
                          for v in doc.findall(".//geolocationGridPoint")))
    axes = [np.unique(a[:, j]) for j in (0, 1)]
    forward = RegularGridInterpolator(axes, a[:, 2:].reshape(len(axes[0]), len(axes[1]), 2))
    rc = LinearNDInterpolator(a[:, 2:], a[:, :2])(ll)
    for _ in range(4):
        j = np.stack([(forward(rc+d)-forward(rc-d))/0.2 for d in ([.1, 0], [0, .1])], axis=-1)
        rc += np.linalg.solve(j, (ll-forward(rc))[..., None])[..., 0]
    assert np.max(np.abs(forward(rc)-ll)) < 1e-8
    return rc,forward


def measure_pitch(xml, ll):
    rc,forward=native_indices(xml,ll)
    rc = np.rint(rc)
    anchor = forward(rc)
    earth = Geod(ellps="WGS84")
    pitch = np.array([earth.inv(*anchor.T, *forward(rc+step).T)[2] for step in ([12, 0], [0, 12])])
    return np.all((pitch >= 108) & (pitch <= 132), axis=0)


def rank_metrics(y, s):
    delta = s[y==1,None]-s[y==0][None,:]
    auc = np.mean((delta>0)+.5*(delta==0))
    # At tied scores each positive shares precision at the common score cut.
    precision = [np.mean(y[s>=v]) for v in s[y==1]]
    return {"auroc":float(auc), "ap":float(np.mean(precision))}


def source(project, data, nets, manifest):
    src = project/"denmark_source_transfer"
    with np.load(src/"private/coarse_source.npz") as z:
        raw, y, group, held = [z[k] for k in ("power","y","scene","held")]
    admissions = sorted(read(project/"external_focused_objects/admission.json"), key=lambda a:(a["date"],a["slc"]))
    cache = data/"external_focused_objects"
    products = {a["slc"] for a in admissions}
    labels = defaultdict(list)
    with (project/"engineering_local/SLCvalidation.csv").open(encoding="utf-8-sig", newline="") as f:
        for obs in csv.DictReader(f):
            if obs["SLC_product_identifier"] in products:
                key = obs["SLC_product_identifier"], round(float(obs["detect_lon"]),7), round(float(obs["detect_lat"]),7)
                labels[key].append((obs["detect_id"], obs["confidence"].upper(), obs["is_vessel"].lower()))
    rejected, fine_fit = 0, 0
    for i, a in enumerate(admissions):
        with np.load(cache/a["slc"]/"windows.npz") as q:
            ll, fine_y = q["ll"], q["y"]
        assert len(np.unique(ll,axis=0)) == len(ll)
        for (x0,y0), label in zip(ll,fine_y):
            records = labels[a["slc"], round(float(x0),7), round(float(y0),7)]
            assert len({v[0] for v in records})==1
            assert any(v[1] in ("HIGH","MEDIUM") for v in records)
            assert {v[2] for v in records if v[2] in ("true","false")}=={("false","true")[int(label)]}
        keep = measure_pitch(cache/a["grd_measured"]/"vh.xml", ll)
        assert np.array_equal(y[group==i], fine_y[keep])
        assert np.all(held[group==i] == a["source_holdout"])
        rejected += int((~keep).sum())
        if not a["source_holdout"]:
            fine_fit += len(fine_y)
    scores, np_scores, errors = predict(raw[held],nets)
    metrics = {}
    for mode in MODES:
        values = rank_metrics(y[held], np_scores[mode])
        for key, val in values.items():
            assert abs(val-manifest["source_holdout"][mode][key])<1e-12
        metrics[mode] = values
    audits = read(src/"source.json")["seed_metrics"]
    changed = {}
    for seed in SEEDS:
        train_y, train_g = y[~held], group[~held]
        rng = np.random.default_rng(seed+100)
        shuffled = train_y.copy()
        for g in np.unique(train_g):
            ids = np.flatnonzero(train_g==g)
            shuffled[ids] = train_y[rng.permutation(ids)]
            assert sum(shuffled[ids])==sum(train_y[ids])
        h = hashlib.sha256()
        schedule = np.random.default_rng(seed)
        for _ in range(192):
            ix = schedule.integers(0, len(train_y), 32)
            aug = int(schedule.integers(8))
            h.update(np.r_[ix,aug].astype("<i8").tobytes())
        a,b = [audits[f"{m}_{seed}"]["training"] for m in MODES]
        assert a["initial_parameters_sha256"]==b["initial_parameters_sha256"]
        assert a["sample_and_augmentation_order_sha256"]==b["sample_and_augmentation_order_sha256"]==h.hexdigest()
        changed[str(seed)] = int((shuffled!=train_y).sum())
        assert a["n_changes_to_training_labels"]==0 and b["n_changes_to_training_labels"]==changed[str(seed)]
    counts = {tag:dict(dates=len({a["date"] for a in admissions if a["source_holdout"]==side}),
                      scenes=int(len(np.unique(group[held==side]))), ships=int(y[held==side].sum()),
                      explicit_nonships=int((y[held==side]==0).sum())) for tag,side in (("fit",False),("holdout",True))}
    return dict(source="Public author SLC instance identities anchored to same-pass VH GRD power",
                original_fit_centers=fine_fit, excluded_by_physical_spacing=rejected,
                fine_labels_cross_checked=len(y)+rejected, coarse_labels_cross_checked=len(y),counts=counts,
                network_parameters=89, optimizer_steps=192, batch=32, seeds=list(SEEDS),
                shuffled_label_changes=changed, shared_initial_state_and_schedules_verified=True,
                independent_numpy_holdout_metrics=metrics, max_numpy_framework_probability_error=max(errors.values()))


def box_counts(arr, width):
    return sliding_window_view(np.pad(arr.astype("u1"),width//2), (width,width)).sum((-2,-1),dtype="i2")


def polygon_from_runs(xy, core):
    if not core.any():
        return Polygon()
    corners = (xy[:-1,:-1]+xy[:-1,1:]+xy[1:,:-1]+xy[1:,1:])/4
    strips = []
    for r, cells in enumerate(core):
        ends, = np.nonzero(np.diff(np.r_[False,cells,False]))
        for lo,hi in ends.reshape(-1,2):
            strips.append(Polygon(np.vstack((corners[r-1,lo-1:hi],corners[r,lo-1:hi][::-1]))))
    return unary_union(strips)


def utc(s):
    v = datetime.fromisoformat(s.replace("Z","+00:00"))
    return v.astimezone(timezone.utc).replace(tzinfo=None) if v.tzinfo else v


def geo_data(data):
    folder = data/"north_atlantic_source_check"
    # This collection was registered before grid generation.
    name = "s1a-iw-raw-s-vh-20240311"
    files = list((folder/"instrument_cache").glob(name+"*/matched_local.geojson"))
    assert len(files)==1
    ident = files[0].parent.name.removesuffix(".zarr").upper().split("-")
    assert len(ident)==9
    candidates={}
    for listing in (data/"independent_pass_inventory/catalog_cache").glob("cmr*.json"):
        for product_id,record in read(listing).items():
            if product_id.startswith(ident[0]+"_IW_RAW__") and ("_"+"_".join(ident[5:9])+"_") in product_id:
                candidates[product_id]=record
    assert len(candidates)==1
    parent=unary_union([shapely.make_valid(Polygon(path)) for path in next(iter(candidates.values()))["points"]])
    mesh = [f for f in read(files[0])["features"] if f["properties"]["index"] in GROUPS]
    assert len(mesh)==len(GROUPS)
    zones = [shapely.make_valid(shape(f["geometry"])) for f in read(folder/"zones.geojson")["features"]
             if int(f["properties"]["mrgid"])==5686]
    ocean = [shapely.make_valid(shape(f["geometry"])) for f in
             read(data/"independent_pass_inventory/catalog_cache/ocean.json")["features"]]
    regions, times = {}, {}
    for f in mesh:
        a = f["properties"]
        assert a["swath"]=="IW1"
        g = int(a["index"])
        burst = shape(f["geometry"])
        regions[g] = unary_union([v.intersection(burst) for v in zones]).intersection(
            unary_union([v.intersection(burst) for v in ocean]))
        t0,t1 = utc(a["first_measured_utc"]),utc(a["last_estimated_utc"])
        times[g] = t0 + (t1-t0)/2
    return regions, times, parent


def validate_echo(data, g):
    location=data/"norway_rd_search/private"/str(g)
    xmlroot=data/"north_atlantic_source_check/instrument_cache"
    path,=xmlroot.glob(f"s1a-iw-raw-s-vh-20240311*/shape{g}.json")
    layout=read(path)
    h,w=layout["chunk_grid"]["configuration"]["chunk_shape"]
    rows,cols=layout["shape"]
    assert layout["data_type"]=="complex64"
    packet=read(location/"headers.json")["attributes"]["metadata"]
    assert len(packet)==rows and all(p["signal_type_name"]=="echo" and p["sync_marker_valid"]
        and not p["error_flag"] and p["swath_number"]==10 and p["range_decimation"]==8 for p in packet)
    p=packet[0]
    fs=4*37.53472224e6*3/7
    n=round(fs*p["tx_pulse_length"])
    samples=np.arange(n)/fs
    replica=np.exp(2j*np.pi*(p["tx_pulse_start_freq"]*samples+p["tx_ramp_rate"]*samples**2/2)).astype("c8").astype("c16")
    replica=replica.conj()/np.linalg.norm(replica)
    hann=np.hanning(64)
    spectrum=np.load(location/"power.npy",mmap_mode="r")
    assert spectrum.shape==((rows-64)//16+1,64,cols-n+1)
    @lru_cache(maxsize=32)
    def chunk(row,col):
        payload=(location/"chunks"/f"{row}_{col}.zst").read_bytes()
        return np.frombuffer(zstandard.ZstdDecompressor().decompress(payload,max_output_size=h*w*8),"<c8").reshape(h,w)
    errs=[]
    for frame,column in product((0,len(spectrum)//2,len(spectrum)-1),(0,spectrum.shape[2]//2,spectrum.shape[2]-1)):
        rr=np.arange(frame*16,frame*16+64)
        cc=np.arange(column,column+n)
        slice_=np.empty((64,n),"c8")
        for block_y,block_x in product(np.unique(rr//h),np.unique(cc//w)):
            hit_y,hit_x=rr//h==block_y,cc//w==block_x
            slice_[np.ix_(hit_y,hit_x)]=chunk(block_y,block_x)[np.ix_(rr[hit_y]%h,cc[hit_x]%w)]
        rc=slice_.astype("c16") @ replica
        power=np.abs(np.fft.fftshift(np.fft.fft(rc*hann)))**2/np.dot(hann,hann)
        errs.append(float(np.max(abs(power-spectrum[frame,:,column]))/np.max(power)))
    assert max(errs)<3e-6
    return dict(raw_shape=[rows,cols], raw_type=layout["data_type"], spectral_shape=list(spectrum.shape),
                inspected_spectral_bins=64*len(errs), max_error_relative_to_vector_peak=max(errs))


def projected_probe(root,g,xml,native_rc,timing_origin):
    c=299792458.0
    carrier=float(xml.findtext(".//radarFrequency"))
    nodes=np.asarray(sorted([float(p.findtext(k)) for k in ("line","pixel","longitude","latitude","height")]
                            for p in xml.findall(".//geolocationGridPoint")))
    ax=[np.unique(nodes[:,j]) for j in (0,1)]
    forward=RegularGridInterpolator(ax,nodes[:,2:].reshape(len(ax[0]),len(ax[1]),3))
    to_ecef=Transformer.from_crs(4979,4978,always_xy=True)
    doc=ET.parse(root/read(HERE.parent/"norway_rd_search/geometry.json")["precise_orbit"])
    epoch=datetime(2024,3,11,15,43,17)
    orb=[]
    for v in doc.findall(".//OSV"):
        dt=(utc(v.findtext("UTC").removeprefix("UTC="))-epoch).total_seconds()
        if abs(dt)<=180:
            orb.append([dt,*[float(v.findtext(k)) for k in ("X","Y","Z","VX","VY","VZ")]])
    o=np.asarray(orb)
    spline=CubicHermiteSpline(o[:,0],o[:,1:4],o[:,4:7],extrapolate=False)
    clock=read(root/str(g)/"clock.json")
    times=np.asarray(clock["centres_s"])
    tau0=clock["rank_swst_s"]
    tx, vt=spline(times-tau0),spline(times-tau0,1)
    rx, vr=spline(times),spline(times,1)
    power=np.load(root/str(g)/"power.npy",mmap_mode="r")
    steps=np.arange(len(times))
    returned=[]
    for dr,dc in product((-3,3),repeat=2):
        lon,lat,height=forward(native_rc+[dr+1.5,dc+1.5]).T
        xyz=np.column_stack(to_ecef.transform(lon,lat,height))
        a=tx[None,:,:]-xyz[:,None,:]
        d1=np.linalg.norm(a,axis=2)
        b=rx-xyz[:,None,:]+vr*(2*d1/c-tau0)[:,:,None]
        d2=np.linalg.norm(b,axis=2)
        speed=(a*vt).sum(axis=2)/d1+(b*vr).sum(axis=2)/d2
        freq=32-64*clock["pri_s"]*carrier*speed/c
        cols=((d1+d2)/c-timing_origin)*(4*37.53472224e6*3/7)
        v0=np.floor(freq).astype(int)
        x0=np.floor(cols).astype(int)
        assert (x0>=0).all() and (x0<power.shape[2]-1).all()
        v,x=freq-v0,cols-x0
        value=np.zeros_like(cols)
        for df,wf in ((0,1-v),(1,v)):
            for dx,wx in ((0,1-x),(1,x)):
                value+=power[steps,(v0+df)%64,x0+dx]*wf*wx
        returned.append(value.mean(axis=1))
    return np.mean(returned,axis=0)


def validate_measurements(data,g,p,xy,core,mask,focus,rd):
    root=data/"norway_rd_search/private"
    folder,=(root/"grd_overview").glob("*_"+p["suffix"])
    xml=root/"official_xml"/folder.name/"annotation_vh.xml"
    assert ET.parse(xml).findtext(".//adsHeader/absoluteOrbitNumber")=="52936"
    candidates=np.flatnonzero(core[mask])
    if not len(candidates):
        candidates=np.arange(int(mask.sum()))
    take=candidates[np.linspace(0,len(candidates)-1,min(32,len(candidates)),dtype=int)]
    inverse=Transformer.from_crs(3035,4326,always_xy=True)
    ll=np.column_stack(inverse.transform(*xy[mask][take].T))
    rc,_=native_indices(xml,ll)
    rc=np.rint((rc-1.5)/12).astype(int)*12
    with tifffile.TiffFile(BytesIO((folder/"header.bin").read_bytes())) as reader:
        page=reader.pages[2]
        assert int(page.predictor)==1 and int(page.compression)==8 and reader.byteorder=="<"
        h,w=page.tilelength,page.tilewidth
        across=(page.shape[1]+w-1)//w
        offsets,lengths=page.dataoffsets,page.databytecounts
    @lru_cache(maxsize=32)
    def block(k):
        packed=(folder/f"{offsets[k]}_{lengths[k]}.bin").read_bytes()
        assert len(packed)==lengths[k]
        return np.frombuffer(zlib.decompress(packed),"<u2").reshape(h,w)
    def at(i,j):
        return float(block((i//h)*across+j//w)[i%h,j%w])**2
    reproduced=[]
    for center in rc:
        vals=[]
        for dr,dc in product((-3,3),repeat=2):
            r,c=center+[dr,dc]
            i,u=divmod(r,4)
            j,v=divmod(c,4)
            vals.append(sum(at(i+di,j+dj)*a*b for di,a in ((0,1-u/4),(1,u/4)) for dj,b in ((0,1-v/4),(1,v/4))))
        reproduced.append(np.mean(vals))
    error=float(np.max(np.abs(np.asarray(reproduced)-focus[mask][take])))
    assert error<1e-8
    rd_original=rd[mask][take]
    new_rd=projected_probe(root,g,ET.parse(xml),rc,p["range_origin_s"])
    rd_error=float(np.max(np.abs(new_rd-rd_original)/rd_original))
    assert rd_error<1e-7
    return dict(checked=len(take),points_from="search_core" if core.any() else "common_support",
                max_absolute_COG_power_error=error, max_relative_RD_ground_projection_error=rd_error,
                valid_subpoint_time_windows=4*85*len(take))


def grid_check(data, nets, manifest, regions, parent):
    peaks = defaultdict(list)
    domains, summary, errors = {}, {}, {}
    to_lonlat = Transformer.from_crs(3035,4326,always_xy=True)
    for g in GROUPS:
        log = read(HERE.parent/"norway_rd_search"/f"grid_{g}.json")
        assert log["polarization"]=="VH" and log["epsg"]==3035 and not log["used_references"]
        ring_domains=[]
        for part, p in enumerate(log["parts"]):
            path = data/"norway_rd_search/private"/str(g)/("sea_"+p["suffix"]+".npz")
            with np.load(path) as f:
                mask, saved, rd, focus = [f[k] for k in ("mask","core","power","reference")]
                xy = np.full(mask.shape+(2,),np.nan)
                xy[mask] = f["xy"]
            valid = mask & np.isfinite(rd) & np.isfinite(focus) & (rd>0) & (focus>0)
            core = (box_counts(valid,3)==9) & (box_counts(valid,13)-box_counts(valid,5)>=100)
            assert np.array_equal(core,saved) and int(core.sum())==p["search_core"]
            assert int(valid.sum())==p["common"]==p["support_all_85"]
            spacing = [float(np.nanmedian(np.linalg.norm(np.diff(xy,axis=d),axis=-1))) for d in (0,1)]
            assert np.allclose(spacing,manifest["input_grids"][f"{g}_{part}"]["spacing_medians_m"],atol=1e-8,rtol=0)
            assert all(108<=v<=132 for v in spacing)
            shapely.prepare(regions[g])
            outside = int(np.count_nonzero(~shapely.contains_xy(regions[g], *to_lonlat.transform(*xy[core].T))))
            assert outside==0
            outside_parent = int(np.count_nonzero(~shapely.contains_xy(parent, *to_lonlat.transform(*xy[core].T))))
            ring_domains.append(polygon_from_runs(xy,core))
            info = dict(paired_finite_positive=int(valid.sum()),search_core=int(core.sum()),core_outside_public_water=outside,
                        both_axis_median_step_m=spacing, core_outside_parent_catalogue=outside_parent)
            info["physical_source_samples"]=validate_measurements(data,g,p,xy,core,mask,focus,rd)
            summary[f"{g}_{part}"] = info
            if not np.any(core):
                continue
            if np.array_equal(rd[core],focus[core]):
                raise ValueError("Two physical channels are identical.")
            rr,cc = np.where(core)
            for domain,field in (("rd",rd),("focused",focus)):
                patch = sliding_window_view(field,(3,3))[rr-1,cc-1]
                score,np_score,max_err = predict(patch,nets)
                errors[f"{g}_{part}_{domain}"] = {key:float(val) for key,val in max_err.items()}
                for m in MODES:
                    name = m+"_"+domain
                    # Framework float32 preserves the release tie convention. Every score was
                    # also independently reconstructed from the six sets of coefficients above.
                    layer=np.full(mask.shape,-np.inf)
                    layer[rr,cc]=score[m]
                    local=core & (layer==sliding_window_view(np.pad(layer,1,constant_values=-np.inf),(3,3)).max((-1,-2)))
                    for r,c in zip(*np.nonzero(local)):
                        peaks[name].append((float(layer[r,c]),g,part,int(r),int(c),*xy[r,c]))
        boundary = unary_union(ring_domains)
        published = shapely.from_wkb((data/HERE.name/f"domain_{g}.wkb").read_bytes())
        diff = boundary.symmetric_difference(published).area
        assert diff < 0.01 and abs(boundary.area/1e6-manifest["by_group_area"][str(g)])<1e-8
        domains[g] = boundary
    area = unary_union(list(domains.values())).area/1e6
    assert abs(area-manifest["area_km2"])<1e-8
    to_projected = Transformer.from_crs(4326,3035,always_xy=True).transform
    parent_water = unary_union(list(regions.values())).intersection(parent)
    clipped = transform(to_projected,shapely.segmentize(parent_water,.001))
    within = unary_union(list(domains.values())).intersection(clipped).area/1e6
    in_parent = unary_union(list(domains.values())).intersection(transform(to_projected,shapely.segmentize(parent,.001))).area/1e6
    return domains, peaks, dict(parts=summary,unique_footprint_km2=area,
                baseline_echo_reconstruction={str(g):validate_echo(data,g) for g in GROUPS},
                overlap_parent_catalogue_km2=in_parent,
                overlap_parent_catalogue_water_km2=within, outside_reference_frame_km2=area-within,
                area_overlay_method="Intersect water, burst union and parent catalogue polygon in geographic coordinates, densify <=0.001 degree before projection into EPSG:3035, intersect actual cell union.",
                repeated_footprint_km2=(sum(d.area for d in domains.values())/1e6-area),
                max_numpy_framework_probability_error_by_product_and_seed=errors)


def deduplicate(rows):
    ordered=sorted(rows,key=lambda row:(-row[0],*row[1:5]))
    coords = np.asarray([v[-2:] for v in ordered])
    tree = cKDTree(coords)
    removed = np.zeros(len(ordered),dtype=bool)
    counts=Counter()
    result=[]
    for i,row in enumerate(ordered):
        if removed[i]:
            continue
        result.append(row)
        later = [j for j in tree.query_ball_point(coords[i],240) if j>i and not removed[j]]
        for j in later:
            counts["cross_burst" if row[1]!=ordered[j][1] else "same_burst"]+=1
        removed[later] = True
    assert len(ordered)==len(result)+sum(counts.values())
    return result,dict(counts)


def interpolate(path,regions,times,domains):
    tracks=defaultdict(lambda:defaultdict(set))
    for key,t,x,y in read(path):
        tracks[key][utc(t)].add((x,y))
    reports, reference={},defaultdict(dict)
    transform=Transformer.from_crs(4326,3035,always_xy=True)
    for g,t in times.items():
        broad=active=0
        for key,records in tracks.items():
            ts=sorted(records)
            j=bisect_left(ts,t)
            if j==len(ts) or (j==0 and ts[0]!=t):
                continue
            lo,hi=ts[j] if ts[j]==t else ts[j-1],ts[j]
            if max((t-lo).total_seconds(),(hi-t).total_seconds())>30 or max(len(records[v]) for v in (lo,hi))>1:
                continue
            a,b=[np.asarray(next(iter(records[v])),dtype=float) for v in (lo,hi)]
            ll=a if hi==lo else a+(b-a)*((t-lo)/(hi-lo))
            if regions is not None and not regions[g].covers(Point(ll)):
                continue
            broad+=1
            xy=np.asarray(transform.transform(*ll))
            if domains[g].covers(Point(xy)):
                active+=1
                reference[key][g]=xy
        reports[str(g)]={"catalogue_eligible":broad,"effective_sea_eligible":active}
    return reference,reports


def exact_sparse_matching(rows,ref,radius):
    choices=[]
    for by_group in ref.values():
        edges=[(None,0.0)]
        for g,xy in by_group.items():
            ids=np.where(rows[:,2]==g)[0]
            d=np.linalg.norm(rows[ids,4:6]-xy,axis=1)
            edges.extend((int(i),float(v)) for i,v in zip(ids,d) if v<=radius)
        choices.append(edges)
    best=(1,float("inf"))
    distances=[]
    for combination in product(*choices):
        used=[i for i,d in combination if i is not None]
        if len(used)!=len(set(used)):
            continue
        vals=[d for i,d in combination if i is not None]
        candidate=(-len(used),sum(vals))
        if candidate<best:
            best,distances=candidate,vals
    return distances


def extended(data, original, times, domains, rows):
    published = read(HERE/"extended_reference.json")
    root = data/HERE.name
    path = root/"full_audited_water_reference/historical_vertices.json"
    vertices = read(path)
    key_times = defaultdict(set)
    for k,t,x,y in vertices:
        key_times[k, utc(t)].add((x,y))
    to_wgs = Transformer.from_crs(3035,4326,always_xy=True).transform
    entire = unary_union(list(domains.values()))
    bbox = transform(to_wgs,entire.buffer(4000)).envelope
    # API query rounded its envelope to five decimal degrees.
    assert all(bbox.buffer(0.00001).covers(Point(x,y)) for _,_,x,y in vertices)
    query = dict(vertices=len(vertices), distinct_keys=len({k for k,t in key_times}),
                 timestamp_conflicts=sum(len(v)>1 for v in key_times.values()),
                 query_buffer_m=4000, query_encloses_all_core_cells=bbox.covers(transform(to_wgs,entire)))
    assert query==published["public_request"]
    complete, per_group = interpolate(path,None,times,domains)
    def pairs(ref):
        return {(k,g) for k,values in ref.items() for g in values}
    earlier, expanded = pairs(original), pairs(complete)
    difference=max([float(np.linalg.norm(complete[k][g]-original[k][g])) for k,g in earlier&expanded],default=0)
    assert abs(difference-published["maximum_difference_for_shared_contact_m"])<1e-6
    counts=dict(initial_known_keys=len(original), requeried_keys_in_search=len(complete),
                initial_contacts=len(earlier), requeried_contacts=len(expanded),
                added_contacts=len(expanded-earlier),lost_contacts=len(earlier-expanded),
                per_burst_contacts={k:v["effective_sea_eligible"] for k,v in per_group.items()})
    assert all(published[k]==v for k,v in counts.items())
    baseline={}
    for ai, arm in enumerate(ARMS):
        for si, rule in enumerate(RULES):
            baseline[arm+"/"+rule]=rows[(rows[:,0]==ai)&(rows[:,1]==si)]
    with np.load(data/"norway_rd_search/private/blind_positions.npz") as f:
        for arm in f.files:
            a=f[arm]
            pad=np.zeros((len(a),6))
            pad[:,2]=a[:,0]
            pad[:,4:]=a[:,1:]
            baseline["classical/"+arm]=pad
    output={}
    for arm,a in baseline.items():
        by_radius={str(r):len(exact_sparse_matching(a,complete,r)) for r in (120,200,240)}
        output[arm]=dict(total=len(a),matches_by_radius_m=by_radius)
    assert output==published["matches"]
    assert not published["whole_sea_reference_complete"] and published["true_precision"] is None and published["true_false_alarm_rate"] is None
    return dict(public_request=query, **counts, max_difference_shared_m=difference, matched_settings=len(output),
                settings_by_radius=output, unidentified_emissions_and_reference_completeness="unknown")


def run(project,data):
    torch.set_num_threads(2)
    manifest=read(HERE/"blind.json")
    official=read(HERE/"results.json")
    assert not manifest["positions_used_in_scoring"]
    nets=verified_networks(project/"denmark_source_transfer/private")
    src=source(project,data,nets,manifest)
    geo,times,parent=geo_data(data)
    domains,peaks,grid=grid_check(data,nets,manifest,geo,parent)
    ref,counts=interpolate(data/"north_atlantic_source_check/historical_vertices.json",
                           {g:r.intersection(parent) for g,r in geo.items()},times,domains)
    assert counts==official["reference_contacts"] and len(ref)==official["unique_evaluable_interpolated_tracks"]
    assert official["whole_sea_precision"] is None and official["whole_sea_false_alarm_density"] is None
    local=data/HERE.name/"blind.npz"
    assert hashlib.sha256(local.read_bytes()).hexdigest()==manifest["blind_file_sha256"]==official["blind_sha256"]
    with np.load(local) as f:
        rows=f["rows"]
    assert rows.shape[1]==6 and np.isfinite(rows).all()
    area=grid["unique_footprint_km2"]
    caps=[int(area//v) for v in (100,20)]
    assert caps==manifest["caps"]
    emissions={}
    total_records=0
    for ai,arm in enumerate(ARMS):
        kept,eliminated=deduplicate(peaks[arm])
        em=manifest["emissions"][arm]
        assert len(peaks[arm])==em["local_maxima"] and len(kept)==em["after_spatial_dedup"]
        schemes=[kept[:cap] for cap in caps]+[[r for r in kept if r[0]>=t] for t in (.5,.9)]
        counts_arm={}
        for si,(name,choice) in enumerate(zip(RULES,schemes)):
            emitted=rows[(rows[:,0]==ai)&(rows[:,1]==si)]
            rebuilt=np.asarray([(ai,si,r[1],r[0],*r[-2:]) for r in choice]).reshape(-1,6)
            assert np.array_equal(emitted,rebuilt), (arm,name)
            assert len(choice)==em[name] and len(choice)==official["matched"][arm][name]["emitted"]
            total_records+=len(choice)
            hits={}
            for r in (120,200,240):
                distances=exact_sparse_matching(emitted,ref,r)
                n=len(distances)
                answer=official["matched"][arm][name]["within_radius_m"][str(r)]
                assert [answer["hits"],answer["reference_without_match"],answer["alarms_without_matched_track"]]==[n,len(ref)-n,len(choice)-n]
                if n:
                    assert abs(float(np.median(distances))-answer["distance_median_m"])<1e-6
                else:
                    assert answer["distance_median_m"] is None
                hits[str(r)]=n
            counts_arm[name]=dict(emitted=len(choice),hits=hits)
        emissions[arm]=dict(raw_peaks=len(peaks[arm]),kept=len(kept),suppressed=eliminated,rules=counts_arm)
    assert total_records==len(rows)
    extended_check=extended(data,ref,times,domains,rows)
    return dict(verified=True,source=src,target=grid,cnn_points_per_arm=sum(p["search_core"] for p in grid["parts"].values()),
                caps=caps,reference_by_burst=counts,unique_interpolated_records=len(ref),all_blind_records_matched=total_records,
                emissions=emissions, expanded_reference=extended_check,
                scope="Two historically selected bursts; unique historic AIS tracks with reports on both sides within 30 s. The initial selection clipped to the parent catalogue water; the additional reference query covers both complete search polygons. Whole-sea precision and false-alarm density are unavailable.",
                target_measurement="VH IW1 signed-Doppler-band ground projection from measured echo; same-pass focused VH GRD is a separate input. CNN receives 3x3 local relative dB values on a roughly 120 m lattice.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("data",type=Path)
    args=p.parse_args()
    summary=run(args.project,args.data)
    (HERE/"verification.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf8")

