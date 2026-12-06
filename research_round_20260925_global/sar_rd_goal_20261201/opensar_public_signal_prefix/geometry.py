"""Check nominal slow-time/range anchors across the measured validation prefix."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from study import fetch_archive, label_map, read_signals, MEMBER, TAPER


OFFSETS = {
    "nominal": (0,0),
    "range_near_64": (0,-64),
    "range_far_64": (0,64),
    "slow_time_earlier_128": (-128,0),
    "slow_time_later_128": (128,0),
}


def check_support(geometry, t, r, length):
    pulses = np.arange(t-length//2,t+length//2)
    columns = np.arange(r-16,r+17)
    if not geometry.valid(pulses[:,None],columns[None,:]).all():
        return None
    return slice(pulses[0],pulses[-1]+1), slice(columns[0],columns[-1]+1)


def contrast(array):
    power = abs(np.fft.fft(array.astype(np.complex128)*TAPER[:,None],axis=0,norm="ortho"))**2
    tail = np.quantile(power[:,8:25],.95)
    outer = np.median(np.concatenate((power[:,:8],power[:,25:]),axis=1))
    if tail<=0 or outer<=0:
        raise ValueError("Zero power in the registered readout")
    return float(10*np.log10(tail/outer))


def anchor(signal, label, pol, safe_root, safe):
    references = label.findall(".//List_of_ships/Ship")
    if not references:
        return []
    geometry = safe.ChipGeometry.from_metadata(label,safe_root,signal.shape)
    relevant_xml = safe._annotation(geometry.safe_path)
    if relevant_xml.findtext(".//adsHeader/polarisation") != pol.upper():
        raise ValueError("Geometry annotation polarization does not match the public waveform")
    group_tags = [label.findtext("SARData/"+name,default="").isdigit()
                  for name in ("L0_burst_id","L1_burst_id")]
    product_sensing_prf = float(relevant_xml.findtext(".//prf"))
    if not product_sensing_prf > 0:
        raise ValueError("Expected positive PRF")
    rows = []
    for item in references:
        role = {"True":"ship","False":"explicit_nonship"}.get(item.findtext("Is_Vessel"))
        confidence = item.findtext("Confidence",default="").upper()
        if role is None or confidence not in {"HIGH","MEDIUM"}:
            continue
        center = item.find("Centroid_Position")
        row = float(center.findtext("Scene_Line"))-1
        r = int(np.floor(float(center.findtext("Scene_Sample"))-.5))
        t = int(np.floor(float(geometry.pulse(row))+.5))
        supported = {str(n):check_support(geometry,t,r,n) is not None for n in (64,128,256)}
        control = {}
        if supported["64"]:
            for name, (dt,dr) in OFFSETS.items():
                bounds = check_support(geometry,t+dt,r+dr,64)
                control[name] = None if bounds is None else contrast(signal[bounds])
        rows.append(dict(role=role,confidence=confidence,prf_hz=product_sensing_prf,
                         frequency_resolution_64_hz=product_sensing_prf/64,
                         l0_l1_indices_available=group_tags, clipped_pulse_origin=bool(geometry.clipped_origin),
                         expected_matrix_height_matches=geometry.expected_height()==len(signal),
                         fully_supported_windows=supported, support_and_rd_quantile_ratio_db=control,
                         annotation_sha256=sha256(geometry.safe_path.read_bytes()).hexdigest()))
    return rows



def event_keys(label):
    product = label.findtext("SARData/SARProduct")
    swath = label.findtext("SARData/SLCSwath")
    for item in label.findall(".//List_of_ships/Ship"):
        status = item.findtext("Is_Vessel")
        confidence = item.findtext("Confidence",default="").upper()
        if status in {"True","False"} and confidence in {"HIGH","MEDIUM"}:
            center = item.find("Centroid_Position")
            pixel = tuple(float(center.findtext(k)) for k in ("SARData_Line","SARData_Sample"))
            yield (product,swath,*pixel)


def summarize(items):
    scores = Counter()
    for obs in items:
        for n, supported in obs["fully_supported_windows"].items():
            scores["supported_"+n] += supported
        contrasts = obs["support_and_rd_quantile_ratio_db"]
        if not contrasts:
            continue
        nominal = contrasts["nominal"]
        for name, ratio in contrasts.items():
            if name!="nominal" and ratio is not None:
                scores[name+"_compared"] += 1
                scores[name+"_nominal_higher"] += nominal>ratio
                scores[name+"_tie"] += nominal==ratio
    scores["unique_events"] = len(items)
    return dict(scores)



def within_group_auc(retained):
    groups = {}
    for (product,swath,*_), (_,obs) in retained.items():
        if obs["fully_supported_windows"]["64"]:
            groups.setdefault((product,swath),[]).append(obs)

    def exact_auc(entries, value):
        ships = np.array([value(obs) for obs in entries if obs["role"]=="ship"])
        nonships = np.array([value(obs) for obs in entries if obs["role"]=="explicit_nonship"])
        differences = ships[:,None]-nonships[None,:]
        return dict(ships=len(ships), nonships=len(nonships), pairs=differences.size,
                    wins=int((differences>0).sum()), ties=int((differences==0).sum()))

    def nominal(obs):
        return obs["support_and_rd_quantile_ratio_db"]["nominal"]

    def adjusted(obs):
        controls = obs["support_and_rd_quantile_ratio_db"]
        return nominal(obs)-float(np.mean([controls[k] for k in OFFSETS if k!="nominal"]))

    result = {}
    for (product,swath), entries in sorted(groups.items()):
        comparable = [obs for obs in entries if None not in obs["support_and_rd_quantile_ratio_db"].values()]
        result.setdefault(product,{})[swath] = dict(nominal_all=exact_auc(entries,nominal),
                                                   nominal_common=exact_auc(comparable,nominal),
                                                   adjusted_common=exact_auc(comparable,adjusted))
    totals = {}
    for field in ("nominal_all","nominal_common","adjusted_common"):
        metrics = [g[field] for parent in result.values() for g in parent.values()]
        pairs = sum(row["pairs"] for row in metrics)
        wins = sum(row["wins"] for row in metrics)
        ties = sum(row["ties"] for row in metrics)
        totals[field] = dict(pairs=pairs,wins=wins,ties=ties,auc=(wins+0.5*ties)/pairs if pairs else None)
    return dict(parent_and_swath=result, pooled_same_group_pairs=totals)

def existing_validation(cache, labels, anchors, public_rows):
    entries = list(cache.glob("*-vh-*-VD_*_rescaled.npy"))
    if len(entries) != 311:
        raise ValueError("Expected the 311 ordinary validation VH files")
    retained = {}
    reports = {}
    crosschecks = Counter()
    chip_keys = set()
    for f in sorted(entries,key=lambda x:int(MEMBER.fullmatch(x.name)[8])):
        match = MEMBER.fullmatch(f.name)
        chip = match[8]
        if chip in chip_keys or chip not in labels:
            raise ValueError("Validation cache has unknown or duplicate assignments")
        chip_keys.add(chip)
        reference = public_rows.get((chip,"vh"))
        if reference:
            crosschecks["prefix_files_with_byte_check"] += 1
            crosschecks["prefix_files_byte_identical"] += sha256(f.read_bytes()).hexdigest()==reference["waveform_sha256"]
        signal = np.load(f,mmap_mode="r",allow_pickle=False)
        if signal.ndim != 2 or signal.shape[1]!=512 or signal.dtype!=np.complex64:
            raise ValueError("Invalid validation signal")
        label = labels[chip]
        observations = anchors(signal,label,"vh")
        for point, obs in zip(event_keys(label),observations,strict=True):
            reports.setdefault(point,set()).add(obs["role"])
            all_ok = obs["fully_supported_windows"]
            strength = tuple(all_ok[k] for k in ("256","128","64"))
            priority = strength + (-int(chip),)
            if point not in retained or priority>retained[point][0]:
                retained[point] = (priority,obs)
    if len(chip_keys)!=len(labels) or crosschecks["prefix_files_with_byte_check"]!=len(public_rows):
        raise ValueError("Validation catalogue and the independently read prefix must close")
    data = {}
    for (product,*_), (_,obs) in retained.items():
        data.setdefault(product,{}).setdefault(obs["role"],[]).append(obs)
    return dict(validation_vh_arrays=len(chip_keys), audited_public_prefix_consistency=dict(crosschecks),
                total_nominal_reference_centers=len(retained),
                same_group_identity_auc=within_group_auc(retained),
                role_disagreement_in_exact_center_deduplication=sum(len(v)>1 for v in reports.values()),
                mother_slc_and_role={product:{role:summarize(obs) for role,obs in role_groups.items()}
                                     for product,role_groups in data.items()})

def main(safe_root, output, cache=None):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    import rc_geolocation as safe

    body,_ = fetch_archive("val","labels")
    labels = label_map(body,"val")
    def read(signal, label, pol):
        return anchor(signal,label,pol,safe_root,safe)

    provenance, rows = read_signals("val","range_compressed_rescaled",labels,anchors=read)
    events = [item for row in rows.values() for item in row["geometry"]]
    roles = Counter(item["role"] for item in events)
    result = dict(validation_only=True, source=provenance, labels_by_role=dict(roles),objects=events,
                  added_scored_area_km2=0)
    if cache is not None:
        result["same_rule_all_val_vh"] = existing_validation(cache, labels, read, rows)
    output.write_bytes((json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n").encode("utf8"))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("safe_annotations",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--ordinary-validation-vh",type=Path)
    args = parser.parse_args()
    main(args.safe_annotations,args.output,args.ordinary_validation_vh)
