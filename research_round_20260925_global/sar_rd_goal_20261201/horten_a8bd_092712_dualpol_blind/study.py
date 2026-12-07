"""Fixed-window third-pass comparison with anonymous candidates and known positives."""
from argparse import ArgumentParser
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys

import numpy as np
from pyproj import Transformer
from shapely.geometry import Point

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PAIR_DIR = ROOT/"horten_a8bd_092712_vv_vh_pair"
PLAN_DIR = ROOT/"horten_a8bd_092712_blind_water_geometry"
DUAL_DIR = ROOT/"horten_194f_vv_vh_synchronous"
REF_DIR = ROOT/"horten_311802_blind_water_rd"
sys.path.insert(0, str(DUAL_DIR))
import blind
sys.path.pop(0)

PAIR = runpy.run_path(str(PAIR_DIR/"study.py"))
A = runpy.run_path(str(REF_DIR/"association.py"))
G = runpy.run_path(str(ROOT/"horten_a8bd_092712_geometry"/"study.py"))
GEO = Transformer.from_crs("EPSG:25832","EPSG:4326",always_xy=True)
UTM = Transformer.from_crs("EPSG:4326","EPSG:25832",always_xy=True)
ARM_NAMES = {"main":"registered_main_lobe","tail":"old_tail"}
PAIR_SHA = "03a7c5e2a5fde54fcc4ad2b67cd02b71acc9b65755f13114ed6aa54be8610e4b"
PROTOCOL_SHA = "24f9dfcd7c9173df1285dfb88c5447922ae38a47f36c50d27cf8e78ce5f2962f"


def save(path, result):
    body=(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    # Allow an exact replay to reuse its already documented pre-reference commitment.
    if path.is_file():
        if path.read_bytes()!=body:
            raise ValueError("An existing result differs from the in-memory replay")
        return
    with path.open("xb") as out:
        out.write(body)


def verify_pair_receipt(receipt):
    fixed = PAIR["exact_json"](PAIR_DIR/"pairs.json", PAIR_SHA)
    science = ("source","acquisition","complete_same_pulse_pairs","unique_archived_science_packets",
               "public_science_bytes_by_polarization","previous_public_geometry_receipt_sha256",
               "previous_public_vh_receipt_sha256","protocol_sha256")
    if any(receipt[key]!=fixed[key] for key in science) or receipt["complete_same_pulse_pairs"]!=64:
        raise ValueError("Real paired waveform coverage changed")
    for arm,current in receipt["matched_packet_audit"].items():
        previous = dict(fixed["matched_packet_audit"][arm])
        previous.pop("range_compression_check")
        if current!=previous:
            raise ValueError("Exact same-pulse packet identity failed")
    for pol,current in receipt["public_indexed_metadata"].items():
        old = fixed["public_indexed_metadata"][pol]
        for key in ("index_sha256","member_bytes","public_annotation_partial_metadata"):
            if current[key]!=old[key]:
                raise ValueError("Same-pulse annotation support changed")


def candidates(scores, rows, domains, origins):
    memberships = {}
    for domain,index in domains.items():
        memberships[domain] = {}
        for origin in origins:
            memberships[domain][origin] = {}
            for arm in ARM_NAMES:
                ranked,_ = blind.candidates(scores[arm,origin], rows, index)
                budget=len(ranked["vh"]["fixed_8db"])
                memberships[domain][origin][arm] = {
                    mode:{"fixed_8db":item["fixed_8db"],"six_only":item["six_only"],
                          "top_10":item["ranked"][:10],"top_at_vh_fixed_8db":item["ranked"][:budget]}
                    for mode,item in ranked.items()
                }
    return memberships


def compare_geometry_and_spectra(rows, context, frames, geom):
    orbital = context["orbit"]
    carrier = context["carrier_hz"]
    origins = context["origins_m"]
    if origins!=geom["geometry"]["range_origin_variants_m"]:
        raise ValueError("Scoring and preplanned slant-range origins differ")
    coords=np.asarray([(r[0],r[1]) for r in rows])
    lon,lat=GEO.transform(coords[:,0],coords[:,1])
    xyz=np.column_stack(G["TRANSFORM"].transform(lon,lat,np.zeros(len(lon))))
    blind.W.METHOD["verify_sign_and_periodicity"]()
    measurements = {}
    for arm,key in ARM_NAMES.items():
        vh=blind.decode(frames[key,"vh"],"vh",None,geom)
        vv=blind.decode(frames[key,"vv"],"vv",vh,geom)
        ranges=np.asarray([blind.P["two_way"](np.broadcast_to(p,(32,3)),vh[2],orbital) for p in xyz])
        if ranges.shape!=(len(xyz),32) or not np.isfinite(ranges).all():
            raise ValueError("Actual slant-range projection failed")
        for origin,first in origins.items():
            tracks=(ranges-first)/vh[3]["range_spacing_m"]
            traces={
                pol:[blind.frequency_scores(channel[0],t,r,carrier) for t,r in zip(tracks,ranges,strict=True)]
                for pol,channel in (("vh",vh),("vv",vv))
            }
            measurements[arm,origin]=blind.reductions(traces)
    return measurements


def run(output, commit_path):
    if sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest()!=PROTOCOL_SHA:
        raise ValueError("The candidate/order/association protocol changed")
    geom = runpy.run_path(str(PLAN_DIR/"study.py"))
    rows,domains,context=geom["prepare"]()
    if not rows or not len(domains["common_range"]):
        raise ValueError("No commonly supported domain to score")
    if len(domains["common_range"])!=len(rows):
        raise ValueError("Expected rows to be the common-range domain")

    def finish(receipt, frames, prior_geometry):
        verify_pair_receipt(receipt)
        scores=compare_geometry_and_spectra(rows,context,frames,prior_geometry)
        selected=candidates(scores,rows,domains,context["origins_m"])
        encoded=json.dumps(selected,sort_keys=True,separators=(",",":")).encode()
        commit=sha256(encoded).hexdigest()
        blind_counts={domain:{origin:{arm:{pol:{cut:len(ids) for cut,ids in cuts.items()}
                     for pol,cuts in pols.items()} for arm,pols in arms.items()}
                     for origin,arms in origins.items()} for domain,origins in selected.items()}
        plan=context["preblind_receipt"]
        save(commit_path, {"protocol_sha256":PROTOCOL_SHA,"candidate_order_sha256":commit,
                           "plan":plan,"frozen_blind_counts":blind_counts,"before_any_reference_query":True})
        print("Blind candidate commitment",commit,flush=True)
        begin,end=map(datetime.fromisoformat,receipt["matched_packet_audit"][ARM_NAMES["main"]]
                              ["fixed_physical_window"]["clock_bounds_utc"])
        clock=begin+(end-begin)/2

        def ref_read():
            positions=[]
            def capture(resolve):
                positions.append(UTM.transform(*resolve(clock)))
            evidence=G["apply_references"](capture)
            if len(positions)!=2 or evidence["unique_references"]!=2:
                raise ValueError("The previous independent two-positive acquisition changed")
            return evidence,positions

        evidence,positions=blind.read_transient_endpoint(ref_read)
        matched={}
        for domain,origins in selected.items():
            refs=[(e,n) for e,n in positions if context["scope"].covers(Point(e,n))
                  and any(max(abs(e-rows[i][0]),abs(n-rows[i][1]))<=100 for i in domains[domain])]
            matched[domain]={"known_positive_in_domain":len(refs),"origins":{}}
            for origin,arms in origins.items():
                matched[domain]["origins"][origin]={
                    arm:{pol:{cut:A["match"](
                        [GridPoint(*rows[i][:2]) for i in ids], refs) for cut,ids in by_cut.items()}
                         for pol,by_cut in by_pol.items()} for arm,by_pol in arms.items()
                }
        result={
            "protocol_sha256":PROTOCOL_SHA,"paired_read_sha256":PAIR_SHA,"plan":plan,
            "candidate_order_sha256":commit,"reference_clock_utc":clock.isoformat(),
            "positive_only_results":matched,"known_positive_total":len(positions),
            "independent_provider_lookup":evidence,"scoreable_independent_water_km2":0,
            "stored_waveforms_or_target_coordinates":0,
        }
        save(output,result)

    PAIR["run"](False,consumer=finish)


class GridPoint:
    def __init__(self, easting, northing):
        self.easting_m=easting
        self.northing_m=northing


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("--blind-commit",required=True,type=Path)
    args=cli.parse_args()
    run(args.output,args.blind_commit)
