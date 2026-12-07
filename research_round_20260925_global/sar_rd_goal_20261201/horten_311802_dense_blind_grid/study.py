"""Compare nested 100 m and 200 m wet cells under one fixed raw RD read."""

from argparse import ArgumentParser
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OLD=ROOT/"horten_311802_blind_water_rd"
S=runpy.run_path(str(OLD/"study.py"))
A=runpy.run_path(str(OLD/"association.py"))


def selections(cells, scores):
    result={}
    for name,arms in scores.items():
        result[name]={}
        for arm,values in arms.items():
            pairs=list(zip(cells,values,strict=True))
            base=[(row,score) for row,(score,_) in pairs]
            broad=S["suppress"]([(row,score) for row,(score,_) in pairs if score>0])
            restrictive=S["suppress"]([(row,score) for row,(score,contrast) in pairs if score>0 and contrast>=8])
            ranked=S["suppress"](base)
            result[name][arm]={"fixed_six":broad,"fixed_six_with_8db":restrictive,"top_9":ranked[:9],"top_13":ranked[:13]}
    return result


def association(selections, true_positions):
    return {o:{arm:{cut:A["match"](group,true_positions) for cut,group in cuts.items()}
               for arm,cuts in arms.items()} for o,arms in selections.items()}


def run():
    specimen=runpy.run_path(str(HERE/"geometry.py"))
    old=json.loads((OLD/"results.json").read_bytes())
    outcome=[]

    def finish(prior, cells, scores):
        density=prior["geometry"]["grid_spacing_m"]
        if density!=100:
            raise ValueError("Actual input did not select the registered dense lattice")
        old_indices=[i for i,row in enumerate(cells) if row.easting_m%200==0 and row.northing_m%200==0]
        old_cells=[cells[i] for i in old_indices]
        old_scores={name:{arm:[values[i] for i in old_indices] for arm,values in series.items()}
                    for name,series in scores.items()}
        shadow=S["counts"](old_cells,old_scores)
        if len(old_cells)!=old["unique_centres_actually_scored"]:
            raise ValueError("Original 200 m centers were not enclosed in supported dense cells")
        for origin,branches in shadow.items():
            for branch in ("six_controls","six_controls_plus_fixed_8db"):
                if branches[branch]!=old["blind_candidates"][origin][branch]:
                    raise ValueError("Nested 200 m control failed the published blind count")
        sets={100:selections(cells,scores),200:selections(old_cells,old_scores)}
        choices={k:{o:{arm:{cut:[row.grid_id for row in g] for cut,g in cuts.items()} for arm,cuts in arms.items()}
                    for o,arms in v.items()} for k,v in sets.items()}
        commitment=sha256(json.dumps(choices,sort_keys=True,separators=(",",":")).encode()).hexdigest()
        print(json.dumps({"pre_ais_candidate_order_sha256":commitment,"dense_centres":len(cells)}),flush=True)
        beam,_,_=S["M"]["verified_receipts"]()
        left,right=map(datetime.fromisoformat,beam["packet_clock"]["packet_group_bounds_utc"])
        clock=left+(right-left)/2
        positions={100:[],200:[]}
        def accept(resolve):
            e,n=A["D"].transform(*resolve(clock))
            for step, domain in ((100,cells),(200,old_cells)):
                if any(max(abs(e-row.easting_m),abs(n-row.northing_m))<=step/2 for row in domain):
                    positions[step].append((e,n))
        reference=S["P"]["REFERENCES"]["apply_to_311802"](accept)
        outcome.append({"dense_blind_receipt":prior,"nested_200m_published_control_reproduced":True,
                        "locked_before_references_candidate_order_sha256":commitment,
                        "positive_matches":{str(step):association(sets[step],positions[step]) for step in (100,200)},
                        "known_positive_in_wet_cells":{str(k):len(v) for k,v in positions.items()},
                        "ais_source_and_scope":reference,"formal_independently_scored_water_km2":0,
                        "protocol_sha256":sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest()})
    S["run"](candidate_consumer=finish,grid_provider=specimen["apply_to_grid"])
    result,=outcome
    return result


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=HERE/"results.json")
    args=parser.parse_args()
    result=run()
    body=(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    args.output.write_bytes(body)
    print(sha256(body).hexdigest())
