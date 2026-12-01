"""Pool separate observation exposures after verifying role, density, and cross-boundary conservation."""
from collections import Counter,defaultdict
from shorelines import HERE,LAYERS,REGIONS,scan
from breakdown import DAYS,MODELS,CUTS,measurements


def merge(tables):
    total=Counter()
    for d in tables:total.update(d)
    return dict(total)


def pool():
    daily=[scan.read(HERE/f"summary_{day}.json") for day in DAYS]
    total=sum(d["area"]["total_cells"] for d in daily)
    assert total==8019739
    cross=merge(d["area"]["by_natural_earth_and_gshhg_cell_count"] for d in daily)
    source=scan.read(HERE.parent/"peak_aligned_identity/pooled.json")["full_supported"]
    pooled={}
    for coast in LAYERS:
        layers=[d["layers"][coast] for d in daily]
        areas=[d["area"]["maps"][coast] for d in daily]
        cells=merge(a["cells"] for a in areas)
        area={k:v*.0004 for k,v in cells.items()}
        refs={k:merge(v["reference_roles"][k] for v in layers) for k in REGIONS}
        missing={k:merge(v["nominal_reference_outside_supported_by_region"][k] for v in layers) for k in REGIONS}
        author={k:merge(v["map_region_then_author_reference_region"][k] for v in layers)
                for k in layers[0]["map_region_then_author_reference_region"]}
        assert sum(cells.values())==total
        assert sum(v.get("ship",0) for v in refs.values())==source["ships"]
        out={}
        for model in MODELS:
            for cut in CUTS:
                key=model+"/"+cut
                prior=source["models"][model]["locked"][cut]
                if prior is None:
                    out[key]=None;continue
                pieces=[v["models"][key] for v in layers]
                records={}
                for name in REGIONS:
                    rows=[p["regions"][name] for p in pieces]
                    records[name]=dict(alarm_roles=merge(r["alarm_roles"] for r in rows),
                         matched_ship_references=sum(r["matched_ship_references"] for r in rows))
                vals=measurements(area,refs,records)
                assert merge(q["alarm_roles"] for q in vals.values())==prior["breakdown"]
                assert sum(q["false_negatives"] for q in vals.values())==prior["fn"]
                assert sum(q["benchmark_additional_alarms"] for q in vals.values())==prior["fp"]
                diag={}
                off={}
                for kind in ("tp","explicit_nonship","duplicate","ignored"):
                    diag[kind]=merge(p["alarm_region_then_reference_region_by_role"].get(kind,{}) for p in pieces)
                    off[kind]=sum(v for k,v in diag[kind].items() if k.split("/")[0]!=k.split("/")[1])
                    assert sum(diag[kind].values())==prior["breakdown"].get(kind,0)
                out[key]=dict(regions=vals,crossing_alarm_reference_region_counts=off,
                              alarm_region_then_reference_region_by_role=diag,full_area_reproduced=prior)
        pooled[coast]=dict(cells=cells,area_km2=area,reference_roles=refs,nominal_refs_outside_support=missing,
             xview_reference_bands_diagnostics=author,models=out,
             area_within_20m_of_2km_km2=.0004*sum(a["cells_within_20m_of_2km"] for a in areas),
             area_within_200m_of_2km_km2=.0004*sum(a["cells_within_200m_of_2km"] for a in areas))
    matrix=dict(cells=cross,disagreement_km2=.0004*sum(v for k,v in cross.items() if k.split("/")[0]!=k.split("/")[1]))
    scan.dump(HERE/"pooled.json",dict(whole_supported_area_km2=total*.0004,whole_supported_cells=total,
      cross_coastline_products=matrix,maps=pooled,applied_dates=DAYS,port_area_and_metrics=None,
      actual_false_alarms_and_exhaustively_adjudicated_area=None,formal_confirmation_scored=False))
    print(total,flush=True)


if __name__=="__main__":pool()
