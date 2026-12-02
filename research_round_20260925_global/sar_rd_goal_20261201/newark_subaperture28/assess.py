"""Evaluate sealed scores by geodesic one-to-one association on one common complete-day reference."""
from datetime import datetime
from importlib.util import module_from_spec, spec_from_file_location
import sys
from unittest.mock import patch

import numpy as np
import shapely
from shapely.geometry.polygon import orient
from shapely.ops import transform

from compute import HERE, PUB, DATA, PREVIOUS, OLD, READ, digest, save

GATES = (20,50,60,120,200)

def load_previous():
    spec = spec_from_file_location("january_28_evaluation", PUB/"newark_jan28_search/score.py")
    old = module_from_spec(spec)
    spec.loader.exec_module(old)
    return old

def run():
    locked = READ(HERE/"blind.json")
    assert locked["alarm_file_sha256"] == digest(DATA/"water_blind.npz")
    assert locked["domain_file_sha256"] == digest(DATA/"water_domain.npz")
    assert locked["same_as_original_water_and_domain"], "Reduced domain requires rebuilding its geometry and reference qualification."
    with np.load(DATA/"water_domain.npz") as z,np.load(OLD/"water_domain.npz") as original:
        for field in original.files:
            np.testing.assert_array_equal(z[field],original[field])
    old = load_previous()
    with np.load(OLD/"plane_cache.npz") as z,patch.object(old.association,"DATA",OLD),patch.object(old.association,"HERE",PUB/OLD.name),patch.object(old.association,"LOCKS",{18:("","blind.json",old.LOCK)}):
        _,domain,_,_,prior_area = old.association.mesh(18,32618,(z["xyz"],z["basis"],float(z["spacing"])))
    raw_scan = old.scan
    timing, scan_stats = {}, {}
    def count_direct(*args):
        tracks, receipt = raw_scan(*args)
        all_stamps = np.asarray([row[0] for events in tracks.values() for row in events])
        assert np.all(all_stamps == np.floor(all_stamps))
        for name, window in locked["windows"].items():
            t0,_,t1 = [datetime.fromisoformat(t).timestamp() for t in window["first_mid_last_transmit_utc"]]
            hits = int(np.count_nonzero((all_stamps>=t0) & (all_stamps<=t1)))
            assert hits == 0
            timing[name] = dict(direct_reports_in_padded_spatiotemporal_window=hits, admitted_civilian_references=0)
        scan_stats.update(complete_day_rows=receipt["scanned_complete_rows"],local_time_and_padded_bbox_rows=receipt["time_and_padded_bbox_rows"],
                          local_unique_clock_quantization_seconds=1,complete_compressed_source_verified=receipt["official_day_file_complete"])
        return tracks, receipt
    with patch.object(old,"scan",count_direct):
        groups,common,water,_ = old.load_references()
    convert = lambda src,dst: old.Transformer.from_crs(src,dst,always_xy=True).transform
    geod = old.Geod(ellps="WGS84")
    chart = transform(convert(5070,32618),shapely.segmentize(water,70)).intersection(transform(convert(4326,32618),shapely.segmentize(common,.001)))
    ll_domain = transform(convert(32618,4326),domain.intersection(chart))
    area = sum(abs(geod.geometry_area_perimeter(orient(p,1))[0]) for p in shapely.get_parts(ll_domain) if p.geom_type=="Polygon") / 1.e6
    refs, counts, table = {}, {}, {}
    with np.load(DATA/"water_blind.npz") as calls:
        for rule, rows in groups.items():
            ll = np.array([row[0] for row in rows],float).reshape(-1,2)
            wet = np.array([row[1] for row in rows],bool)
            xy = old.association.project(ll,4326,32618) if len(ll) else ll
            selected = shapely.intersects_xy(domain,*xy.T)
            group = ll[wet & selected]
            counts[rule] = dict(nominal=len(rows),charted=int(wet.sum()),in_searchable=int(selected.sum()),scored=len(group))
            refs[rule] = group
            table[rule] = {}
            for arm in calls:
                cand = calls[arm][:,1:]
                pos = old.association.project(cand,32618,4326) if len(cand) else cand
                dist = np.empty((len(group),len(pos)))
                for i,v in enumerate(group):
                    if len(pos):
                        dist[i] = geod.inv(np.full(len(pos),v[0]),np.full(len(pos),v[1]),*pos.T)[2]
                table[rule][arm] = {str(r):old.association.counts(dist,r)["matched"] for r in GATES}
    np.savez_compressed(DATA/"reference.npz",**refs)
    prior = READ(PUB/"newark_longer_cpi28/results.json")["windows"]
    original_matches = 0
    for n,tag in [(64,"central64"),(256,"parent256")]:
        result = prior[str(n)]
        assert abs(result["exact_common_chart_clipped_geodesic_km2"]-area)<1e-8
        for rule,row in counts.items():
            assert result["reference"][rule]["charted_and_searched"] == row["scored"]
            for orig, bins in result["matched_one_to_one"][rule].items():
                kind, policy = orig.split("__")
                if kind not in ("rd","opposite_rd","frequency_shift_rd","focused"):
                    continue
                arm = orig if kind=="focused" else f"{tag}_{orig}"
                for r,hits in bins.items():
                    assert table[rule][arm][r] == hits
                    original_matches += 1
    save(HERE/"results.json",dict(reference=counts,complete_day_stream=scan_stats,window_direct=timing,alarms=locked["alarms"],
         area_km2=area,water_cells=locked["common_water_cells"],searchable_cells=locked["searchable_cells"],
         matches=table,original_threshold_associations_reproduced=original_matches,true_precision=None,false_alarms_per_km2=None,
         references_exhaustive_for_traffic=False))

if __name__ == "__main__":
    run()
