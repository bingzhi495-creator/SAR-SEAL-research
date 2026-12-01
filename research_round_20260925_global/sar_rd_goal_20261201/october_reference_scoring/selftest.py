"""Synthetic tests for the October scorer. No acquisition, imagery or AIS inputs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from shapely.geometry import Point, Polygon, box, mapping
from shapely.prepared import prep

from score import HERE, digest, evaluate, match, position, read_instrument, read_manifest, references


def rejects(func, *args):
    try:
        func(*args)
    except AssertionError:
        return
    raise AssertionError("Expected the invalid input to fail")


def run():
    series=([10,20],{10:{(0,0)},20:{(10,0)}})
    assert np.array_equal(position(series,15)[0],[5,0])
    assert np.array_equal(position(series,20)[0],[10,0])
    assert position(series,21)==(None,False)
    assert position(([0,61],{0:{(0,0)},61:{(1,0)}}),30)==(None,False)
    assert position(([0,60],{0:{(0,0)},60:{(1,0)}}),30)[0][0]==0.5
    assert position(([0,60],{0:{(0,0),(0,1)},60:{(1,0)}}),30)==(None,True)
    # Maximizing count must prefer the non-nearest edge for one reference.
    alarms=np.array([[1,0,0],[1,200,0],[2,1000,1000]],float)
    refs={"a":{1:np.array([120,0]),2:np.array([1000,1000])},
          "b":{1:np.array([210,0])}, "c":{1:np.array([0,0])}}
    assert match(alarms,refs,120)[0]==3
    assert match(np.array([[2,0,0]]),{"x":{1:np.zeros(2)}},240)[0]==0
    assert match(np.array([[1,240,0]]),{"x":{1:np.zeros(2)}},240)==(1,240)
    assert match(np.array([[1,240.01,0]]),{"x":{1:np.zeros(2)}},240)[0]==0
    square=box(-10,-10,10,10)
    domain=Polygon(square.exterior.coords,[box(4,4,6,6).exterior.coords])
    regions={1:(prep(square),15),2:(prep(square),15)}
    tracks={"one":series,"hole":([15],{15:{(5,5)}}),"outside":([15],{15:{(20,20)}}),
            "boundary":([15],{15:{(10,10)}})}
    accepted,cohort=references(tracks,regions,{1:domain,2:domain},lambda x,y:(x,y))
    assert set(accepted)=={"one","boundary"} and cohort["inside_actual_pairs"]==4
    assert cohort["unique_inside_nominal"]==3 and cohort["excluded_outside_all_actual"]==1
    dummy=evaluate({"zero":np.empty((0,3))},{},0)["zero"]
    assert dummy["alarms_per_1000_searched_km2"] is None and dummy["within_240m"]["reference_match_fraction"] is None
    with TemporaryDirectory() as temp:
        temp=Path(temp)
        geom=temp/"geometry.json"
        geom.write_text(json.dumps({"features":[{"geometry":mapping(box(-1,-1,1,1)),
             "properties":{"index":1,"swath":"IW3","raw_start":"2024-10-26T00:00:01+00:00",
                           "raw_end":"2024-10-26T00:00:02+00:00","raw_end_basis":"last_measured_packet"}}]}))
        assert read_instrument(geom,[1])[1][0].covers(Point(0,0))
        a=temp/"blind_positions.npz"
        p=temp/"domain_1.wkb"
        p.write_bytes(box(-300,-300,300,300).wkb)
        np.savez(a,method=np.array([[1.,0,0],[1,250,0]]))
        manifest=temp/"blind.json"
        def update():
            manifest.write_text(json.dumps(dict(groups=[1],uses_broadcast=False,
                 private_file_commitments={a.name:digest(a),p.name:digest(p)},
                 combined_exposure_km2=.36,methods={"method":{"alarms":2,"threshold":"fixed"}})))
        update()
        assert read_manifest(manifest,temp)[3]==.36
        np.savez(a,method=np.array([[1.,0,0],[1,200,0]]))
        rejects(read_manifest,manifest,temp)
        update()
        rejects(read_manifest,manifest,temp)
    checks=dict(synthetic_only=True, closed_240m_and_time_boundaries=True, duplicate_burst_and_different_group=True,
                one_to_one_cardinality=True, unmatched_time_and_conflict=True, geospatial_holes_and_edges=True,
                historical_broadcast_or_real_positions_read=False, empty_denominator=True,
                checks_manifest_hashes_and_suppressed_spacing=True)
    (HERE/"synthetic_verification.json").write_text(json.dumps(checks,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    run()
