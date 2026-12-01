"""Read only echo groups selected from civil-water/official-footprint intersection."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json

import numpy as np
from intake import HERE, KEYS, measure, meta, save, spectrum, times, utc


def root_record(private):
    with (private/"inventory/directory.json").open() as f:
        return sorted(int(v["path"].rsplit("burst_",1)[-1]) for v in json.load(f)
                      if v["type"]=="directory" and "/burst_" in v["path"])


def cache_header(private,index):
    p=meta(private,f"burst_{index}/zarr.json")["attributes"]["metadata"]
    desc=meta(private,f"burst_{index}/echo/zarr.json")
    assert list(desc["shape"])==[len(p),p[0]["samples_per_line"]]
    swath={r["swath_number"] for r in p}
    assert len(swath)==1
    ts=times(p)
    return dict(index=index,swath=swath.pop(),rows=len(p),first_UTC=utc(ts[0]),last_UTC=utc(ts[-1]))


def cache_all_headers(private):
    ids=root_record(private)
    with ThreadPoolExecutor(6) as pool:
        records=list(pool.map(lambda i:cache_header(private,i),ids))
    assert all(a["last_UTC"]<b["first_UTC"] for a,b in zip(records,records[1:]))
    save(private/"instrument_groups.json",records)


def process(private,index,first):
    target=private if index==first else private/"groups"/str(index)
    target.mkdir(parents=True,exist_ok=True)
    if index==first:
        result=json.loads((HERE/"signal.json").read_text())
    elif (target/"signal.json").exists():
        result=json.loads((target/"signal.json").read_text())
    else:
        rows=meta(private,f"burst_{index}/zarr.json")["attributes"]["metadata"]
        desc=meta(private,f"burst_{index}/echo/zarr.json")
        assert len(rows)==1410 and desc["shape"][0]==len(rows)
        assert all(r["swath_number"]==12 and r["signal_type"]==0 and r["sync_marker_valid"] and
                   not r["error_flag"] and r["samples_per_line"]==desc["shape"][1] for r in rows)
        assert np.all(np.diff([r["pri_count"] for r in rows])==1)
        t=times(rows)
        assert np.all(np.diff(t)>0) and max(abs(np.diff(t)-rows[0]["pri"]))<2e-5
        save(target/"timing.json",[{k:r[k] for k in KEYS} for r in rows])
        save(target/"archive_echo_zarr.json",desc)
        result=measure(target,index,rows,desc)
        result.update(spectrum(target,index,rows))
        save(target/"signal.json",result)
    for n in ("baseline_echo.npy","native_rc.npy",f"power_{index}.npy","timing.json",f"power_clock_{index}.json"):
        if not (target/n).is_file():raise FileNotFoundError(target/n)
    rows=json.loads((target/"timing.json").read_text())
    t=times(rows)
    return dict(**result,recorded_UTC_first_last=[utc(t[0]),utc(t[-1])])


def run(private,indices,eligibility):
    source=json.loads((HERE/"admission.json").read_text())
    geography=json.loads(eligibility.read_text())
    first=source["selected_group"]
    assert geography["product"]==source["source_product"] and geography["polarization"]==source["channel"]
    assert indices==geography["per_swath"]["IW3"]["indices_with_catalog_danish_sea"]
    if indices!=sorted(set(indices)):raise ValueError("Expected unique, chronological instrument indices")
    records={}
    for i in indices:
        records[i]=process(private,i,first)
        save(HERE/"cohort_signal.json",dict(
            geometry_selected_indices=indices,completed_indices=list(records),complete=len(records)==len(indices),
            measured_finite_complex_samples=sum(r["measured_finite_IQ"] for r in records.values()),
            compressed_bytes=sum(r["compressed_source_bytes"] for r in records.values()),groups=records))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--private",type=Path,required=True)
    ap.add_argument("--eligibility",type=Path,default=HERE.parent/"independent_pass_inventory/instrument.json")
    spec=ap.add_mutually_exclusive_group(required=True)
    spec.add_argument("--headers",action="store_true")
    spec.add_argument("--indices",nargs="+",type=int)
    args=ap.parse_args()
    if args.headers:cache_all_headers(args.private)
    else:run(args.private,args.indices,args.eligibility)
