"""Check two newly transcribed civil chart references on registered West observations."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
NEW = {"sonam": (4, 49.531, 5, 29.383), "meren_102": (4, 54.325, 5, 46.193)}
SOURCES = (
    "https://nha.gov.ng/wp-content/uploads/2024/12/NOTICE_2018.pdf#page=11",
    "https://www.chevron.com/-/media/shared-media/documents/chevron-nigeria-CR-report-2016.pdf#page=45",
    "https://www.primesources.net/projects.html",
)


def load(name):
    return SimpleNamespace(**runpy.run_path(str(PUBLIC/name)))


def coordinate_measure(sample, xy, mask, center):
    centers = np.floor((xy-center) / [20., -20.]).astype(int)[:, ::-1]
    stack = []
    shared = []
    for band in ("rd","focused"):
        values, observed = sample.read(centers,np.array([[0,0]]),band)
        stack.append(values[:,0])
        shared.append(observed[:,0])
    return np.column_stack(stack), shared[0] & shared[1] & mask


def nearest_measured(data, day, source, origin, point):
    folder=data/"dense_later_replay"/day
    names=source.read(source.ordinary(folder/"grid.json"))["files"]
    xy=(point-origin)/[20.,-20.]-.5
    query=xy[::-1]
    starts=np.asarray([tuple(int(v) for v in Path(name).stem.split("_")) for name in names])
    margin=np.maximum(np.maximum(starts-query,query-starts-511),0)
    lower=np.linalg.norm(margin,axis=1)
    best=float("inf")
    for i in np.argsort(lower,kind="stable"):
        if lower[i] > best:
            break
        with np.load(source.ordinary(folder/names[i]),allow_pickle=False) as block:
            indices=np.column_stack(np.nonzero(block["domain"]))+block["offset"]
        owning=(indices//512==starts[i]//512).all(axis=1)
        if owning.any():
            best=min(best,float(np.linalg.norm(indices[owning]-query,axis=1).min()))
    if not np.isfinite(best):
        raise ValueError("No measurable reference search grid")
    return 20*best


def power_read(disks, xy, field, valid, local):
    near, far = disks
    use_peak,use_bkg=near & valid,far & valid
    if not use_peak.any() or not use_bkg.any():
        return None
    subset=field[use_peak]
    pos=xy[use_peak][np.argmax(subset,axis=0)]
    peaks=subset.max(axis=0)-np.median(field[use_bkg],axis=0)
    gap=float(np.linalg.norm(pos[0]-pos[1]))
    return {"rd_peak_dB":float(peaks[0]),"focused_peak_dB":float(peaks[1]),"peak_gap_m":gap,
            "meets_joint_bright_point":bool(np.all(peaks>=8.) and gap<=40.),
            "peak_farther_from_fixed_point_m":float(np.linalg.norm(pos-local,axis=1).max())}


def observe(point, origin, frame, chart, sample):
    geometry = chart.measure_geometry(point,origin,frame.support)
    sites, distances, xy, geom, centers = geometry
    disks=distances<=50.,(distances>=100.)&(distances<=200.)
    near,bkg=disks
    arrays = {k:coordinate_measure(sample,p,geom[k],origin) for k,p in xy.items()}
    observed = {k:m for k,(_,m) in arrays.items()}
    native = (centers["true"] and all(np.count_nonzero(observed["true"]&t)>=f*t.sum()
              for t,f in ((near,.9),(bkg,.7))))
    main=power_read(disks,xy["true"],arrays["true"][0],observed["true"],point) if native else None
    controls={}
    for k in chart.offsets():
        common=observed["true"] & observed[k]
        ok=native and centers[k] and all(np.count_nonzero(common&t)>=f*t.sum()
                                      for t,f in ((near,.9),(bkg,.7)))
        controls[k] = {"eligible":bool(ok),"disk_cells":int(np.count_nonzero(common&near)),
                      "ring_cells":int(np.count_nonzero(common&bkg))}
        if ok:
            controls[k]["paired_original"] = power_read(disks,xy["true"],arrays["true"][0],common,point)
            controls[k]["shifted"] = power_read(disks,xy[k],arrays[k][0],common,sites[k])
    return geometry,{
        "measured_center":bool(centers["true"]),
        "paired_view_disk_cells":int(np.count_nonzero(near&observed["true"])),
        "paired_view_ring_cells":int(np.count_nonzero(bkg&observed["true"])),
        "disk_geometric_cells":int(near.sum()), "ring_geometric_cells":int(bkg.sum()),
        "joint_original":main,"control_count":sum(x["eligible"] for x in controls.values()),"controls":controls,
    }


def role_association(frame,whole,origin,point,geom,chart,source,recurrence,thresholds):
    event_xy,event_role = recurrence.projected_reference(frame.refs)
    event_xyz = np.asarray([value for _,value in frame.refs])
    neighbors=cKDTree(event_xyz).query_ball_point(source.inverse_utm(frame.locations),200.)
    unambiguous=np.array([near[0] if len(near)==1 and event_role[near[0]]=="nonship" else -1
                          for near in neighbors])
    reference_distance=np.linalg.norm(event_xy-point,axis=1)
    distance=np.linalg.norm(frame.locations-point,axis=1)
    low_distance=np.linalg.norm(source.points(whole,origin)-point,axis=1)
    reports, accepted = {}, {}
    for radius in chart.RADII:
        size,measure,admitted,_ = chart.groups_on_disk(geom,radius)
        nearby = distance<=radius
        candidates = nearby&(frame.roles=="explicit_nonship")&(unambiguous>=0)
        candidates &= reference_distance[unambiguous]<=radius
        accepted[radius]=candidates if admitted else np.zeros(len(nearby),bool)
        high={k:chart.role_counts(frame.roles[nearby&(frame.candidates[:,0]>=cut)])
              for k,cut in thresholds.items()}
        reports[radius]={"geometric_cells":size,"measured_cells":measure,
                         "predeclared_geometric_eligibility":bool(admitted),
                         "original_candidate_count":int((low_distance<=radius).sum()),
                         "reference_roles":dict(Counter(event_role[reference_distance<=radius])),
                         "role_counts_with_original_thresholds":high,
                         "role_compatible_unique_200m_and_site_eligible_count":int(accepted[radius].sum())}
    return reports,accepted


def run(data, project, out):
    sys.path[:0]=[str(project/k) for k in ("tools_local","power_rd_projection","")]+[
        str(PUBLIC/p) for p in ("west_recurring_nonship_removal","west_azimuth_ambiguity")]
    import removal
    from raw_diagnostic import RawSampler
    from score_ground import mark_scene

    chart = load("west_chart_nonship_linkage/study.py")
    recurrence=removal.recurrence
    source=recurrence.archive
    old=chart.projection()
    transform=chart.Transformer.from_crs(4326,32631,always_xy=True)
    points={k:np.array(transform.transform(d+m/60,a+b/60)) for k,(d,m,a,b) in NEW.items()}
    points.update({k:old[k] for k in chart.PRIMARY})
    locks=source.read(PUBLIC/"paired_dense_teacher"/"thresholds.json")["locks"]["ordinary"]
    thresholds={point:locks[point] for point in chart.POINTS}
    lock={"protocol_sha256":chart.sha((HERE/"PROTOCOL_ZH.md").read_bytes()),
          "new_notice_fields_sha256":chart.sha(chart.serialize(NEW)), "primary_sources":SOURCES,
          "original_thresholds":thresholds,"new_sites":list(NEW),"previous_control_sites":chart.PRIMARY,
          "new_actual_roles_read_before_lock":False,"project_source_schema":"published_DMS_assume_WGS84"}
    (out/"lock.json").write_bytes(chart.serialize(lock))
    frames,_=removal.original_inputs(data,project)
    recurrent=removal.paired_nonship_rows(frames)["unique_refs"]
    day_results={}; old_clear_count=0; earlier_union=0
    for day,frame in frames.items():
        with np.load(source.ordinary(data/"paired_dense_teacher"/f"{day}_calls.npz"),allow_pickle=False) as stored:
            whole=stored["ordinary"]
        origin=source.origin(data,day,whole)
        world=source.points(whole,origin)
        image=np.load(source.ordinary(data/"dense_later_replay"/day/"cells10.npy"),mmap_mode="r",allow_pickle=False)
        sample=RawSampler(image)
        by_site={}
        new_admitted=np.zeros(len(frame.roles),bool)
        three=np.zeros(len(frame.roles),bool)
        for name,point in points.items():
            geom,power=observe(point,origin,frame,chart,sample)
            overview,accepted=role_association(frame,whole,origin,point,geom,chart,source,recurrence,thresholds)
            marker=accepted[50]
            if name in NEW:
                new_admitted |= marker
            else:
                three |= marker
            measured=nearest_measured(data,day,source,origin,point)
            nearest=float(np.linalg.norm(world-point,axis=1).min())
            by_site[name]={"new_notice_site":name in NEW,"matched_power":power,"radii":overview,
                           "nearest_measured_search_grid_center_m":measured,
                           "nearest_original_candidate_m":nearest}
            print(day,name,"nearest measured/candidate m",round(measured,1),round(nearest,1),flush=True)
        del sample,image
        old_clear_count += int(three.sum())
        known=three.copy(); known[recurrent[day]]=True
        earlier_union+=int(known.sum())
        membership={tuple(row) for row in frame.candidates[new_admitted,1:]}
        dropped=np.array([tuple(row) in membership for row in whole[:,1:]],bool)
        if dropped.sum()!=new_admitted.sum() or np.any(frame.roles[new_admitted]!="explicit_nonship"):
            raise ValueError("New fixed support contains unconfirmed identities or duplicate sites")
        day_results[day]={"all_candidates":len(whole),"sites":by_site,
                         "old_confirmed_recurrence_or_chart_rows":int(known.sum()),
                         "new_unique_nonship_rows":int(new_admitted.sum()),
                         "new_rows_outside_previous_verified_union":int((new_admitted&~known).sum()),
                         "original":chart.replay(whole,world,frame.refs,np.zeros(len(whole),bool),thresholds,mark_scene),
                         "fixed_historical_only_remove_new_known_nonships":chart.replay(
                             whole,world,frame.refs,dropped,thresholds,mark_scene)}
    if (old_clear_count,earlier_union)!=(3,55):
        raise ValueError(f"Original 3 chart/55 union replay differs: {old_clear_count}/{earlier_union}")
    record={"days":day_results,"archived_chart_control_rows":old_clear_count,
            "archived_verified_union":earlier_union,"strict_identity_rule_not_a_deployable_veto":True,
            "total_new_rows_outside_previous_55":sum(x["new_rows_outside_previous_verified_union"] for x in day_results.values()),
            "used_network_waveform_or_raw_reads":False,"trained_or_scored_formal":False}
    (out/"results.json").write_bytes(chart.serialize(record))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("project",type=Path)
    p.add_argument("--verify",action="store_true")
    args=p.parse_args()
    if args.verify:
        with TemporaryDirectory(prefix="verify_additional_charts_",dir=HERE) as tmp:
            fresh=Path(tmp)
            run(args.data,args.project,fresh)
            names=("lock.json","results.json")
            if any((fresh/n).read_bytes()!=(HERE/n).read_bytes() for n in names):
                raise ValueError("Independent replay differs")
        (HERE/"verification.json").write_bytes((json.dumps({"byte_identical_independent_replay":True,
            "sha256":{n:sha256((HERE/n).read_bytes()).hexdigest() for n in (*names,"study.py")}},indent=2)+"\n").encode())
    else:
        run(args.data,args.project,HERE)


if __name__=="__main__":
    main()
