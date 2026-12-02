"""Evaluate empirical local background ranks on the two ordinary Newark development banks."""

import importlib.util
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
RESEARCH = Path("E:/SAR/seal/research_notes/sar_rd_goal_20261201")
GATE = 120.
DAYS = ("23", "28")
ARMS = ("original_z", "empirical_tail", "quantile_contrast", "tail_rank_mix")
MIN_BACKGROUND = 36
RADIUS = 6
GUARD = 2


def tail_and_q90(background, center):
    """Summarize an inclusive empirical tail and robust high quantile in dB."""
    assert len(background) > 0 and np.all(background > 0) and center > 0
    higher = int(np.count_nonzero(background >= center))
    p50, p90 = np.quantile(10*np.log10(background), [.5, .9])
    return (-np.log((higher+.5)/(len(background)+1)),
            (10*np.log10(center)-p90)/max(1., p90-p50),
            higher)


def draw_background(power, water, r, c):
    rr, cc = np.ogrid[max(0, r-RADIUS):r+RADIUS+1,
                      max(0, c-RADIUS):c+RADIUS+1]
    # Clip both dimensions; the masked-off exterior adds no background cells.
    rr, cc = rr[rr < power.shape[0]].reshape(-1, 1), cc[cc < power.shape[1]].reshape(1, -1)
    mask = (np.maximum(abs(rr-r), abs(cc-c)) > GUARD) & water[rr,cc]
    return power[rr,cc][mask]


def make_scores(prior, day):
    ctx, (x, y, wet, core, power, receipt) = prior.grid_for_day(day)
    ring = prior.ring_sum(wet.astype("i4"))
    assert np.array_equal(core, wet & (ring >= MIN_BACKGROUND))
    z = prior.score_grid(power, wet, core, ring)
    peak = core & (z > 0) & (z == ndimage.maximum_filter(z, 3, mode="constant", cval=-np.inf))
    rr, cc = np.nonzero(peak)
    xy = np.column_stack((x[peak], y[peak]))
    raw_z = z[peak]
    order = np.lexsort((cc, rr, -raw_z))
    keep = prior.greedy(order, xy)
    np.testing.assert_array_equal(keep, prior.independent_greedy(order, xy))
    prev = receipt["alarms"]["rd"]
    assert len(rr) == prev["local_maxima"] and len(keep) == prev["after_fixed_120m_deduplication"]
    xy, raw_z, rr, cc = xy[keep], raw_z[keep], rr[keep], cc[keep]
    local = np.empty((len(keep), 3))
    support = np.empty(len(keep), dtype=int)
    largest_z_delta = 0.
    for i, (r,c) in enumerate(zip(rr,cc,strict=True)):
        surround = draw_background(power,wet,r,c)
        assert len(surround) == ring[r,c] and len(surround) >= MIN_BACKGROUND
        local[i] = tail_and_q90(surround,power[r,c])
        support[i] = len(surround)
        db = 10*np.log10(surround)
        raw_local = (10*np.log10(power[r,c])-db.mean()) / db.std()
        largest_z_delta = max(largest_z_delta, abs(raw_local-raw_z[i]))
    assert largest_z_delta < 1e-9
    tail, norm, exceed = local.T
    mixed = .75 * prior.ranks(raw_z) + .25 * prior.ranks(tail)
    values = dict(zip(ARMS,(raw_z,tail,norm,mixed),strict=True))
    assert all(np.isfinite(v).all() for v in values.values())
    before = dict(n_fixed_candidates=len(xy), n_peak_before_deduplication=len(z[peak]),
                  n_scoreable_center_cells=int(core.sum()), independently_recomputed_center_z_error=largest_z_delta,
                  exact_annulus_counts_verified=len(xy), nonzero_background_support_percentiles=np.percentile(support,[0,50,100]).tolist(),
                  no_background_at_least_as_bright=int((exceed==0).sum()),
                  total_distinct_tail_scores=len(np.unique(tail)), matched_square_ring=True)
    return ctx,xy,values,before


def attach(prior, cross, day, plan, historical):
    ctx,xy,values,summary = plan
    ctx,km2 = prior.attach_reference_geometry(ctx)
    refs = prior.source_refs(ctx)["bracket60"]
    assert np.isclose(km2,historical["area_km2"],rtol=0,atol=1e-10)
    assert len(refs)==historical["reference_count"]
    ll=np.column_stack(prior.FROM.transform(*xy.T))
    dims = len(refs),len(xy)
    a,b=(np.broadcast_to(q[:,None],dims) for q in refs.T)
    m,n=(np.broadcast_to(q[None,:],dims) for q in ll.T)
    relation=prior.GEOD.inv(a,b,m,n)[2] <= GATE
    cap = int(km2 // 1000)
    need = (4*len(refs)+4)//5

    def audit(selection, matched):
        independent = prior.match(refs, xy[selection])[str(int(GATE))]
        assert independent == matched

    def at_threshold(name, threshold):
        result=cross.counts(values[name],relation,threshold)
        audit(values[name]>=threshold, result["matched"])
        return result

    arms = {}
    for name,z in values.items():
        rows=cross.prefix_scan(z,relation)
        locked=cross.choose_lock(rows,cap)
        extra_one=cross.choose_lock(rows,1,require_precision=False)
        at80=min((p for p in rows if p["matched"]>=need), key=lambda p:(p["extra"],-p["threshold"]),default=None)
        complete=rows[-1]
        for point in (locked,extra_one,at80,complete):
            if point:
                audit(z>=point["threshold"],point["matched"])
        order=np.argsort(-z,kind="stable")
        chosen=order[:20]
        top_match=cross.counts(np.where(np.isin(np.arange(len(xy)),chosen),1.,0.),relation,1.)["matched"]
        audit(chosen,top_match)
        assert complete["matched"] == historical["all_thresholds"]["absolute_z"]["all_candidates"]["matched"]
        arms[name]=dict(top20_matched=top_match,top20_extra=len(chosen)-top_match,
            top20_breaks_tied_score_group=bool(z[order[19]] == z[order[20]]),
            own_early_lock=locked, posthoc_maximum_matches_with_one_extra=extra_one,
            minimum_extra_at_recall80=at80, all_candidates=complete, score_groups_with_empty=len(rows))
    previous = (prior.READ(PUBLIC/"newark_january_complete"/"results.json")["short_aperture_matches"] if day=="23"
                else prior.READ(PUBLIC/ctx["search"]/"results.json")["matched_one_to_one"])
    assert arms["original_z"]["top20_matched"] == previous["bracket60"]["rd__cap20"]["120"]
    diagnostics = {"original_z_at_four":at_threshold("original_z",4.),
                   "empirical_tail_fraction_at_most_point01":at_threshold("empirical_tail", -np.log(.01))}
    assert diagnostics["original_z_at_four"]["matched"] == previous["bracket60"]["rd__z4"]["120"]
    summary.update(area_km2=km2, reference_count=len(refs), matches_for_recall80=need,
                   allowable_extra=cap, arms=arms, prespecified_thresholds=diagnostics)
    return summary,at_threshold


def main():
    from json import dumps
    sys.path.insert(0,str(RESEARCH/"denmark_sar_teacher"/"private"/"geodeps"))
    path = PUBLIC/"newark_cross_day_tail"/"experiment.py"
    spec = importlib.util.spec_from_file_location("newark_annulus_cutoff", path)
    cross = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cross)
    prior=cross.load_module("newark_empirical_range_inputs",PUBLIC/"newark_local_range_rerank"/"experiment.py")
    plans={d:make_scores(prior,d) for d in DAYS}
    past=prior.READ(PUBLIC/"newark_cross_day_tail"/"results.json")["days"]
    # The geometry and ranks are fixed before referencing either day.
    first, first_cut=attach(prior,cross,"23",plans["23"],past["23"])
    second, second_cut=attach(prior,cross,"28",plans["28"],past["28"])
    forward={a:second_cut(a,first["arms"][a]["own_early_lock"]["threshold"]) for a in ARMS}
    reverse={a:first_cut(a,second["arms"][a]["own_early_lock"]["threshold"]) for a in ARMS}
    report=dict(days={"23":first,"28":second},primary_23_lock_28_heldout=forward,
        sensitivity_28_lock_23_heldout=reverse,fixed_civil_public_reference="existing bracket60",
        fixed_match_distance_m=GATE,extra_means_unmatched_to_qualified_reference=True,
        fitted_or_downloaded_new_data=False,formal_confirmation="unscored")
    (HERE/"results.json").write_text(dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    for d, case in report["days"].items():
        print(d,{a:(v["top20_matched"],v["own_early_lock"]["matched"]) for a,v in case["arms"].items()},flush=True)


if __name__ == "__main__":
    main()


