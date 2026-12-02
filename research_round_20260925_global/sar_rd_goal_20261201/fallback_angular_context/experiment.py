"""Test directional neighboring-peak context for candidates missing native RD."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
EARLY = "20200724"
LATER = ("20200824", "20200910")
ARMS = dict(score=(0,), density=(0, 1), directional=(0, 1, 2), null=(0, 1, 3))
MAX_DROP = 2.5
NEAR = 6
FAR = 40
MARK_SLOPE = .25


def directional_context(calls, cutoff):
    """Return log bright-neighbor mass, measured and redistributed angular excess."""
    coords = calls[:, 1:]
    w = expit((calls[:, 0]-cutoff)/MARK_SLOPE)
    tree = cKDTree(coords)
    values = np.zeros((len(coords), 3))
    for i, found in enumerate(tree.query_ball_point(coords, FAR)):
        j = np.asarray(found, dtype=int)
        displacement = coords[j] - coords[i]
        r2 = np.square(displacement).sum(axis=1)
        selected = r2 >= NEAR**2
        j, displacement, r2 = j[selected], displacement[selected], r2[selected]
        if not len(j):
            continue
        z = np.square(displacement[:, 1] + 1j*displacement[:, 0]) / r2
        wj = w[j]
        unmarked = z.sum()/(len(z)+1)
        denom = 1+wj.sum()
        # Analogous candidate populations, preserving weight values and geometry.
        order = np.lexsort((coords[j, 1], coords[j, 0], r2))
        shuffled = wj.copy()
        shuffled[order] = np.roll(wj[order], max(1,len(j)//2))
        values[i] = np.log(denom), abs(z@wj/denom-unmarked), abs(z@shuffled/denom-unmarked)
    return values


def train_rows(data, prior):
    anchors, roles, _, _ = prior.samples(EARLY, data)
    with np.load(data/"peak_aligned_identity"/f"{EARLY}_blind.npz", allow_pickle=False) as known:
        calls = known["calls"]
        rows = known["features"][:, :24].astype("f8")
    lookup = {row.tobytes(): i for i,row in enumerate(rows)}
    indices = np.array([lookup[v.tobytes()] for v in anchors])
    assert np.array_equal(rows[indices],anchors) and len(set(indices)) == len(indices)
    with np.load(data/"west_pulse_mamba"/f"{EARLY}_features.npz", allow_pickle=False) as bank:
        np.testing.assert_array_equal(bank["train_calls"], calls)
        use = ~bank["train_measured"][indices]
    return calls, indices[use], roles[use]


def raw_design(calls, cutoff):
    return np.column_stack((calls[:, 0],directional_context(calls, cutoff)))


def matrix(raw, arm, center, scale):
    allowed = ARMS[arm]
    standard = np.clip((raw-center)/scale, -8, 8)
    result = np.zeros((len(raw), 4))
    result[:, 0] = 1
    result[:, 1:1+len(allowed)] = standard[:, allowed]
    return result


def train(data, prior, cutoff):
    calls, idx, labels = train_rows(data, prior)
    raw = raw_design(calls, cutoff)[idx]
    active = calls[idx, 0] >= cutoff
    y = labels[active]
    assert y.any() and (~y).any()
    center, scale = raw.mean(axis=0), np.maximum(raw.std(axis=0),.05)
    baseline = raw[active, 0]
    signs = np.where(y,1.,-1.)
    guard = cutoff + np.minimum((baseline-cutoff)*.5,.1)
    starting_margin = np.where(y, guard-baseline, baseline-cutoff+.1)
    weights = np.where(y, .8/y.sum(), .2/(~y).sum())
    init = np.array([-4.,0.,0.,0.])
    params, training = {}, {}
    for arm in ARMS:
        design = matrix(raw,arm,center,scale)[active]

        def objective(beta):
            p = expit(design@beta)
            drop = MAX_DROP*p
            margin = (starting_margin+signs*drop)/.2
            residual = beta-init
            loss = weights@np.logaddexp(0.,margin)+.02*np.square(drop).mean()+.005*(residual@residual)
            grad = weights*signs*expit(margin)/.2+.04*drop/len(drop)
            return float(loss), (grad*MAX_DROP*p*(1-p))@design+.01*residual

        fitted = minimize(objective, init, jac=True, method="L-BFGS-B",
                          options=dict(maxiter=100, ftol=1e-12))
        assert fitted.success and fitted.fun <= objective(init)[0]
        params[arm] = fitted.x
        training[arm] = dict(initial=objective(init)[0], final=float(fitted.fun), iterations=int(fitted.nit))
    return (center,scale,params), dict(all=dict(ship=int(labels.sum()),nonship=int((~labels).sum())),
        active=dict(ship=int(y.sum()),nonship=int((~y).sum())), models=training,
        maximum_penalty=MAX_DROP, source_day=EARLY, candidate_bank_scope="train")


def role_summary(mask, tags, candidate_score):
    positive = candidate_score[mask & (tags=="tp")]
    negative = candidate_score[mask & (tags=="explicit_nonship")]
    ordered = None
    if len(positive) and len(negative):
        ordered = float(((positive[:,None] > negative) + .5*(positive[:,None] == negative)).mean())
    return dict(ship=len(positive), nonship=len(negative), pairwise_auc=ordered)


def evaluate(data, prior, cutoff, fitted):
    from score_ground import metrics
    center,scale,params = fitted
    evaluator = prior.evaluate_heads
    evaluator.scan.geolibs()
    accumulated = defaultdict(lambda:defaultdict(list))
    totals = defaultdict(lambda:[0,0.])
    all_reports = {}
    for day in LATER:
        regions,aff,inv = evaluator.reference_sets(day,data)
        report = all_reports[day] = {}
        with (np.load(data/"west_pulse_mamba"/f"{day}_features.npz", allow_pickle=False) as bank,
              np.load(data/"west_disjoint_consensus_rank"/f"{day}_features.npz", allow_pickle=False) as wide):
            for scope,prefix in (("full_supported","full"),("external_supported","sub")):
                calls = bank[prefix+"_calls"]
                np.testing.assert_array_equal(calls,wide[prefix+"_calls"])
                fallback = ~bank[prefix+"_measured"]
                no_single = ~wide[prefix+"_measured"]
                assert np.all(no_single <= fallback)
                refs,area = regions[scope]
                num=sum(kind=="ship" for kind,_ in refs)
                totals[scope][0] += num
                totals[scope][1] += area
                baseline = evaluator.mark(calls,refs,aff,inv)
                np.testing.assert_array_equal([s for s,_ in baseline], calls[:,0])
                baseline_tags=np.array([kind for _,kind in baseline])
                on=calls[:,0]>=cutoff
                raw=raw_design(calls,cutoff)
                local=dict(count=len(calls), ships=num, area=area, probe={}, models={})
                for field,sel in (("fallback",fallback),("without_single_path",no_single)):
                    domain = sel & on
                    local["probe"][field]=dict(rows=int(sel.sum()),original_reports=Counter(baseline_tags[domain]),
                        higher_score_belonging_to_ship={key:role_summary(domain,baseline_tags,score) for key,score in
                            zip(("original","less_density","less_direction","less_null"),(raw[:,0],-raw[:,1],-raw[:,2],-raw[:,3]),
                                strict=True)})
                for arm in ("ordinary", *ARMS):
                    adjusted = calls.copy()
                    if arm != "ordinary":
                        adjusted[fallback,0] -= MAX_DROP*expit(matrix(raw[fallback],arm,center,scale)@params[arm])
                    np.testing.assert_array_equal(adjusted[~fallback],calls[~fallback])
                    assert np.all(adjusted[:,0]<=calls[:,0])
                    removed = on & (adjusted[:,0]<cutoff)
                    sort = np.argsort(-adjusted[:,0],kind="stable")
                    marked=evaluator.mark(adjusted[sort],refs,aff,inv)
                    np.testing.assert_array_equal(adjusted[sort][np.argsort(sort),1:],calls[:,1:])
                    accumulated[scope][arm].extend(marked)
                    local["models"][arm]=dict(under_original_lock=
                        metrics(Counter(k for s,k in marked if s>=cutoff),num,area,cutoff),
                        original_reports_moved_below_cut=Counter(baseline_tags[removed]),
                        ranking_diagnostics=evaluator.summaries(marked,num,area,{"old":cutoff})["ranking"])
                report[scope]=local
    pooled={}
    for scope,methods in accumulated.items():
        num,area = totals[scope]
        pooled[scope] = {}
        for arm,rows in methods.items():
            rows.sort(key=lambda v:-v[0])
            pooled[scope][arm]=evaluator.summaries(rows,num,area,{"old":cutoff})
    return all_reports,pooled


def run(data):
    sys.path.insert(0, str(PUBLIC/"candidate_background_control"))
    import fit_and_score as prior
    lock = PUBLIC/"dense_polar_channels"/"thresholds.json"
    immutable = lock.read_bytes()
    cutoff = json.loads(immutable)["locks"]["aligned"]["cal_recall80"]
    fitted,info = train(data,prior,cutoff)
    days, pooled = evaluate(data,prior,cutoff,fitted)
    assert lock.read_bytes()==immutable
    ordinary=pooled["full_supported"]["ordinary"]["locked"]["old"]
    assert (ordinary["tp"],ordinary["fp"])==(136,631)
    result=dict(original_cutoff=cutoff, original_lock_sha256=hashlib.sha256(immutable).hexdigest(),
                training=info,by_day=days,pooled=pooled, formal_confirmation="unscored",
                temporary_artifacts_written=0)
    (HERE/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data",type=Path)
    run(cli.parse_args().data)

