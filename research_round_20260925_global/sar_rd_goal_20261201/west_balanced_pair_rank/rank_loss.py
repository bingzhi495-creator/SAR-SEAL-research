"""Balanced pair weights and a bounded local radar residual for known identities."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


ARMS=("point","uniform","score_matched","nearby","placebo_location")


def coupling(cost):
    """Entropy-one transport with uniform row and column masses."""
    kernel=np.exp(-cost)
    n,m=cost.shape
    a=np.full(n,1./n)
    b=np.full(m,1./m)
    u=np.ones(n)
    v=np.ones(m)
    for _ in range(5000):
        u=a/(kernel@v)
        v=b/(kernel.T@u)
        plan=(u[:,None]*kernel)*v
        if np.max(np.abs(plan.sum(1)-a))<1e-11:
            np.testing.assert_allclose(plan.sum(0),b,atol=1e-11,rtol=0.)
            return plan
    raise ValueError("Pair weighting marginals did not converge")


def loss(w,x,raw,role,groups):
    value=np.tanh(x@w)
    z=raw+2.*value
    point_mass=np.where(role==1.,.5/np.sum(role==1.),.5/np.sum(role==-1.))
    point=np.dot(point_mass,np.logaddexp(0.,-role*z))
    grad=-point_mass*role*expit(-role*z)
    if groups:
        pair_cost=0.
        pair_grad=np.zeros(len(x))
        for p,n,weights in groups:
            delta=z[p,None]-z[n][None]
            magnitudes=weights*expit(-delta)
            pair_cost+=np.sum(weights*np.logaddexp(0.,-delta))
            pair_grad[p]-=magnitudes.sum(axis=1)
            pair_grad[n]+=magnitudes.sum(axis=0)
        point=.5*(point+pair_cost/len(groups))
        grad=.5*(grad+pair_grad/len(groups))
    return float(point+.025*(w@w)), (2.*(1.-value**2)*grad)@x+.05*w


def fit(x,raw,role,groups):
    w=np.zeros(x.shape[1])
    solver=minimize(loss,w,args=(x,raw,role,groups),method="L-BFGS-B",jac=True,
                    options=dict(maxiter=160,ftol=1e-12,gtol=1e-8))
    if not solver.success:
        raise ValueError(str(solver.message))
    return solver.x, dict(steps=int(solver.nit),objective=float(solver.fun),
                          maximum_abs_training_correction=float(np.max(np.abs(2.*np.tanh(x@solver.x)))))

