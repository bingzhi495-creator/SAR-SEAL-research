"""Same-size categorical and conditional readouts on frozen native-RD measurements."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize, check_grad
from scipy.special import expit, logsumexp
from sklearn.metrics import roc_auc_score

from inputs import training_data

ARMS = {"flat_observed":("flat","observed"), "factor_observed":("factor","observed"),
        "factor_shifted":("factor","shifted"), "factor_raw":("factor","raw")}
RIDGE = .05
MAX_ITERATIONS = 160


def loss(weights, design, y, sw, architecture):
    matrix = weights.reshape(design.shape[1],2)
    v = design @ matrix
    case, vessel = y != 0, y == 2
    if architecture == "flat":
        logits = np.column_stack((np.zeros(len(v)),v))
        normal = logsumexp(logits,axis=1)
        matrix_gradient = np.exp(v-normal[:,None])-np.column_stack((y==1,vessel))
        source_loss = normal-logits[np.arange(len(v)),y]
    else:
        targets = np.column_stack((case,vessel))
        supported = np.column_stack((np.ones_like(case),case))
        source_loss = np.sum(supported*(np.logaddexp(0.,v)-targets*v),axis=1)
        matrix_gradient = supported*(expit(v)-targets)
    gradient = design.T @ (sw[:,None]*matrix_gradient)
    gradient[1:] += RIDGE*matrix[1:]
    return float(sw@source_loss + .5*RIDGE*np.square(matrix[1:]).sum()), gradient.ravel()


@dataclass
class Head:
    architecture: str
    mode: str
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray

    def apply(self, features):
        d = (features-self.mean)/self.scale
        v = self.weights[0]+d@self.weights[1:]
        if self.architecture=="flat":
            present_logit = logsumexp(v,axis=1)
            identity_logit = v[:,1]-v[:,0]
        else:
            present_logit,identity_logit = v.T
        presence, identity = expit(present_logit), expit(identity_logit)
        return presence*identity, presence, identity


def fit(data, project):
    features,y,report = training_data(data,project)
    sw = np.asarray([.2,.4,.4])[y]/np.bincount(y)[y]
    np.testing.assert_allclose(np.bincount(y,weights=sw),[.2,.4,.4],rtol=0,atol=1e-12)
    result, receipts = {}, {}
    for name,(architecture,mode) in ARMS.items():
        x = features[mode]
        mu, sd = x.mean(0), x.std(0)
        sd[sd<=1e-10] = 1.
        z = np.column_stack((np.ones(len(x)),(x-mu)/sd))
        initial = np.zeros(2*z.shape[1])
        objective = lambda w: loss(w,z,y,sw,architecture)
        loss_start,_ = objective(initial)
        probe = np.linspace(-.05,.05,len(initial))
        finite_gradient_error = check_grad(lambda w: objective(w)[0], lambda w:objective(w)[1], probe)
        assert finite_gradient_error<1e-6
        optimum = minimize(objective,initial,jac=True,method="L-BFGS-B",
                           options=dict(maxiter=MAX_ITERATIONS,ftol=1e-13,gtol=5e-9))
        assert optimum.success and optimum.fun<loss_start
        head = Head(architecture,mode,mu,sd,optimum.x.reshape(-1,2))
        p,o,h = head.apply(x)
        assert np.isfinite(p).all() and np.all((p>0.) & (p<1.))
        mask = y>0
        receipts[name] = dict(architecture=architecture, features=mode, parameters=len(initial),
                              optimization_steps=int(optimum.nit), objective_start=loss_start,
                              objective_final=float(optimum.fun), finite_difference_error=float(finite_gradient_error),
                              known_object_vs_weak_auc_in_fit=float(roc_auc_score(mask,o)),
                              ship_vs_nonship_auc_in_fit=float(roc_auc_score(y[mask]==2,h[mask])),
                              ship_vs_other_auc_in_fit=float(roc_auc_score(y==2,p)))
        result[name] = head
    return result, dict(cohort=report, methods=receipts, l2=RIDGE, iteration_cap=MAX_ITERATIONS)

