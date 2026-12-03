"""An early-only score normalization and a bounded contribution from native echo contrast."""
import numpy as np

BASES = ("os","k_uncensored","joshi_k")
FEATURES = ("phase256","reverse256","incoherent256","phase64","excess256","reverse_excess256")
INDEX = (1,2,3)


def raw_values(classic, phase):
    os, plain, masked = classic[:,INDEX].T
    short, correct, reverse, incoherent = phase.T
    return (np.column_stack((os,np.log1p(np.maximum(0.,plain)),np.log1p(np.maximum(0.,masked)))),
            np.column_stack((correct,reverse,incoherent,short,correct-incoherent,reverse-incoherent)))


def measured(classic, phase):
    return np.isfinite(classic).all(axis=1) & np.isfinite(phase).all(axis=1)


def fit_scales(classic, phase):
    ready=measured(classic,phase)
    values=np.column_stack(raw_values(classic[ready],phase[ready]))
    bands=np.quantile(values,[.25,.5,.75],axis=0)
    widths=np.maximum(bands[2]-bands[0],.125)
    return {name:[float(middle),float(width)] for name,middle,width in zip((*BASES,*FEATURES),bands[1],widths,strict=True)}


def score_column(classic,phase,base,feature,strength,scales):
    ready=measured(classic,phase)
    values,x=raw_values(classic,phase)
    base0,base_width=scales[base]
    baseline=(values[:,BASES.index(base)]-base0)/base_width
    if strength:
        center,width=scales[feature]
        delta=np.tanh((x[:,FEATURES.index(feature)]-center)/width)
        baseline[ready]+=strength*delta[ready]
    return np.where(ready,baseline,np.nan)

