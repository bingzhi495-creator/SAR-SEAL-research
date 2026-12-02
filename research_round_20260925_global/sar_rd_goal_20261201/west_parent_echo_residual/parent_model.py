"""Cross-validated complex residuals for a point-source parent and candidate."""

import numpy as np

METRICS = ("parent_error", "parent_candidate_residual", "center_increment", "coherence")


def point_atom(columns, slant_columns, phase_cycles, bandwidth=1.):
    """Native range-sampled point with a fixed bandlimited amplitude profile."""
    cols, slant, phase = map(np.asarray, (columns, slant_columns, phase_cycles))
    if cols.ndim != 1 or slant.ndim != 1 or phase.shape != slant.shape or bandwidth <= 0:
        raise ValueError("Expected one slant coordinate and phase per pulse and a positive bandwidth")
    return np.sinc(bandwidth * (cols[None, :] - slant[:, None])) * np.exp(2j * np.pi * phase[:, None])


def _energy(a):
    return float(np.vdot(a, a).real)


def _ratio(numerator, denominator):
    return numerator / denominator if denominator > 0 else np.nan


def _select_parent(observed, alternatives, outer, train):
    source = observed[train][outer[train]]
    options = alternatives[:, train][:, outer[train]]
    norms = np.abs(options) ** 2
    magnitudes = norms.sum(axis=1)
    products = options.conj() @ source
    gains = np.divide(abs(products) ** 2, magnitudes, out=np.full(len(options), -np.inf), where=magnitudes > 0)
    winner = int(np.argmax(gains))
    if not np.isfinite(gains[winner]):
        raise ValueError("The parent hypotheses must have measured outer-interval support")
    return winner


def _one_direction(observed, candidate, parent, outer, inner, train, test):
    training_parent = parent[train][outer[train]]
    parent_coeff = np.vdot(training_parent, observed[train][outer[train]]) / _energy(training_parent)
    without_candidate_fit = observed[train] - parent_coeff * parent[train]
    candidate_in = candidate[train][inner[train]]
    candidate_coeff = np.vdot(candidate_in, without_candidate_fit[inner[train]]) / _energy(candidate_in)

    parent_fit = observed[test] - parent_coeff * parent[test]
    center_fit = parent_fit - candidate_coeff * candidate[test]
    observed_inner = observed[test][inner[test]]
    parent_residual = parent_fit[inner[test]]
    candidate_residual = center_fit[inner[test]]
    norm = np.linalg.norm(parent[train]) * np.linalg.norm(candidate[train])
    coherence = abs(np.vdot(parent[train], candidate[train])) / norm
    return (_ratio(_energy(parent_fit[outer[test]]), _energy(observed[test][outer[test]])),
            _ratio(_energy(parent_residual), _energy(observed_inner)),
            1 - _ratio(_energy(candidate_residual), _energy(parent_residual)),
            float(coherence))


def validate_hypotheses(observed, candidate, parents, mirrored, outer, inner):
    """Fit each half in turn and evaluate it only on the other half.

    Each parent is selected using training data outside the candidate range
    tube. Its paired nuisance control is the reflected site at the same index.
    Both amplitudes use the same observed samples. A competing model adds a
    candidate-center component fitted on the training half within the tube.
    Values retain direction.
    """
    y, atom, p, m = map(np.asarray, (observed, candidate, parents, mirrored))
    outer, inner = np.asarray(outer), np.asarray(inner)
    if (y.ndim != 2 or len(y) < 2 or len(y) % 2 or atom.shape != y.shape
            or p.ndim != 3 or not len(p) or m.shape != p.shape or p.shape[1:] != y.shape
            or outer.shape != inner.shape or outer.shape != y.shape
            or outer.dtype != bool or inner.dtype != bool or np.any(outer & inner)
            or not all(np.isfinite(a).all() for a in (y, atom, p, m))):
        raise ValueError("Unaligned observed block, matched hypotheses or fit masks")
    half = len(y) // 2
    a, b = slice(None, half), slice(half, None)
    if not all(mask[turn].any() for mask in (outer, inner) for turn in (a, b)):
        raise ValueError("Both disjoint halves need inner and outer samples")
    by_name = {"real": [], "mirror": []}
    for train, test in ((a, b), (b, a)):
        choice = _select_parent(y, p, outer, train)
        for name, parent in (("real", p[choice]), ("mirror", m[choice])):
            by_name[name].append(_one_direction(y, atom, parent, outer, inner, train, test))
    return {f"{name}_{k}": value for name, metrics in by_name.items()
            for k, value in zip(METRICS, np.asarray(metrics).T, strict=True)}
