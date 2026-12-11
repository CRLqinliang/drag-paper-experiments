"""Recompute all original Fig.3 provenance candidates without selecting a geometry."""
from __future__ import annotations

import math
import numpy as np


def release_counts(valid, drag, max_release=2):
    # Python integers avoid overflow if a future graph has many more paths.
    active = np.asarray(valid[:-1] & valid[1:] & drag, dtype=bool)
    ways = np.zeros((max_release+1, active.shape[1]), dtype=object)
    ways[0] = active[0].astype(object)
    for row in active[1:]:
        ways[1:] += ways[:-1].sum(axis=1, keepdims=True)-ways[:-1]
        ways *= row
    return [int(x) for x in ways.sum(axis=1)]


def quantities(valid, drag, lambdas, *, families=8):
    import torch
    from new_experiment.core.mode_index import ModeIndex, action_matrix
    from new_experiment.core.hgdp import hgdp_verify
    from new_experiment.core.transition_prior import layer_prior
    mi = ModeIndex(valid.shape[1]//families, families)
    counts = release_counts(valid, drag)
    interior = len(valid)-2
    js = []
    masses = []
    cstar = None
    for lam in lambdas:
        h = hgdp_verify(torch.as_tensor(valid), torch.as_tensor(drag), mi,
            lambda rg, sw: action_matrix(mi, rg, sw, dtype=torch.float64),
            mu_rg=1., mu_sw=1., lambda_rg=lam/2, lambda_sw=lam/2, compute_path_width=False)
        cstar = float(h.c_star) if h.hard_pass else None
        js.append(float(h.j_shgdp))
        p = layer_prior(lam, mi, interior)
        masses.append([w/mi.num_modes * p.p_stay**max(0,interior-r) *
                       (p.p_rel/max(1,mi.num_modes-1))**r if r <= interior else 0.
                       for r,w in enumerate(counts)])
    return {'M':interior,'W':counts,'Lambda':list(lambdas),'S_by_Lambda':masses,
            'J_by_Lambda':js,'c_star':cstar}


def require_invariant(options):
    """Only common numerical quantities may be published for an ambiguous input."""
    if not options:
        raise ValueError('Missing original illustration candidates')
    first = options[0]
    for other in options[1:]:
        if first['M'] != other['M'] or first['W'] != other['W'] or first['c_star'] != other['c_star']:
            raise ValueError('Ambiguous Fig.3 geometry changes the recomputed reported quantities')
        for key in ('Lambda','S_by_Lambda','J_by_Lambda'):
            if not np.allclose(first[key],other[key],atol=1e-12,rtol=1e-12):
                raise ValueError('Ambiguous Fig.3 geometry changes the recomputed reported quantities')
    return dict(first)


def preview(records, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2,figsize=(9,3.5),layout='constrained')
    xs = np.arange(len(records))
    for r in range(3):
        values = np.asarray([x['W'][r] for x in records],float)
        axes[0].bar(xs+(r-1)*.25,np.where(values>0,values,np.nan),.25,label=f'r={r}')
    axes[0].set(yscale='log',ylabel='Hard-valid sequence count')
    axes[0].legend()
    for i,row in enumerate(records):
        j=row['J_by_Lambda'][row['Lambda'].index(.25)]
        if math.isfinite(j):axes[1].plot(i,j,'o',color='#C43C3C')
        else:axes[1].text(i,.94,'invalid',rotation=90,ha='center',va='top',
                          transform=axes[1].get_xaxis_transform(),fontsize=8)
    axes[1].set(ylabel='J_hgdp (Lambda=0.25)')
    for ax in axes:
        ax.set_xticks(xs,[f"{i+1}\nC={r['c_star'] if r['c_star'] is not None else 'inf'}" for i,r in enumerate(records)])
        ax.set_xlabel('Original case identity (actual new C*)')
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(path,dpi=180)
    plt.close(fig)
