"""Shared conservative supervision for regular and degenerate analytic roots."""
import numpy as np
from experiment.ik_branch import branch_ids_from_q

SUPERVISION_POLICY = 'regular_roots_mask_unknown_negatives_v1'


def regular_root_supervision(qs):
    ids=branch_ids_from_q(np.asarray(qs,dtype=float).reshape(-1,6))
    labels=np.zeros(8,dtype=bool)
    labels[ids[ids>=0]]=True
    unknown=bool(np.any(ids<0))
    # Known regular positives remain supervised. A degenerate root cannot
    # justify a negative label for any ordinary branch slot.
    known=labels.copy() if unknown else np.ones(8,dtype=bool)
    return labels,known,unknown


def grasp_supervision(labels, known):
    """Union label is known if positive, or if all branch negatives are known.

    Works with numpy arrays and torch tensors.
    """
    positive=labels.any(-1)
    return positive, positive | known.all(-1)
