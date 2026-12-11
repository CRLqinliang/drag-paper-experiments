"""Toy correctness tests for the j_shgdp_v1 protocol (plan Sec. 1, "核心语义
与 toy 测试"). Must all pass before any large-scale experiment is run.

Run directly: ``python3 experiment/protocol_v2/test_protocol_v2.py``
(same convention as ``experiment/trajectory_cache/test_compat.py``).
"""
from __future__ import annotations

import itertools
import math
import sys

import numpy as np
import torch

from experiment.protocol_v2 import transition_prior
from experiment.protocol_v2.mode_index import ModeIndex, action_matrix, action_type
from experiment.protocol_v2.softdp import (
    bottleneck_term,
    local_cost_normalized,
    nmin,
    one_stage_softdp_diagnostic,
    pointwise_term,
    pose_score,
    two_stage_softdp,
    two_stage_softdp_fast,
    two_stage_softdp_fast_hard_masked,
)
from experiment.protocol_v2.hgdp import (
    hgdp_verify,
    log_s_h,
    log_s_h_by_release,
    path_log_counts_by_release,
    soft_expected_release_counts,
    template_universe_log_count,
    viterbi_best_path,
)
from experiment.protocol_v2.hgdp_diagnostics import (
    hgdp_broken_regions,
    hgdp_failure_anatomy,
    region_signature_strictly_improves,
)
from experiment.protocol_v2.cut_window import (
    FixedEndpointUnrepairable,
    free_mask_for_broken_regions,
    free_mask_for_cut,
)
from experiment.protocol_v2.selection import (
    Candidate,
    build_omega,
    select,
    select_connectivity,
    select_preserve_feasible,
    select_preserve_infeasible,
)
from experiment.protocol_v2.bo_objectives import (
    FixedScales,
    TaskOutcome,
    bo_objective,
    bo_objective_feasible,
    bo_objective_fixed_scale,
    bo_objective_infeasible,
    bo_objective_infeasible_connectivity,
    bo_objective_infeasible_preserve,
    default_eps_t,
    q_c_d_first_fixed,
    q_c_j_first_fixed,
)
from experiment.protocol_v2.ebm_cost import mode_cost, mode_probability


# ---------------------------------------------------------------------------
# Sec. 1: action semantics
# ---------------------------------------------------------------------------

def test_action_matrix():
    mi = ModeIndex(num_grasps=3, num_families=8)
    A = action_matrix(mi, mu_rg=1.0, mu_sw=0.4)
    k = mi.grasp_ids()
    m = mi.family_ids()
    for u, v in itertools.product(range(mi.num_modes), range(mi.num_modes)):
        if u == v:
            continue
        if k[u] == k[v]:
            assert abs(float(A[u, v]) - 0.4) < 1e-12, "same-grasp diff-family must cost mu_sw"
        else:
            assert abs(float(A[u, v]) - 1.0) < 1e-12, "diff-grasp must cost mu_rg regardless of family"
    print("PASS  test_action_matrix")


def test_action_type_regrasp_never_adds_switch():
    mi = ModeIndex(num_grasps=2, num_families=8)
    # grasp 0 family 3 -> grasp 1 family 5: different grasp AND different family.
    u = mi.mode_of(0, 3)
    v = mi.mode_of(1, 5)
    assert action_type(mi, u, v) == "regrasp"
    A = action_matrix(mi, mu_rg=2.0, mu_sw=0.7)
    assert abs(float(A[u, v]) - 2.0) < 1e-12, "regrasp with a family change must still cost exactly mu_rg"
    print("PASS  test_action_type_regrasp_never_adds_switch")


# ---------------------------------------------------------------------------
# Sec. 1: SoftDP toy / brute-force cross-check
# ---------------------------------------------------------------------------

def _naive_two_stage_softdp(c_bar: np.ndarray, A: np.ndarray, t_s: float) -> float:
    """Independent, unvectorized reference implementation of the exact same
    recursion as ``softdp.two_stage_softdp`` (plain Python loops, no
    broadcasting), used as a cross-check for the batched tensor version.
    """
    L_plus_1, U = c_bar.shape

    def nmin_list(xs: list[float]) -> float:
        # Stable computation of -t*log((1/n) * sum(exp(-x/t))) by factoring
        # out exp(-min(xs)/t): nmin = m - t*log(sum(exp(-(x-m)/t)) / n).
        n = len(xs)
        m = min(xs)
        s = sum(math.exp(-(x - m) / t_s) for x in xs)
        return m - t_s * math.log(s / n)

    F = [c_bar[0, u] for u in range(U)]
    F = [F[u] + c_bar[1, u] for u in range(U)]  # F_1

    for l in range(1, L_plus_1 - 1):
        R = []
        for v in range(U):
            cands = [F[v]]
            for u in range(U):
                if u == v:
                    continue
                cands.append(F[u] + A[u, v] + c_bar[l, v])
            R.append(nmin_list(cands))
        F = [R[w] + c_bar[l + 1, w] for w in range(U)]

    return nmin_list(F)


def test_softdp_bruteforce():
    rng = np.random.default_rng(0)
    K, B, L = 2, 2, 3  # U = 4, small enough for a clean cross-check
    U = K * B
    mi = ModeIndex(num_grasps=K, num_families=B)
    mu_rg, mu_sw, t_s = 1.3, 0.6, 0.8

    c = rng.uniform(0.0, 2.0, size=(L + 1, U)).astype(np.float64)
    c_bar_np = c / float(L + 1)
    A_t = action_matrix(mi, mu_rg, mu_sw, dtype=torch.float64)
    A_np = A_t.numpy()

    ref = _naive_two_stage_softdp(c_bar_np, A_np, t_s)

    c_bar_t = torch.as_tensor(c_bar_np, dtype=torch.float64)
    j_sdp, _ = two_stage_softdp(c_bar_t, A_t, t_s)
    got = float(j_sdp.item())

    assert abs(got - ref) < 1e-8, f"vectorized vs naive mismatch: {got} vs {ref}"
    print("PASS  test_softdp_bruteforce")


def test_softdp_gradients_finite_and_nonzero():
    K, B, L = 2, 2, 3
    U = K * B
    mi = ModeIndex(num_grasps=K, num_families=B)
    A = action_matrix(mi, 1.0, 0.4, dtype=torch.float64)

    torch.manual_seed(0)
    c = torch.rand(L + 1, U, dtype=torch.float64, requires_grad=True)
    c_bar = local_cost_normalized(c, L + 1)
    j_sdp, _ = two_stage_softdp(c_bar, A, t_s=0.7)
    j_sdp.backward()
    assert c.grad is not None and torch.isfinite(c.grad).all()
    assert c.grad.abs().sum().item() > 0.0
    print("PASS  test_softdp_gradients_finite_and_nonzero")


def test_softdp_gradient_matches_finite_difference():
    K, B, L = 2, 2, 2
    U = K * B
    mi = ModeIndex(num_grasps=K, num_families=B)
    A = action_matrix(mi, 1.0, 0.5, dtype=torch.float64)

    torch.manual_seed(1)
    c0 = torch.rand(L + 1, U, dtype=torch.float64)

    def loss(c):
        c_bar = local_cost_normalized(c, L + 1)
        j_sdp, _ = two_stage_softdp(c_bar, A, t_s=0.6)
        return j_sdp

    c = c0.clone().requires_grad_(True)
    loss(c).backward()
    analytic = c.grad.clone()

    eps = 1e-6
    numeric = torch.zeros_like(c0)
    it = np.ndindex(*c0.shape)
    for idx in it:
        cp = c0.clone()
        cp[idx] += eps
        lp = float(loss(cp).item())
        cm = c0.clone()
        cm[idx] -= eps
        lm = float(loss(cm).item())
        numeric[idx] = (lp - lm) / (2 * eps)

    max_err = (analytic - numeric).abs().max().item()
    assert max_err < 1e-4, f"gradient check failed, max abs err = {max_err}"
    print("PASS  test_softdp_gradient_matches_finite_difference")


def test_nmin_normalized_vs_unnormalized_same_ranking():
    """Confirm the normalization constant does not change rankings/gradients
    (plan invariant, mirrors legacy exp_detail.md 14.2)."""
    torch.manual_seed(2)
    x1 = torch.rand(5, dtype=torch.float64, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)

    n1 = nmin(x1, 0.5)
    lse2 = -0.5 * torch.logsumexp(-x2 / 0.5, dim=-1)  # unnormalized soft-min

    n1.backward()
    lse2.backward()

    assert torch.allclose(x1.grad, x2.grad, atol=1e-10), "gradients must be identical up to the constant offset"
    print("PASS  test_nmin_normalized_vs_unnormalized_same_ranking")


def test_pos_and_btl_terms():
    from experiment.protocol_v2.softdp import balance_term

    torch.manual_seed(3)
    L_plus_1, U = 5, 4
    c = torch.rand(L_plus_1, U, dtype=torch.float64)
    q = pose_score(c, t_p=0.5)
    assert q.shape == (L_plus_1,)
    j_pos = pointwise_term(q)
    j_btl = bottleneck_term(q, t_b=0.3)
    j_bal = balance_term(q)
    assert torch.isfinite(j_pos) and torch.isfinite(j_btl) and torch.isfinite(j_bal)
    # J_btl is a soft-max over waypoints: it must be >= the plain mean J_pos
    # whenever Q is non-constant (soft-max >= mean, by Jensen).
    assert float(j_btl.item()) >= float(j_pos.item()) - 1e-8
    # Legacy J_bal: length-normalized sum of squared adjacent Q jumps.
    expected = float(((q[1:] - q[:-1]) ** 2).sum().item() / L_plus_1)
    assert abs(float(j_bal.item()) - expected) < 1e-12
    print("PASS  test_pos_and_btl_terms")


def test_align_btl_layer_mask_variable_waypoints():
    """Cut masks must survive arc-length resample length changes (105→117)."""
    import numpy as np
    from experiment.protocol_v2.softdp import (
        align_btl_layer_mask,
        bottleneck_term,
        layer_mask_from_s_window,
    )

    n_old, n_new = 105, 117
    mask = np.zeros(n_old, dtype=bool)
    mask[40:43] = True
    s_ref = np.linspace(0.0, 1.0, n_old)
    s_new = np.linspace(0.0, 1.0, n_new)
    aligned = align_btl_layer_mask(mask, n_new=n_new, s_new=s_new, s_ref=s_ref)
    assert aligned.shape == (n_new,)
    assert aligned.any()
    # Same cut in s-space via window should agree.
    sel = s_ref[mask]
    via_window = layer_mask_from_s_window(s_new, float(sel.min()), float(sel.max()))
    assert np.array_equal(aligned, via_window)

    q = torch.randn(n_new, dtype=torch.float64)
    j = bottleneck_term(q, t_b=0.3, layer_mask=torch.as_tensor(mask))
    assert torch.isfinite(j)
    print("PASS  test_align_btl_layer_mask_variable_waypoints")


def test_one_stage_diagnostic_differs_from_two_stage():
    """The one-stage baseline must be a genuinely independent code path
    (plan: 'Do not reuse the two-stage recursion with a renamed output'),
    and should generally give a different score on a case engineered to
    require a post-action mode check at the SAME waypoint as the release.
    """
    K, B, L = 2, 2, 3
    U = K * B
    mi = ModeIndex(num_grasps=K, num_families=B)
    A = action_matrix(mi, 1.0, 0.4, dtype=torch.float64)

    # Make mode 0 cheap everywhere except layer 2, where mode 0 is very
    # expensive but mode 1 is cheap -- a case where the two-stage recursion
    # can profitably release into mode 1 exactly at layer 2, while the
    # one-stage baseline (mode change only strictly between waypoints, using
    # the SAME transition cost definition but no "check the target mode at
    # the source layer" bookkeeping) generally scores this differently.
    c = torch.full((L + 1, U), 5.0, dtype=torch.float64)
    c[:, 0] = 0.1
    c[2, 0] = 5.0
    c[2, 1] = 0.1

    c_bar = local_cost_normalized(c, L + 1)
    j_sdp, _ = two_stage_softdp(c_bar, A, t_s=0.3)
    j_1dp = one_stage_softdp_diagnostic(c, A, t_s=0.3)
    assert math.isfinite(float(j_sdp.item())) and math.isfinite(float(j_1dp.item()))
    assert abs(float(j_sdp.item()) - float(j_1dp.item())) > 1e-6, "one-stage and two-stage must differ on this case"
    print("PASS  test_one_stage_diagnostic_differs_from_two_stage")


# ---------------------------------------------------------------------------
# Sec. 1: HG-DP toy / exhaustive-enumeration cross-check
# ---------------------------------------------------------------------------

def _enumerate_from(l, incoming_mode, cost_so_far, valid, drag_valid, mi, mu_rg, mu_sw, L_plus_1, U, out):
    """Recursively enumerate release choices at layer ``l`` (if interior)
    and the forced drag to ``l + 1``, accumulating into ``out``. Used by the
    still-valid minimum-release-path / path-width brute-force checks below
    (unaffected by the prior-weighted rewrite -- ``mu_rg``/``mu_sw`` here
    describe ``C(z)``, the representative-path cost, not the all-path
    prior)."""
    if l == L_plus_1 - 1:
        out.append(cost_so_far)
        return
    for v in range(U):
        if not valid[l, v]:
            continue
        if v == incoming_mode:
            step_cost = 0.0
        else:
            step_cost = mu_rg if action_type(mi, incoming_mode, v) == "regrasp" else mu_sw
        if not (valid[l + 1, v] and drag_valid[l, v]):
            continue
        _enumerate_from(l + 1, v, cost_so_far + step_cost, valid, drag_valid, mi, mu_rg, mu_sw, L_plus_1, U, out)


def _enumerate_log_prior_from(l, incoming_mode, log_prior_so_far, valid, drag_valid, log_t, L_plus_1, U, out):
    """Recursively enumerate release choices at layer ``l`` (if interior)
    and the forced drag to ``l + 1``, accumulating log ``P_0(z)`` (NOT a
    cost) into ``out``. Brute-force reference for ``hgdp.log_s_h``."""
    if l == L_plus_1 - 1:
        out.append(log_prior_so_far)
        return
    for v in range(U):
        if not valid[l, v]:
            continue
        lt = float(log_t[incoming_mode, v])
        if not math.isfinite(lt):
            continue
        if not (valid[l + 1, v] and drag_valid[l, v]):
            continue
        _enumerate_log_prior_from(l + 1, v, log_prior_so_far + lt, valid, drag_valid, log_t, L_plus_1, U, out)


def _brute_force_log_sh(valid, drag_valid, mi: ModeIndex, lambda_rg: float, lambda_sw: float):
    """Exhaustively enumerate every path through the phase-expanded
    topology and sum ``P_0(z)`` directly (feasible under the SAME rules as
    ``hgdp.log_s_h``). Only tractable for tiny L, K, B (the whole point of
    a toy test)."""
    L_plus_1, U = valid.shape
    m_layers = transition_prior.num_release_layers(L_plus_1)
    prior = transition_prior.layer_probabilities(lambda_rg, lambda_sw, mi, m_layers)
    log_t = transition_prior.log_transition_matrix(mi, prior, dtype=torch.float64).numpy()
    log_init = transition_prior.log_init_prior(U)

    terms: list[float] = []
    for m0 in range(U):
        if not valid[0, m0]:
            continue
        if not (valid[1, m0] and drag_valid[0, m0]):
            continue
        # m0 carries into m1 with the uniform initial-mode log-prior.
        results: list[float] = []
        _enumerate_log_prior_from(1, m0, log_init, valid, drag_valid, log_t, L_plus_1, U, results)
        terms.extend(results)

    if not terms:
        return float("-inf")
    m = max(terms)
    return m + math.log(sum(math.exp(x - m) for x in terms))


def _default_action_matrix_fn(mi: ModeIndex):
    def fn(mu_rg, mu_sw):
        # Must stay differentiable w.r.t. mu_rg/mu_sw when they are tensors
        # requiring grad (the minimum-release representative path's action
        # matrix is independent of the all-path prior) -- do NOT convert
        # through float()/.item() here.
        return action_matrix(mi, mu_rg, mu_sw, dtype=torch.float64)
    return fn


def test_hgdp_toy_all_valid_gives_zero_j_shgdp():
    """With every state and every drag edge valid, the prior-weighted score
    must reduce to ``S_h = 1`` (``J_shgdp = 0``) for ANY ``L``/``U``
    (``new_method.md`` Sec. 10.1 "All-valid invariance") -- unlike the old
    counting measure, this does NOT require ``mu_rg = mu_sw = 0`` and does
    NOT depend on the waypoint count ``L``.
    """
    for K, B, L in [(2, 2, 3), (3, 8, 5), (1, 8, 4), (5, 1, 2), (1, 1, 6)]:
        U = K * B
        mi = ModeIndex(num_grasps=K, num_families=B)
        valid = torch.ones(L + 1, U, dtype=torch.bool)
        drag_valid = torch.ones(L, U, dtype=torch.bool)
        A_fn = _default_action_matrix_fn(mi)
        res = hgdp_verify(
            valid, drag_valid, mi, A_fn, mu_rg=1.0, mu_sw=0.5, t_h=1.0,
            lambda_rg=0.5, lambda_sw=0.5,
        )
        assert res.hard_pass, f"K={K},B={B},L={L}: expected hard_pass"
        assert abs(res.log_s_h) < 1e-8, f"K={K},B={B},L={L}: log_s_h={res.log_s_h}"
        assert abs(res.j_shgdp) < 1e-8, f"K={K},B={B},L={L}: j_shgdp={res.j_shgdp}"
    print("PASS  test_hgdp_toy_all_valid_gives_zero_j_shgdp")


def test_hgdp_toy_bruteforce_random_prior():
    """``log_s_h`` must match brute-force enumeration of ``P_0(z)`` under
    random hard-valid masks (``new_method.md`` Sec. 6.1)."""
    rng = np.random.default_rng(7)
    K, B, L = 2, 2, 3
    U = K * B
    mi = ModeIndex(num_grasps=K, num_families=B)
    lambda_rg, lambda_sw = 0.6, 0.3

    m_layers = transition_prior.num_release_layers(L + 1)
    prior = transition_prior.layer_probabilities(lambda_rg, lambda_sw, mi, m_layers)
    log_t = transition_prior.log_transition_matrix(mi, prior, dtype=torch.float64)
    log_init = transition_prior.log_init_prior(U)

    for trial in range(8):
        valid_np = rng.random((L + 1, U)) > 0.25
        drag_np = rng.random((L, U)) > 0.25
        valid = torch.as_tensor(valid_np)
        drag_valid = torch.as_tensor(drag_np)

        ref_log_sh = _brute_force_log_sh(valid_np, drag_np, mi, lambda_rg, lambda_sw)
        got_log_sh = float(log_s_h(valid, drag_valid, log_t, log_init).item())

        if math.isinf(ref_log_sh):
            assert math.isinf(got_log_sh), f"trial {trial}: expected -inf, got {got_log_sh}"
        else:
            assert abs(got_log_sh - ref_log_sh) < 1e-6, f"trial {trial}: {got_log_sh} vs {ref_log_sh}"
    print("PASS  test_hgdp_toy_bruteforce_random_prior")


def test_transition_row_normalization():
    """Every template source mode's release-transition row must sum to 1
    (``new_method.md`` Sec. 4, 10.2), for regular catalogs AND the ``K=1``/
    ``B=1`` degenerate cases where a whole action category is disabled."""
    for K, B in [(1, 1), (1, 8), (5, 1), (4, 8), (57, 8)]:
        mi = ModeIndex(num_grasps=K, num_families=B)
        for m_layers in (0, 1, 50, 300):
            prior = transition_prior.layer_probabilities(0.5, 0.5, mi, m_layers)
            log_t = transition_prior.log_transition_matrix(mi, prior, dtype=torch.float64)
            assert transition_prior.check_row_normalized(log_t), (
                f"K={K},B={B},M={m_layers}: rows do not sum to 1"
            )
    print("PASS  test_transition_row_normalization")


def test_release_count_prior_stable_across_waypoint_counts():
    """``Pr(N_rg + N_sw = 0) = p_stay ** M`` must equal ``exp(-Lambda)``
    independent of ``M`` (``new_method.md`` Sec. 3.1, 10.3): increasing the
    waypoint count must NOT push the release-count prior toward more
    releases."""
    mi = ModeIndex(num_grasps=6, num_families=8)
    lambda_rg, lambda_sw = 0.3, 0.7
    expected = math.exp(-(lambda_rg + lambda_sw))
    for m_layers in (1, 10, 50, 100, 500):
        prior = transition_prior.layer_probabilities(lambda_rg, lambda_sw, mi, m_layers)
        got = transition_prior.release_count_zero_probability(prior)
        assert abs(got - expected) < 1e-9, f"M={m_layers}: {got} vs {expected}"
    print("PASS  test_release_count_prior_stable_across_waypoint_counts")


def test_hgdp_monotonic_under_added_validity():
    """Making one more state/edge hard-valid must never DECREASE ``S_h``
    (never increase ``J_shgdp``) (``new_method.md`` Sec. 10.4)."""
    rng = np.random.default_rng(23)
    K, B, L = 2, 2, 4
    U = K * B
    mi = ModeIndex(num_grasps=K, num_families=B)
    A_fn = _default_action_matrix_fn(mi)

    for _ in range(8):
        valid = rng.random((L + 1, U)) > 0.5
        drag_valid = rng.random((L, U)) > 0.5
        valid_t = torch.as_tensor(valid)
        drag_t = torch.as_tensor(drag_valid)
        res0 = hgdp_verify(valid_t, drag_t, mi, A_fn, mu_rg=1.0, mu_sw=0.5, t_h=1.0)

        # Flip one currently-False entry in `valid` to True.
        false_idx = np.argwhere(~valid)
        if false_idx.size == 0:
            continue
        i = rng.integers(0, false_idx.shape[0])
        l, u = false_idx[i]
        valid2 = valid.copy()
        valid2[l, u] = True
        res1 = hgdp_verify(torch.as_tensor(valid2), drag_t, mi, A_fn, mu_rg=1.0, mu_sw=0.5, t_h=1.0)

        assert res1.log_s_h >= res0.log_s_h - 1e-9, (
            f"log_s_h decreased after adding validity: {res0.log_s_h} -> {res1.log_s_h}"
        )
        if res0.hard_pass and res1.hard_pass:
            assert res1.j_shgdp <= res0.j_shgdp + 1e-9, (
                f"j_shgdp increased after adding validity: {res0.j_shgdp} -> {res1.j_shgdp}"
            )
    print("PASS  test_hgdp_monotonic_under_added_validity")


def test_hgdp_no_valid_path_gives_infinite_j_shgdp():
    K, B, L = 2, 2, 2
    U = K * B
    mi = ModeIndex(num_grasps=K, num_families=B)
    valid = torch.ones(L + 1, U, dtype=torch.bool)
    drag_valid = torch.zeros(L, U, dtype=torch.bool)  # every drag edge invalid -> no path at all

    res = hgdp_verify(valid, drag_valid, mi, _default_action_matrix_fn(mi), mu_rg=1.0, mu_sw=0.5, t_h=1.0)
    assert res.hard_pass is False
    assert res.j_shgdp == float("inf")
    assert res.failure_reason == "no_hard_valid_path"
    print("PASS  test_hgdp_no_valid_path_gives_infinite_j_shgdp")


def test_hgdp_j_shgdp_nonnegative_when_finite():
    rng = np.random.default_rng(11)
    K, B, L = 2, 2, 4
    U = K * B
    mi = ModeIndex(num_grasps=K, num_families=B)
    A_fn = _default_action_matrix_fn(mi)

    for _ in range(10):
        valid = torch.as_tensor(rng.random((L + 1, U)) > 0.15)
        drag_valid = torch.as_tensor(rng.random((L, U)) > 0.15)
        res = hgdp_verify(valid, drag_valid, mi, A_fn, mu_rg=1.0, mu_sw=0.4, t_h=1.0)
        if res.hard_pass:
            assert res.j_shgdp >= -1e-9, f"J_shgdp must be >= 0 when finite, got {res.j_shgdp}"
    print("PASS  test_hgdp_j_shgdp_nonnegative_when_finite")


def test_hgdp_viterbi_matches_bruteforce_min_cost():
    rng = np.random.default_rng(13)
    K, B, L = 2, 2, 3
    U = K * B
    mi = ModeIndex(num_grasps=K, num_families=B)
    mu_rg, mu_sw = 1.2, 0.5

    for trial in range(8):
        valid_np = rng.random((L + 1, U)) > 0.2
        drag_np = rng.random((L, U)) > 0.2
        valid = torch.as_tensor(valid_np)
        drag_valid = torch.as_tensor(drag_np)
        A = action_matrix(mi, mu_rg, mu_sw, dtype=torch.float64)

        # brute-force min cost via the same enumerator, tracking min instead of sum.
        best = math.inf
        for m0 in range(U):
            if not (valid_np[0, m0] and valid_np[1, m0] and drag_np[0, m0]):
                continue
            costs: list[float] = []
            _enumerate_from(1, m0, 0.0, valid_np, drag_np, mi, mu_rg, mu_sw, L + 1, U, costs)
            if costs:
                best = min(best, min(costs))

        path, cost, n_rg, n_sw = viterbi_best_path(valid, drag_valid, A, mi)
        if math.isinf(best):
            assert path is None, f"trial {trial}: expected no path"
        else:
            assert path is not None, f"trial {trial}: expected a path"
            assert abs(cost - best) < 1e-8, f"trial {trial}: viterbi cost {cost} vs bruteforce {best}"
    print("PASS  test_hgdp_viterbi_matches_bruteforce_min_cost")


def test_hgdp_soft_expected_counts_are_convex_combination():
    """Posterior expected ``N_rg_bar``/``N_sw_bar`` under ``P_0`` (see
    ``hgdp.soft_expected_release_counts``) must lie within ``[0, L-1]``
    (there are at most ``L-1`` release opportunities) whenever the
    trajectory hard-passes -- this bound is unaffected by the switch from
    the old counting measure to the prior-weighted measure."""
    rng = np.random.default_rng(17)
    K, B, L = 2, 2, 4
    U = K * B
    mi = ModeIndex(num_grasps=K, num_families=B)
    A_fn = _default_action_matrix_fn(mi)

    valid = torch.as_tensor(rng.random((L + 1, U)) > 0.1)
    drag_valid = torch.as_tensor(rng.random((L, U)) > 0.1)
    res = hgdp_verify(valid, drag_valid, mi, A_fn, mu_rg=1.0, mu_sw=0.4, t_h=1.0)
    if res.hard_pass:
        assert res.n_rg_bar is not None and res.n_sw_bar is not None
        assert -1e-6 <= res.n_rg_bar <= (L - 1) + 1e-6
        assert -1e-6 <= res.n_sw_bar <= (L - 1) + 1e-6
    print("PASS  test_hgdp_soft_expected_counts_are_convex_combination")


def test_posterior_release_counts_match_prior_when_all_valid():
    """When every state/edge is hard-valid (posterior == prior), the
    posterior expected release count must equal ``lambda_rg``/``lambda_sw``
    (up to the ``1 - exp(-Lambda)`` finite-``M`` correction), NOT explode
    with the number of template paths (``new_method.md`` Sec. 10.6 --
    contrast with the old counting measure, under which the posterior
    mean release count could reach several tens under real production
    ``L``/``U``, because combinatorially many high-release paths dominated
    ``Z_h`` regardless of ``t_h``)."""
    K, B, L = 4, 8, 40
    U = K * B
    mi = ModeIndex(num_grasps=K, num_families=B)
    valid = torch.ones(L + 1, U, dtype=torch.bool)
    drag_valid = torch.ones(L, U, dtype=torch.bool)
    A_fn = _default_action_matrix_fn(mi)
    lambda_rg, lambda_sw = 0.3, 0.7

    res = hgdp_verify(
        valid, drag_valid, mi, A_fn, mu_rg=1.0, mu_sw=1.0, t_h=1.0,
        lambda_rg=lambda_rg, lambda_sw=lambda_sw,
    )
    assert res.hard_pass
    m_layers = L - 1
    # Closed form: E[N_rg] = M * p_rg (each of the M i.i.d. layers
    # independently regrasps with probability p_rg under the untilted prior).
    prior = transition_prior.layer_probabilities(lambda_rg, lambda_sw, mi, m_layers)
    expected_rg = m_layers * prior.p_rg
    expected_sw = m_layers * prior.p_sw
    assert abs(res.n_rg_bar - expected_rg) < 1e-6, f"{res.n_rg_bar} vs {expected_rg}"
    assert abs(res.n_sw_bar - expected_sw) < 1e-6, f"{res.n_sw_bar} vs {expected_sw}"
    # The key acceptance criterion: total expected release count stays near
    # Lambda, not near the ~tens/hundreds a combinatorially-dominated old
    # counting measure would have produced at this U/L.
    assert res.n_rg_bar + res.n_sw_bar < 5.0 * (lambda_rg + lambda_sw)
    print("PASS  test_posterior_release_counts_match_prior_when_all_valid")


def test_prior_mass_binomial_and_k_max():
    mi = ModeIndex(num_grasps=4, num_families=8)
    prior = transition_prior.layer_probabilities(0.5, 0.5, mi, 40)
    pi = transition_prior.prior_mass_by_release_count(prior)
    assert abs(sum(pi) - 1.0) < 1e-12
    # Lambda=1 => pi(0)=e^{-1}
    assert abs(pi[0] - math.exp(-1.0)) < 1e-12
    k_max = transition_prior.k_max_for_mass_coverage(prior, mass_threshold=0.999)
    assert k_max == 5, f"expected K_max=5 for Lambda=1, got {k_max}"
    print("PASS  test_prior_mass_binomial_and_k_max")


def test_log_s_h_by_release_matches_total_and_bruteforce():
    """S_{h,k} sums to S_h; matches brute-force prior mass on tiny graphs."""
    rng = np.random.default_rng(23)
    K, B, L = 2, 2, 3
    U = K * B
    mi = ModeIndex(num_grasps=K, num_families=B)
    lambda_rg, lambda_sw = 0.5, 0.5
    m_layers = transition_prior.num_release_layers(L + 1)
    prior = transition_prior.layer_probabilities(lambda_rg, lambda_sw, mi, m_layers)
    log_t = transition_prior.log_transition_matrix(mi, prior, dtype=torch.float64)
    log_init = transition_prior.log_init_prior(U)

    for trial in range(6):
        valid_np = rng.random((L + 1, U)) > 0.25
        drag_np = rng.random((L, U)) > 0.25
        valid = torch.as_tensor(valid_np)
        drag_valid = torch.as_tensor(drag_np)

        log_sh = float(log_s_h(valid, drag_valid, log_t, log_init).item())
        log_by_k = log_s_h_by_release(
            valid, drag_valid, log_t, log_init, mode_index=mi,
        )
        finite = [v for v in log_by_k if math.isfinite(v)]
        if not math.isfinite(log_sh):
            assert not finite, f"trial {trial}: expected empty spectrum"
            continue
        log_sum = float(np.logaddexp.reduce(np.asarray(finite)))
        assert abs(log_sum - log_sh) < 1e-8, f"trial {trial}: {log_sum} vs {log_sh}"

        # Brute-force prior mass by release count.
        masses: dict[int, float] = {}

        def _rec(layer: int, mode: int, log_p: float, n_rel: int) -> None:
            if layer == L:
                masses[n_rel] = masses.get(n_rel, 0.0) + math.exp(log_p)
                return
            # At layer, after arriving via drag into `layer`? Enumeration:
            # path is modes[0..L]; release at interior layers 1..L-1 before drag.
            # We call _rec with current layer index after arriving.
            if layer == 0:
                # drag 0->1 forced stay
                if valid_np[0, mode] and valid_np[1, mode] and drag_np[0, mode]:
                    _rec(1, mode, log_p, n_rel)
                return
            # release then drag layer -> layer+1
            for v in range(U):
                lp = float(log_t[mode, v].item())
                if not math.isfinite(lp):
                    continue
                if not valid_np[layer, v]:
                    continue
                n2 = n_rel if v == mode else n_rel + 1
                if not (valid_np[layer + 1, v] and drag_np[layer, v]):
                    continue
                _rec(layer + 1, v, log_p + lp, n2)

        for m0 in range(U):
            if valid_np[0, m0]:
                _rec(0, m0, log_init, 0)

        for k, mass in masses.items():
            assert k < len(log_by_k)
            assert abs(math.exp(log_by_k[k]) - mass) < 1e-8, (
                f"trial {trial} k={k}: {math.exp(log_by_k[k])} vs {mass}"
            )
        for k, log_v in enumerate(log_by_k):
            if k not in masses:
                assert not math.isfinite(log_v)

        res = hgdp_verify(
            valid, drag_valid, mi, _default_action_matrix_fn(mi),
            mu_rg=1.0, mu_sw=1.0, t_h=0.5,
            lambda_rg=lambda_rg, lambda_sw=lambda_sw,
        )
        if res.hard_pass:
            assert res.log_s_h_by_k is not None
            assert abs(res.log_s_h_by_k[0] - log_by_k[0]) < 1e-8 or (
                not math.isfinite(res.log_s_h_by_k[0]) and not math.isfinite(log_by_k[0])
            )
    print("PASS  test_log_s_h_by_release_matches_total_and_bruteforce")


def test_hgdp_path_width_matches_bruteforce():
    """log_n_paths_by_k must match brute-force enumeration of N_rg+N_sw."""
    rng = np.random.default_rng(19)
    K, B, L = 2, 2, 3
    U = K * B
    mi = ModeIndex(num_grasps=K, num_families=B)

    for trial in range(8):
        valid_np = rng.random((L + 1, U)) > 0.2
        drag_np = rng.random((L, U)) > 0.2
        valid = torch.as_tensor(valid_np)
        drag_valid = torch.as_tensor(drag_np)

        # Brute-force histogram over release counts (mu_rg=mu_sw=1 => C=N_rg+N_sw).
        hist: dict[int, int] = {}
        for m0 in range(U):
            if not (valid_np[0, m0] and valid_np[1, m0] and drag_np[0, m0]):
                continue
            costs: list[float] = []
            _enumerate_from(1, m0, 0.0, valid_np, drag_np, mi, 1.0, 1.0, L + 1, U, costs)
            for c in costs:
                k = int(round(c))
                hist[k] = hist.get(k, 0) + 1

        log_n_by_k, log_n_total = path_log_counts_by_release(valid, drag_valid)
        if not hist:
            assert not math.isfinite(log_n_total), f"trial {trial}: expected empty"
            continue

        total = sum(hist.values())
        assert abs(log_n_total - math.log(total)) < 1e-8, f"trial {trial}: total"
        for k, n in hist.items():
            assert k < len(log_n_by_k), f"trial {trial}: k={k} out of range"
            assert abs(log_n_by_k[k] - math.log(n)) < 1e-8, (
                f"trial {trial}: k={k} got {log_n_by_k[k]} vs log({n})"
            )
        for k, log_n in enumerate(log_n_by_k):
            if k not in hist:
                assert not math.isfinite(log_n), f"trial {trial}: unexpected mass at k={k}"

        res = hgdp_verify(
            valid, drag_valid, mi, _default_action_matrix_fn(mi),
            mu_rg=1.0, mu_sw=1.0, t_h=1.0,
        )
        if res.hard_pass:
            assert res.log_n_paths_by_k is not None
            assert abs(res.log_n_paths_total - log_n_total) < 1e-8
    print("PASS  test_hgdp_path_width_matches_bruteforce")


def test_hgdp_anatomy_start_unreachable():
    L, U = 3, 4
    valid = torch.ones(L + 1, U, dtype=torch.bool)
    valid[0] = False
    drag = torch.ones(L, U, dtype=torch.bool)
    anat = hgdp_failure_anatomy(valid, drag)
    mi = ModeIndex(2, 2)
    res = hgdp_verify(valid, drag, mi, _default_action_matrix_fn(mi), 1.0, 0.5, 1.0)
    assert anat.cut_kind == "start_unreachable"
    assert anat.first_cut_layer == 0
    assert anat.hard_pass is False
    assert anat.hard_pass == res.hard_pass
    print("PASS  test_hgdp_anatomy_start_unreachable")


def test_hgdp_anatomy_empty_waypoint():
    L, U = 4, 4
    valid = torch.ones(L + 1, U, dtype=torch.bool)
    valid[2] = False
    drag = torch.ones(L, U, dtype=torch.bool)
    anat = hgdp_failure_anatomy(valid, drag)
    mi = ModeIndex(2, 2)
    res = hgdp_verify(valid, drag, mi, _default_action_matrix_fn(mi), 1.0, 0.5, 1.0)
    assert anat.cut_kind == "empty_valid_at_layer"
    assert anat.first_cut_layer == 2
    assert anat.hard_pass is False
    assert anat.hard_pass == res.hard_pass
    print("PASS  test_hgdp_anatomy_empty_waypoint")


def test_hgdp_anatomy_drag_cut():
    L, U = 3, 4
    valid = torch.ones(L + 1, U, dtype=torch.bool)
    drag = torch.ones(L, U, dtype=torch.bool)
    drag[0] = False
    anat = hgdp_failure_anatomy(valid, drag)
    mi = ModeIndex(2, 2)
    res = hgdp_verify(valid, drag, mi, _default_action_matrix_fn(mi), 1.0, 0.5, 1.0)
    assert anat.cut_kind == "no_drag_from_any_reachable"
    assert anat.first_cut_layer == 1
    assert anat.hard_pass is False
    assert anat.hard_pass == res.hard_pass
    print("PASS  test_hgdp_anatomy_drag_cut")


def test_hgdp_anatomy_release_rescue_hard_pass():
    """Stay would fail drag out of layer 1, but release to another mode rescues."""
    L, U = 2, 4  # waypoints 0,1,2
    valid = torch.ones(L + 1, U, dtype=torch.bool)
    drag = torch.zeros(L, U, dtype=torch.bool)
    drag[0, 0] = True
    drag[1, 1] = True
    valid[1] = False
    valid[1, 0] = True
    valid[1, 1] = True
    anat = hgdp_failure_anatomy(valid, drag)
    mi = ModeIndex(2, 2)
    res = hgdp_verify(valid, drag, mi, _default_action_matrix_fn(mi), 1.0, 0.5, 1.0)
    assert res.hard_pass is True
    assert anat.hard_pass is True
    assert anat.cut_kind == "hard_pass"
    assert anat.first_cut_layer is None
    print("PASS  test_hgdp_anatomy_release_rescue_hard_pass")


def test_hgdp_anatomy_hard_pass_matches_verify():
    L, U = 3, 4
    valid = torch.ones(L + 1, U, dtype=torch.bool)
    drag = torch.ones(L, U, dtype=torch.bool)
    anat = hgdp_failure_anatomy(valid, drag)
    mi = ModeIndex(2, 2)
    res = hgdp_verify(valid, drag, mi, _default_action_matrix_fn(mi), 1.0, 0.5, 1.0)
    assert anat.hard_pass is True
    assert anat.hard_pass == res.hard_pass
    assert anat.cut_kind == "hard_pass"
    assert anat.reach_gap == 0
    print("PASS  test_hgdp_anatomy_hard_pass_matches_verify")


def test_hgdp_anatomy_matches_verify_random():
    rng = np.random.default_rng(23)
    mi = ModeIndex(2, 2)
    A_fn = _default_action_matrix_fn(mi)
    for trial in range(20):
        L = int(rng.integers(2, 5))
        U = 4
        valid = torch.as_tensor(rng.random((L + 1, U)) > 0.3)
        drag = torch.as_tensor(rng.random((L, U)) > 0.3)
        anat = hgdp_failure_anatomy(valid, drag)
        res = hgdp_verify(valid, drag, mi, A_fn, 1.0, 0.5, 1.0)
        assert anat.hard_pass == res.hard_pass, (
            f"trial {trial}: anatomy hard_pass={anat.hard_pass} "
            f"verify={res.hard_pass} cut={anat.cut_kind}"
        )
    print("PASS  test_hgdp_anatomy_matches_verify_random")


def test_cut_window_free_mask_respects_endpoints():
    L, n_ctrl, degree = 8, 10, 3
    s_values = np.linspace(0.0, 1.0, L + 1)
    from experiment.protocol_v2.hgdp_diagnostics import HgdpFailureAnatomy
    anat = HgdpFailureAnatomy(
        hard_pass=False, l_max_fwd=2, first_cut_layer=3, reach_gap=5,
        cut_kind="empty_valid_at_layer", n_waypoints=L + 1, n_modes=4,
        n_valid_modes_by_layer=tuple([4] * (L + 1)),
        n_reachable_modes_by_layer=tuple([4, 4, 4] + [0] * (L - 2)),
        n_drag_valid_by_layer=tuple([4] * L),
        n_drag_fail_despite_valid_endpoints_by_layer=tuple([0] * L),
        m_reach=12, pose_infeasible_layers=(3,),
    )
    mask = free_mask_for_cut(anat, s_values, n_ctrl=n_ctrl, degree=degree, window=1)
    assert mask.shape == (n_ctrl,)
    assert not bool(mask[0])
    assert not bool(mask[-1])
    assert bool(mask.any())
    print("PASS  test_cut_window_free_mask_respects_endpoints")


def test_broken_regions_release_rescue_not_marked_broken():
    """IK-switch / regrasp rescue must not create a broken drag segment."""
    L, U = 2, 4
    valid = torch.ones(L + 1, U, dtype=torch.bool)
    drag = torch.zeros(L, U, dtype=torch.bool)
    drag[0, 0] = True
    drag[1, 1] = True
    valid[1] = False
    valid[1, 0] = True
    valid[1, 1] = True
    report = hgdp_broken_regions(valid, drag)
    mi = ModeIndex(2, 2)
    res = hgdp_verify(valid, drag, mi, _default_action_matrix_fn(mi), 1.0, 0.5, 1.0)
    assert res.hard_pass is True
    assert report.hard_pass is True
    assert report.broken_waypoints == ()
    assert report.broken_segments == ()
    assert report.regions == ()
    print("PASS  test_broken_regions_release_rescue_not_marked_broken")


def test_broken_regions_multiple_disjoint_and_union_mask():
    L, U = 6, 4
    valid = torch.ones(L + 1, U, dtype=torch.bool)
    drag = torch.ones(L, U, dtype=torch.bool)
    # Disjoint empty waypoints; adjacent segments become broken too, but the
    # two maximal regions remain separated when the gap is wide enough.
    valid[1] = False
    valid[5] = False
    report = hgdp_broken_regions(valid, drag)
    assert report.broken_waypoints == (1, 5)
    assert len(report.regions) == 2
    assert report.regions[0].waypoint_hi < report.regions[1].waypoint_lo
    s_values = np.linspace(0.0, 1.0, L + 1)
    mask, rep2, meta = free_mask_for_broken_regions(
        valid, drag, s_values, n_ctrl=10, degree=3, window=0,
    )
    assert rep2.n_waypoints == L + 1
    assert meta["n_regions"] == 2
    assert not bool(mask[0]) and not bool(mask[-1])
    assert bool(mask.any())
    # Union should free more than the first region alone.
    from experiment.protocol_v2.cut_window import control_support_for_waypoints
    r0 = report.regions[0]
    single = control_support_for_waypoints(
        s_values,
        list(range(r0.waypoint_lo, r0.waypoint_hi + 1)),
        n_ctrl=10,
        degree=3,
    )
    assert int(mask.sum()) > int(single.sum())
    print("PASS  test_broken_regions_multiple_disjoint_and_union_mask")


def test_broken_regions_hard_pass_matches_verify_random():
    rng = np.random.default_rng(41)
    mi = ModeIndex(2, 2)
    A_fn = _default_action_matrix_fn(mi)
    for trial in range(30):
        L = int(rng.integers(2, 6))
        valid = torch.as_tensor(rng.random((L + 1, 4)) > 0.35)
        drag = torch.as_tensor(rng.random((L, 4)) > 0.35)
        report = hgdp_broken_regions(valid, drag)
        res = hgdp_verify(valid, drag, mi, A_fn, 1.0, 0.5, 1.0)
        assert report.hard_pass == res.hard_pass, (
            f"trial {trial}: regions_hard_pass={report.hard_pass} "
            f"verify={res.hard_pass} wp={report.broken_waypoints} "
            f"seg={report.broken_segments}"
        )
    print("PASS  test_broken_regions_hard_pass_matches_verify_random")


def test_fixed_endpoint_unrepairable_mask():
    # Two waypoints: empty start also breaks the only segment, so both ends
    # are involved and no movable control remains.
    L, U = 1, 4
    valid = torch.ones(L + 1, U, dtype=torch.bool)
    valid[0] = False
    drag = torch.ones(L, U, dtype=torch.bool)
    s_values = np.linspace(0.0, 1.0, L + 1)
    try:
        free_mask_for_broken_regions(
            valid, drag, s_values, n_ctrl=8, degree=3, window=0,
            raise_on_fixed_endpoint=True,
        )
        raise AssertionError("expected FixedEndpointUnrepairable")
    except FixedEndpointUnrepairable:
        pass
    mask, _rep, meta = free_mask_for_broken_regions(
        valid, drag, s_values, n_ctrl=8, degree=3, window=0,
        raise_on_fixed_endpoint=False,
    )
    assert meta["failure_type"] == "fixed_endpoint_unrepairable"
    assert not bool(mask.any())
    print("PASS  test_fixed_endpoint_unrepairable_mask")


def test_region_signature_rebase_ordering():
    worse = {
        "n_broken_segments": 2,
        "n_broken_waypoints": 1,
        "total_valid_support": 10,
        "total_drag_support": 4,
    }
    better_seg = dict(worse, n_broken_segments=1)
    better_wp = dict(better_seg, n_broken_waypoints=0)
    better_support = dict(better_wp, total_valid_support=12)
    assert region_signature_strictly_improves(better_seg, worse)
    assert region_signature_strictly_improves(better_wp, better_seg)
    assert region_signature_strictly_improves(better_support, better_wp)
    assert region_signature_strictly_improves(
        better_support, better_support, new_j_pr=1.0, old_j_pr=2.0,
    )
    assert not region_signature_strictly_improves(worse, better_seg)
    print("PASS  test_region_signature_rebase_ordering")


# ---------------------------------------------------------------------------
# Sec. 1 / plan §5: selection empty-set + typed failure
# ---------------------------------------------------------------------------

def test_selection_empty_omega_typed_failure():
    result = select(
        "feasible_preserve", hard_passed=[], initial=None,
        initial_hard_pass=True, b_pre=0.1,
    )
    assert not result.ok
    assert result.failure_reason == "empty_omega"
    print("PASS  test_selection_empty_omega_typed_failure")


def test_selection_preserve_feasible_prefers_smallest_improving_dev():
    """FP: among proposals that improve J, pick the smallest Dev; if none
    improve, keep tau0 (plain Dev-first would always keep tau0)."""
    initial = Candidate("tau0", j_shgdp=2.0, dev=0.0, hard_pass=True, is_initial=True)
    far_better = Candidate("far", j_shgdp=0.5, dev=10.0, hard_pass=True)
    near_better = Candidate("near", j_shgdp=1.5, dev=0.05, hard_pass=True)
    worse = Candidate("worse", j_shgdp=2.5, dev=0.01, hard_pass=True)
    omega = build_omega([far_better, near_better, worse], initial)

    res = select_preserve_feasible(omega)
    assert res.ok
    assert res.selected.candidate_id == "near", (
        "among improving proposals, smaller Dev must win even with a worse J"
    )

    no_improve = build_omega([worse], initial)
    res0 = select_preserve_feasible(no_improve)
    assert res0.ok and res0.selected.candidate_id == "tau0"
    print("PASS  test_selection_preserve_feasible_prefers_smallest_improving_dev")


def test_selection_infeasible_preserve_prioritizes_deviation():
    a = Candidate("a", j_shgdp=0.9, dev=1.0, hard_pass=True)
    b = Candidate("b", j_shgdp=0.1, dev=2.0, hard_pass=True)
    omega = build_omega([a, b], initial=None)
    res = select_preserve_infeasible(omega)
    assert res.ok and res.selected.candidate_id == "a", "lower Dev must win even with a worse J_shgdp"
    print("PASS  test_selection_infeasible_preserve_prioritizes_deviation")


def test_selection_connectivity_prioritizes_quality_without_budget():
    a = Candidate("a", j_shgdp=0.9, dev=1.0, hard_pass=True)
    b = Candidate("b", j_shgdp=0.1, dev=20.0, hard_pass=True)
    omega = build_omega([a, b], initial=None)
    res = select_connectivity(omega)
    assert res.ok and res.selected.candidate_id == "b", "lower J_shgdp must win regardless of Dev"
    print("PASS  test_selection_connectivity_prioritizes_quality_without_budget")


def test_selection_connectivity_empty_set_fails_typed():
    res = select_connectivity([])
    assert not res.ok
    assert res.failure_reason == "no_hard_valid_proposal"
    print("PASS  test_selection_connectivity_empty_set_fails_typed")


# ---------------------------------------------------------------------------
# BO objectives
# ---------------------------------------------------------------------------

def test_bo_objective_feasible_penalizes_failures():
    good = [TaskOutcome(f"t{i}", True, j_shgdp=0.1 * i, dev=0.1 * i) for i in range(5)]
    with_failure = good[:-1] + [TaskOutcome("t_fail", True, j_shgdp=float("inf"), dev=0.0)]
    q_good = bo_objective_feasible(good, eps_t=0.1)
    q_fail = bo_objective_feasible(with_failure, eps_t=0.1)
    assert q_fail > q_good, "a hard-fail task must worsen the mean Q_c"
    print("PASS  test_bo_objective_feasible_penalizes_failures")


def test_bo_objective_infeasible_dominant_recovery_term():
    n_cal = 20
    high_recovery = [TaskOutcome(f"t{i}", i < 18, j_shgdp=1.0, dev=1.0) for i in range(n_cal)]
    low_recovery = [TaskOutcome(f"t{i}", i < 5, j_shgdp=0.01, dev=0.01) for i in range(n_cal)]
    l_high = bo_objective_infeasible(high_recovery, eps_t=0.1)
    l_low = bo_objective_infeasible(low_recovery, eps_t=0.1)
    assert l_high < l_low, "much higher recovery rate must dominate even with worse conditional quality"
    print("PASS  test_bo_objective_infeasible_dominant_recovery_term")


def test_bo_objective_infeasible_no_recovery_fallback():
    n_cal = 10
    none_recovered = [TaskOutcome(f"t{i}", False, j_shgdp=float("inf"), dev=float("inf")) for i in range(n_cal)]
    val = bo_objective_infeasible(none_recovered, eps_t=0.1)
    eps_r = 0.5 / n_cal
    expected = 1.0 + eps_r * 1.0  # R_K=0 -> (1-0) + eps_r * 1 (fallback conditional term)
    assert abs(val - expected) < 1e-9
    print("PASS  test_bo_objective_infeasible_no_recovery_fallback")


def test_bo_objective_rejects_eps_r_too_large():
    n_cal = 4
    outcomes = [TaskOutcome(f"t{i}", True, j_shgdp=0.1, dev=0.1) for i in range(n_cal)]
    raised = False
    try:
        bo_objective_infeasible(outcomes, eps_t=0.1, eps_r=1.0 / n_cal)
    except ValueError:
        raised = True
    assert raised
    print("PASS  test_bo_objective_rejects_eps_r_too_large")


def test_bo_case_eps_defaults_shared():
    """All four cases share the same soft lex tie-break eps_t default."""
    assert abs(default_eps_t("feasible_preserve") - 0.1) < 1e-12
    assert abs(default_eps_t("feasible_connectivity") - 0.1) < 1e-12
    assert abs(default_eps_t("infeasible_preserve") - 0.1) < 1e-12
    assert abs(default_eps_t("infeasible_connectivity") - 0.1) < 1e-12
    print("PASS  test_bo_case_eps_defaults_shared")


def test_bo_fp_improve_rate_dominates_keeping_tau0():
    """FP: a trial that improves more tasks must beat one that keeps tau0
    even when the non-improving trial has tiny Dev on selected=tau0."""
    improved = [
        TaskOutcome("a", True, j_shgdp=0.5, dev=0.2, selected_is_initial=False),
        TaskOutcome("b", True, j_shgdp=0.6, dev=0.3, selected_is_initial=False),
        TaskOutcome("c", True, j_shgdp=0.7, dev=0.4, selected_is_initial=False),
        TaskOutcome("d", True, j_shgdp=0.8, dev=0.5, selected_is_initial=False),
    ]
    mostly_tau0 = [
        TaskOutcome("a", True, j_shgdp=1.0, dev=0.0, selected_is_initial=True),
        TaskOutcome("b", True, j_shgdp=1.0, dev=0.0, selected_is_initial=True),
        TaskOutcome("c", True, j_shgdp=1.0, dev=0.0, selected_is_initial=True),
        TaskOutcome("d", True, j_shgdp=0.5, dev=0.01, selected_is_initial=False),
    ]
    l_imp = bo_objective("feasible_preserve", improved)
    l_tau0 = bo_objective("feasible_preserve", mostly_tau0)
    assert l_imp < l_tau0, "higher improve rate must dominate FP BO loss"
    print("PASS  test_bo_fp_improve_rate_dominates_keeping_tau0")


def test_bo_fp_d_first_among_improved():
    """Among equal improve rates, smaller Dev must win under FP's D-first Q_c
    (fixed-scale comparison; per-trial min-max would erase absolute Dev)."""
    scales = FixedScales(j_scale=1.0, dev_scale=1.0)
    low_dev = [
        TaskOutcome("a", True, j_shgdp=2.0, dev=0.01, selected_is_initial=False),
        TaskOutcome("b", True, j_shgdp=2.0, dev=0.02, selected_is_initial=False),
    ]
    high_dev = [
        TaskOutcome("a", True, j_shgdp=0.1, dev=1.0, selected_is_initial=False),
        TaskOutcome("b", True, j_shgdp=0.1, dev=2.0, selected_is_initial=False),
    ]
    assert bo_objective_fixed_scale("feasible_preserve", low_dev, scales) < bo_objective_fixed_scale(
        "feasible_preserve", high_dev, scales,
    )
    print("PASS  test_bo_fp_d_first_among_improved")


def test_bo_ip_vs_ic_conditional_quality_priority():
    # mean(J + e D) vs mean(D + e J) differ when mean(J_tilde) != mean(D_tilde).
    asymmetric = [
        TaskOutcome("a", True, j_shgdp=0.0, dev=0.0),
        TaskOutcome("b", True, j_shgdp=0.0, dev=1.0),
        TaskOutcome("c", True, j_shgdp=1.0, dev=1.0),
    ]
    import numpy as np
    from experiment.protocol_v2.bo_objectives import q_c_d_first, q_c_j_first

    j = np.array([o.j_shgdp for o in asymmetric])
    d = np.array([o.dev for o in asymmetric])
    mj = float(np.mean(q_c_j_first(j, d, 0.1)))
    md = float(np.mean(q_c_d_first(j, d, 0.1)))
    assert abs(mj - md) > 1e-12, "J-first and D-first means must differ on this set"

    j_first = bo_objective_infeasible_connectivity(asymmetric, eps_t=0.1, eps_r=0.01)
    d_first = bo_objective_infeasible_preserve(asymmetric, eps_t=0.1, eps_r=0.01)
    assert abs(j_first - 0.01 * mj) < 1e-9
    assert abs(d_first - 0.01 * md) < 1e-9
    assert j_first != d_first
    print("PASS  test_bo_ip_vs_ic_conditional_quality_priority")


def test_bo_dispatch_matches_case_helpers():
    # FP outcomes must mark selected_is_initial=False so they enter the
    # improve-rate branch rather than the empty-improved fallback.
    outcomes = [
        TaskOutcome(f"t{i}", True, j_shgdp=0.1 * (i + 1), dev=0.05 * (i + 1), selected_is_initial=False)
        for i in range(4)
    ]
    assert abs(
        bo_objective("feasible_preserve", outcomes)
        - bo_objective("feasible_preserve", outcomes, eps_t=0.1)
    ) < 1e-12
    assert abs(
        bo_objective("feasible_connectivity", outcomes)
        - bo_objective("feasible_connectivity", outcomes, eps_t=0.1)
    ) < 1e-12
    inf_out = [TaskOutcome(f"t{i}", i < 3, j_shgdp=0.2, dev=0.3) for i in range(5)]
    assert abs(
        bo_objective("infeasible_preserve", inf_out)
        - bo_objective_infeasible_preserve(inf_out, eps_t=0.1)
    ) < 1e-12
    assert abs(
        bo_objective("infeasible_connectivity", inf_out)
        - bo_objective_infeasible_connectivity(inf_out, eps_t=0.1)
    ) < 1e-12
    print("PASS  test_bo_dispatch_matches_case_helpers")


def test_bo_case_search_spaces_are_distinct():
    from experiment.protocol_v2.bo_v2 import CASE_SEARCH_SPACE

    fp = CASE_SEARCH_SPACE["feasible_preserve"]
    fc = CASE_SEARCH_SPACE["feasible_connectivity"]
    ip = CASE_SEARCH_SPACE["infeasible_preserve"]
    ic = CASE_SEARCH_SPACE["infeasible_connectivity"]
    assert fp["lambda_dev"]["low"] >= 1.0
    assert fc["lambda_dev"]["high"] <= 3.0 + 1e-12
    assert fp["noise_std"]["high"] <= fc["noise_std"]["high"]
    assert ip["lambda_dev"]["high"] >= ic["lambda_dev"]["high"]
    assert fc["noise_std"]["low"] >= 0.02 - 1e-12
    print("PASS  test_bo_case_search_spaces_are_distinct")


def test_mode_cost_matches_neg_log_probability():
    torch.manual_seed(42)
    e = torch.randn(100, dtype=torch.float64) * 3.0
    h_e, t_e = -1.8, 0.36
    c = mode_cost(e, h_e, t_e)
    p = mode_probability(e, h_e, t_e)
    assert torch.all(c >= 0.0), "mode cost must always be nonnegative"
    assert torch.allclose(c, -torch.log(p), atol=1e-9)
    print("PASS  test_mode_cost_matches_neg_log_probability")


def test_compute_bo_fixed_scales_falls_back_to_component_scale_when_all_infeasible():
    """For infeasible_preserve/infeasible_connectivity, EVERY calibration
    task's tau^0 is hard-failing by construction, so
    ``initial_result.j_shgdp`` is +inf for all of them. ``j_scale`` must
    then fall back to the given ``ComponentScales.scale_sdp`` (a real,
    finite magnitude), NOT the degenerate ``1.0`` default -- see
    ``compute_bo_fixed_scales``'s docstring for why the old ``1.0`` fallback
    left J_shgdp effectively un-normalized the moment any task recovered.
    """
    from experiment.protocol_v2.bo_v2 import compute_bo_fixed_scales
    from experiment.protocol_v2.proposal import ComponentScales
    from experiment.protocol_v2.repair_v2 import RepairConfig

    class _FakeInitialResult:
        def __init__(self, j_shgdp: float) -> None:
            self.j_shgdp = j_shgdp

    class _FakeContext:
        def __init__(self, j_shgdp: float) -> None:
            self.initial_result = _FakeInitialResult(j_shgdp)

    all_infeasible = [_FakeContext(float("inf")) for _ in range(5)]
    cfg = RepairConfig(weights=None, b_pre=0.05)  # weights unused by this function
    scales = ComponentScales(scale_sdp=250.0, scale_pos=1.0, scale_btl=1.0, scale_dev=0.05, scale_cmp=1.0)

    bo_scales_with_fallback = compute_bo_fixed_scales(all_infeasible, cfg, component_scales=scales)
    assert abs(bo_scales_with_fallback.j_scale - 250.0) < 1e-9, (
        f"expected fallback to scale_sdp=250.0, got {bo_scales_with_fallback.j_scale}"
    )
    bo_scales_no_fallback_given = compute_bo_fixed_scales(all_infeasible, cfg, component_scales=None)
    assert abs(bo_scales_no_fallback_given.j_scale - 1.0) < 1e-9, (
        "with no component_scales given at all, must still degrade gracefully to 1.0, not crash"
    )

    some_finite = [_FakeContext(200.0), _FakeContext(float("inf")), _FakeContext(220.0)]
    bo_scales_finite = compute_bo_fixed_scales(some_finite, cfg, component_scales=scales)
    assert abs(bo_scales_finite.j_scale - 210.0) < 1e-9, (
        f"with any finite initial j_shgdp present, must use their median (210.0), not the fallback: {bo_scales_finite.j_scale}"
    )
    print("PASS  test_compute_bo_fixed_scales_falls_back_to_component_scale_when_all_infeasible")


def test_fixed_scale_normalization_does_not_move_with_batch_composition():
    """The whole point of fixed-scale normalization (plan Sec. 4) is that
    the SAME (J_shgdp, Dev) pair maps to the SAME Q_c regardless of what
    else is in the batch -- unlike the old per-trial min-max, which moves
    every value's normalized score whenever the batch's min/max changes.
    """
    scales = FixedScales(j_scale=100.0, dev_scale=0.5)
    j = np.array([50.0, 200.0])
    d = np.array([0.1, 0.4])
    q_small_batch = q_c_j_first_fixed(j[:1], d[:1], eps_t=0.2, scales=scales)
    q_full_batch = q_c_j_first_fixed(j, d, eps_t=0.2, scales=scales)
    assert abs(float(q_small_batch[0]) - float(q_full_batch[0])) < 1e-12, (
        "fixed-scale Q_c for the SAME task must not depend on which other tasks are in the batch"
    )
    print("PASS  test_fixed_scale_normalization_does_not_move_with_batch_composition")


def test_fixed_scale_infeasible_maps_to_worst_q_sentinel():
    scales = FixedScales(j_scale=10.0, dev_scale=1.0)
    j = np.array([5.0, float("inf")])
    d = np.array([0.5, float("inf")])
    q = q_c_j_first_fixed(j, d, eps_t=0.1, scales=scales, worst_q=7.0)
    assert abs(float(q[0]) - (0.5 / 7.0)) < 1e-9
    # Non-finite components map to bounded worst score 1.
    assert abs(float(q[1]) - 1.0) < 1e-12
    print("PASS  test_fixed_scale_infeasible_maps_to_worst_q_sentinel")


def test_bo_objective_fixed_scale_dispatch_matches_helpers():
    scales = FixedScales(j_scale=20.0, dev_scale=2.0)
    outcomes = [
        TaskOutcome("a", True, j_shgdp=10.0, dev=1.0, selected_is_initial=False),
        TaskOutcome("b", True, j_shgdp=30.0, dev=4.0, selected_is_initial=False),
        TaskOutcome("c", True, j_shgdp=15.0, dev=0.5, selected_is_initial=False),
    ]
    l_fp = bo_objective_fixed_scale("feasible_preserve", outcomes, scales)
    l_fc = bo_objective_fixed_scale("feasible_connectivity", outcomes, scales)
    assert l_fp != l_fc, "FP (improve+D-first) and FC (J-first) must differ on a Dev-varying batch"

    inf_outcomes = [
        TaskOutcome(f"t{i}", i < 3, j_shgdp=0.5 if i < 3 else float("inf"), dev=0.2 if i < 3 else float("inf"))
        for i in range(5)
    ]
    l_ip = bo_objective_fixed_scale("infeasible_preserve", inf_outcomes, scales, eps_t=0.1, eps_r=0.01)
    l_ic = bo_objective_fixed_scale("infeasible_connectivity", inf_outcomes, scales, eps_t=0.1, eps_r=0.01)
    r_k = 3.0 / 5.0
    assert abs(l_ip - (1.0 - r_k)) < 0.05
    assert abs(l_ic - (1.0 - r_k)) < 0.05
    print("PASS  test_bo_objective_fixed_scale_dispatch_matches_helpers")


def test_bo_objective_fixed_scale_no_recovery_uses_worst_q():
    scales = FixedScales(j_scale=5.0, dev_scale=1.0)
    none_recovered = [TaskOutcome(f"t{i}", False, j_shgdp=float("inf"), dev=float("inf")) for i in range(4)]
    val = bo_objective_fixed_scale("infeasible_preserve", none_recovered, scales, eps_t=0.1, eps_r=0.01)
    assert abs(val - (1.0 + 0.01)) < 1e-9, f"expected (1-R_K=0) + eps_r*bounded_worst(1.0), got {val}"
    print("PASS  test_bo_objective_fixed_scale_no_recovery_uses_worst_q")


def test_fixed_scale_rate_priority_survives_unbounded_raw_quality():
    """One extra recovery must win even when its raw J/Dev are enormous."""
    scales = FixedScales(j_scale=1.0, dev_scale=1.0)
    more_recovery = [
        TaskOutcome(f"m{i}", i < 3, j_shgdp=1e30, dev=1e30)
        for i in range(4)
    ]
    less_recovery = [
        TaskOutcome(f"l{i}", i < 2, j_shgdp=0.0, dev=0.0)
        for i in range(4)
    ]
    assert bo_objective_fixed_scale("infeasible_preserve", more_recovery, scales) < (
        bo_objective_fixed_scale("infeasible_preserve", less_recovery, scales)
    )
    print("PASS  test_fixed_scale_rate_priority_survives_unbounded_raw_quality")


def _naive_two_stage_softdp_prior(
    c_bar: np.ndarray, mode_index: ModeIndex, lambda_rg: float, lambda_sw: float, t_s: float,
) -> float:
    """Independent, unvectorized reference for the prior-weighted SoftDP
    recursion (``paper/new_method.md`` Sec. 7.1), used as a cross-check for
    ``softdp.two_stage_softdp_fast``. Plain Python loops, no broadcasting;
    tractable only for tiny ``U``/``L``."""
    L_plus_1, U = c_bar.shape
    m_layers = transition_prior.num_release_layers(L_plus_1)
    prior = transition_prior.layer_probabilities(lambda_rg, lambda_sw, mode_index, m_layers)
    log_t = transition_prior.log_transition_matrix(mode_index, prior, dtype=torch.float64).numpy()

    def _logsumexp_list(xs: list[float]) -> float:
        m = max(xs)
        return m + math.log(sum(math.exp(x - m) for x in xs))

    F = [c_bar[0, u] + t_s * math.log(float(U)) for u in range(U)]
    F = [F[u] + c_bar[1, u] for u in range(U)]  # F_1

    for l in range(1, L_plus_1 - 1):
        R = []
        for v in range(U):
            terms = []
            for u in range(U):
                lt = float(log_t[u, v])
                if not math.isfinite(lt):
                    continue
                extra = 0.0 if u == v else c_bar[l, v]
                terms.append(lt - (F[u] + extra) / t_s)
            R.append(-t_s * _logsumexp_list(terms))
        F = [R[w] + c_bar[l + 1, w] for w in range(U)]

    return -t_s * _logsumexp_list([-F[u] / t_s for u in range(U)])


def test_softdp_fast_prior_matches_naive_reference():
    """Structured prior-weighted SoftDP must match an independent naive
    per-layer reference (``paper/new_method.md`` Sec. 7). The dense
    ``two_stage_softdp`` (cost-based, ``action_matrix``/``mu_rg``/``mu_sw``)
    is intentionally NOT compared here: it remains a separate legacy
    fallback (used only when no ``ModeIndex`` is available) and no longer
    shares a formula with the prior-weighted fast path."""
    configs = [
        (2, 2, 4, 0.5, 0.5, 0.5),
        (3, 8, 5, 0.7, 0.3, 0.7),
        (1, 8, 4, 0.5, 0.5, 0.5),  # no regrasp
        (5, 1, 4, 0.5, 0.5, 0.5),  # no IK-switch
        (1, 1, 3, 0.5, 0.5, 0.5),  # stay-only
        (57, 8, 6, 0.5, 0.3, 0.7),  # production-scale U=456, short L
    ]
    for K, B, L, t_s, lambda_rg, lambda_sw in configs:
        mi = ModeIndex(num_grasps=K, num_families=B)
        U = mi.num_modes
        rng = np.random.default_rng(K * 1000 + B * 10 + L)
        c = rng.uniform(0.0, 2.0, size=(L + 1, U)).astype(np.float64)
        c_bar_np = c / float(L + 1)
        c_bar_t = torch.as_tensor(c_bar_np, dtype=torch.float64)

        j_fast, _ = two_stage_softdp_fast(c_bar_t, mi, lambda_rg, lambda_sw, t_s)
        j_naive = _naive_two_stage_softdp_prior(c_bar_np, mi, lambda_rg, lambda_sw, t_s)

        assert abs(float(j_fast.item()) - j_naive) < 1e-8, (
            f"fast vs naive-prior mismatch for K={K},B={B},L={L}: "
            f"{float(j_fast)} vs {j_naive}"
        )
    print("PASS  test_softdp_fast_prior_matches_naive_reference")


def test_softdp_fast_prior_all_valid_zero_cost_gives_zero():
    """All-valid, zero local cost must give ``J_esdp = 0`` for ANY ``L``/
    ``U`` (``new_method.md`` Sec. 10.1), mirroring the HG-DP invariant."""
    for K, B, L in [(2, 2, 3), (3, 8, 5), (1, 8, 4), (5, 1, 2), (1, 1, 6)]:
        mi = ModeIndex(num_grasps=K, num_families=B)
        U = mi.num_modes
        c_bar = torch.zeros(L + 1, U, dtype=torch.float64)
        j, _ = two_stage_softdp_fast(c_bar, mi, 0.5, 0.5, 0.5)
        assert abs(float(j.item())) < 1e-8, f"K={K},B={B},L={L}: J_esdp={float(j.item())}"
    print("PASS  test_softdp_fast_prior_all_valid_zero_cost_gives_zero")


def test_softdp_hard_masked_open_masks_match_unmasked():
    """Fully-open / absent masks must match production ``two_stage_softdp_fast``."""
    mi = ModeIndex(num_grasps=3, num_families=4)
    U = mi.num_modes
    L = 5
    rng = np.random.default_rng(11)
    c_bar = torch.as_tensor(rng.uniform(0.0, 1.5, size=(L + 1, U)), dtype=torch.float64)
    j0, _ = two_stage_softdp_fast(c_bar, mi, 0.5, 0.5, 0.4)
    j1, _ = two_stage_softdp_fast_hard_masked(c_bar, mi, 0.5, 0.5, 0.4)
    valid = torch.ones(L + 1, U, dtype=torch.bool)
    drag = torch.ones(L, U, dtype=torch.bool)
    j2, _ = two_stage_softdp_fast_hard_masked(
        c_bar, mi, 0.5, 0.5, 0.4, valid=valid, drag_valid=drag,
    )
    j3, _ = two_stage_softdp_fast_hard_masked(
        c_bar, mi, 0.5, 0.5, 0.4, valid=valid, drag_valid=drag, edge_fail_only=True,
    )
    for name, j in (("none", j1), ("open_full", j2), ("open_edge", j3)):
        assert abs(float(j.item()) - float(j0.item())) < 1e-10, (
            f"{name}: {float(j.item())} vs {float(j0.item())}"
        )
    print("PASS  test_softdp_hard_masked_open_masks_match_unmasked")


def test_softdp_hard_masked_zero_cost_matches_hgdp_partition():
    """Zero local costs + full hard masks must recover ``J = -t log S_h``."""
    t = 0.5
    for seed, K, B, L in [(0, 2, 2, 4), (1, 3, 4, 5), (2, 2, 3, 3)]:
        mi = ModeIndex(num_grasps=K, num_families=B)
        U = mi.num_modes
        rng = np.random.default_rng(seed)
        valid = torch.as_tensor(rng.random((L + 1, U)) > 0.25)
        drag = torch.as_tensor(rng.random((L, U)) > 0.35)
        # Keep at least one full path so both scores are finite.
        path = [int(rng.integers(0, U))]
        valid[0, path[0]] = True
        for l in range(L):
            u = path[-1]
            drag[l, u] = True
            valid[l + 1, u] = True
            path.append(u)
        c_bar = torch.zeros(L + 1, U, dtype=torch.float64)
        j_soft, _ = two_stage_softdp_fast_hard_masked(
            c_bar, mi, 0.5, 0.5, t, valid=valid, drag_valid=drag,
        )
        log_t = transition_prior.log_transition_matrix(
            mi, transition_prior.layer_probabilities(0.5, 0.5, mi, transition_prior.num_release_layers(L + 1)),
            dtype=torch.float64,
        )
        log_sh = float(log_s_h(valid, drag, log_t, transition_prior.log_init_prior(U)).item())
        j_hard = -t * log_sh
        assert math.isfinite(float(j_soft.item())) and math.isfinite(j_hard)
        assert abs(float(j_soft.item()) - j_hard) < 1e-7, (
            f"seed={seed}: soft={float(j_soft.item())} hard={j_hard}"
        )
    print("PASS  test_softdp_hard_masked_zero_cost_matches_hgdp_partition")


def test_softdp_edge_fail_only_never_improves_score():
    """Blocking extra failed drag edges must not decrease ``J`` (lower=better)."""
    mi = ModeIndex(num_grasps=2, num_families=4)
    U = mi.num_modes
    L = 4
    rng = np.random.default_rng(42)
    c_bar = torch.as_tensor(rng.uniform(0.0, 2.0, size=(L + 1, U)), dtype=torch.float64)
    valid = torch.as_tensor(rng.random((L + 1, U)) > 0.2)
    drag = torch.as_tensor(rng.random((L, U)) > 0.4)
    j0, _ = two_stage_softdp_fast(c_bar, mi, 0.5, 0.5, 0.5)
    j1, _ = two_stage_softdp_fast_hard_masked(
        c_bar, mi, 0.5, 0.5, 0.5, valid=valid, drag_valid=drag, edge_fail_only=True,
    )
    assert float(j1.item()) + 1e-12 >= float(j0.item()), (
        f"edge mask improved score: {float(j1.item())} < {float(j0.item())}"
    )
    # Masking a known-open graph further should still be >=.
    drag2 = drag.clone()
    drag2[0, 0] = False
    valid[0, 0] = True
    valid[1, 0] = True
    j2, _ = two_stage_softdp_fast_hard_masked(
        c_bar, mi, 0.5, 0.5, 0.5, valid=valid, drag_valid=drag2, edge_fail_only=True,
    )
    assert float(j2.item()) + 1e-12 >= float(j1.item())
    print("PASS  test_softdp_edge_fail_only_never_improves_score")


def test_softdp_fast_prior_gradients_match_finite_difference():
    """Autograd through the prior-weighted structured SoftDP must be finite,
    nonzero, and match a central finite-difference check (replaces the old
    dense-vs-fast gradient parity test, since the two paths now compute
    different formulas by design)."""
    configs = [
        (2, 2, 4, 0.6, 0.5, 0.5),
        (3, 8, 5, 0.5, 0.3, 0.7),
        (1, 4, 3, 0.7, 0.0, 0.9),
        (4, 1, 3, 0.5, 0.9, 0.0),
    ]
    for K, B, L, t_s, lambda_rg, lambda_sw in configs:
        mi = ModeIndex(num_grasps=K, num_families=B)
        U = mi.num_modes
        torch.manual_seed(K * 17 + B)
        c0 = torch.rand(L + 1, U, dtype=torch.float64)

        def loss(c: torch.Tensor) -> torch.Tensor:
            j, _ = two_stage_softdp_fast(
                local_cost_normalized(c, L + 1), mi, lambda_rg, lambda_sw, t_s,
            )
            return j

        c = c0.clone().requires_grad_(True)
        j = loss(c)
        j.backward()
        assert torch.isfinite(c.grad).all()
        assert float(c.grad.abs().sum()) > 0.0

        eps = 1e-6
        numeric = torch.zeros_like(c0)
        for idx in np.ndindex(*c0.shape):
            cp = c0.clone()
            cp[idx] += eps
            lp = float(loss(cp).item())
            cm = c0.clone()
            cm[idx] -= eps
            lm = float(loss(cm).item())
            numeric[idx] = (lp - lm) / (2 * eps)

        max_err = (c.grad - numeric).abs().max().item()
        assert max_err < 1e-4, (
            f"gradient check failed for K={K},B={B},L={L}: max abs err={max_err}"
        )
    print("PASS  test_softdp_fast_prior_gradients_match_finite_difference")


def test_softdp_fast_extreme_costs_remain_finite():
    """Near-degenerate mode costs must not produce NaN/Inf in value or grad."""
    mi = ModeIndex(num_grasps=4, num_families=8)
    U = mi.num_modes
    L = 5
    c = torch.full((L + 1, U), 10.0, dtype=torch.float64)
    # Make one mode extremely cheap everywhere except one interior layer.
    c[:, 0] = 1e-6
    c[2, 0] = 50.0
    c[2, 1] = 1e-6
    c = c.clone().requires_grad_(True)
    j, F_all = two_stage_softdp_fast(
        local_cost_normalized(c, L + 1), mi, 1.0, 0.4, 0.3,
    )
    assert math.isfinite(float(j.item()))
    assert torch.isfinite(F_all).all()
    j.backward()
    assert c.grad is not None and torch.isfinite(c.grad).all()
    assert float(c.grad.abs().sum()) > 0.0
    print("PASS  test_softdp_fast_extreme_costs_remain_finite")


def test_softdp_fast_speed_benchmark_print():
    """Non-asserting timing print for U=456, L≈150 (production-ish)."""
    import time

    mi = ModeIndex(num_grasps=57, num_families=8)
    U = mi.num_modes
    L = 150
    torch.manual_seed(0)
    c0 = torch.rand(L + 1, U, dtype=torch.float64)
    A = action_matrix(mi, 1.0, 1.0, dtype=torch.float64)
    c_bar = local_cost_normalized(c0, L + 1)

    # Warmup
    two_stage_softdp(c_bar, A, 0.5)
    two_stage_softdp_fast(c_bar, mi, 1.0, 1.0, 0.5)

    def _bench(fn, n_rep: int = 3) -> float:
        t0 = time.perf_counter()
        for _ in range(n_rep):
            c = c0.clone().requires_grad_(True)
            j, _ = fn(local_cost_normalized(c, L + 1))
            j.backward()
        return (time.perf_counter() - t0) / n_rep

    t_dense = _bench(lambda cb: two_stage_softdp(cb, A, 0.5))
    t_fast = _bench(lambda cb: two_stage_softdp_fast(cb, mi, 1.0, 1.0, 0.5))
    speedup = t_dense / max(t_fast, 1e-12)
    print(
        f"PASS  test_softdp_fast_speed_benchmark_print "
        f"(dense={t_dense*1e3:.1f}ms fast={t_fast*1e3:.1f}ms speedup={speedup:.1f}x "
        f"U={U} L={L})"
    )


def test_bo_v3_search_spaces_are_at_most_four_dims():
    from experiment.protocol_v2.bo_v2 import CASE_FIXED_NUISANCE, CASE_SEARCH_SPACE_V3, sample_weights_v3

    for case, space in CASE_SEARCH_SPACE_V3.items():
        assert len(space) == 4, f"{case} must search exactly four paper dimensions"
        assert set(space) == {"lambda_sdp", "lambda_pos", "lambda_dev", "noise_std"}
        assert "lambda_cmp" not in space and "lambda_btl" not in space and "lambda_ctl" not in space
        fixed = CASE_FIXED_NUISANCE[case]
        for name in ("lambda_btl", "lambda_cmp", "lambda_ctl", "lambda_len", "lambda_cur", "lambda_box"):
            assert abs(fixed[name]) < 1e-12, f"{case} must zero {name}, got {fixed[name]}"

    class _FakeTrial:
        def suggest_float(self, name, low, high, log=False):
            return low  # deterministic: always the range's lower bound

    for case in CASE_SEARCH_SPACE_V3:
        weights, noise_std, lr = sample_weights_v3(_FakeTrial(), case)
        assert weights.lambda_sdp == CASE_SEARCH_SPACE_V3[case]["lambda_sdp"]["low"]
        assert weights.lambda_btl == 0.0 and weights.lambda_cmp == 0.0 and weights.lambda_ctl == 0.0
        assert np.isfinite(noise_std) and noise_std > 0.0
        assert lr == 0.02
    print("PASS  test_bo_v3_search_spaces_are_at_most_four_dims")


def test_fast_binary_check_stops_early_and_scores_success():
    """The live fast checker must not visit waypoints after a decisive cut."""
    from experiment.protocol_v2 import hgdp_seeded_continuation as seeded_mod
    from experiment.protocol_v2 import repair_v2 as repair_mod
    from experiment.protocol_v2.proposal import ProposalWeights
    from experiment.protocol_v2.repair_v2 import RepairConfig

    originals = (
        repair_mod.real_pose_seq_from_se2_torch,
        repair_mod._collect_q_at_pose,
        repair_mod.family_indexed_Q,
        seeded_mod.build_drag_valid_seeded_segment,
    )
    calls: list[int] = []
    empty_layer: int | None = 1
    drag_supported = True

    def fake_pose_seq(se2_t, _pos0, _rot0):
        n = int(se2_t.shape[0])
        return torch.zeros((n, 3)), torch.eye(3).repeat(n, 1, 1)

    def fake_collect(_robot, _obj, _grasp, _gid, _pos, _rot):
        layer = len(calls)
        calls.append(layer)
        return np.asarray([[float(layer)]], dtype=np.float64)

    def fake_family_indexed(q, _family_joints):
        layer = int(np.asarray(q)[0, 0])
        row = np.full((8, 1), np.nan, dtype=np.float64)
        if layer != empty_layer:
            row[0, 0] = 0.0
        return row

    def fake_drag_segment(*_args, **_kwargs):
        row = np.zeros(8, dtype=bool)
        if drag_supported:
            row[0] = True
        return row

    repair_mod.real_pose_seq_from_se2_torch = fake_pose_seq
    repair_mod._collect_q_at_pose = fake_collect
    repair_mod.family_indexed_Q = fake_family_indexed
    seeded_mod.build_drag_valid_seeded_segment = fake_drag_segment
    cfg = RepairConfig(weights=ProposalWeights(1.0, 1.0, 0.0, 0.0))
    mi = ModeIndex(num_grasps=1, num_families=8)
    se2 = np.zeros((3, 3), dtype=np.float64)

    try:
        res = repair_mod.verify_se2_fast_binary(
            None, None, {0: object()}, [0], se2,
            torch.zeros(3), torch.eye(3), mi, cfg,
        )
        assert not res.hard_pass
        assert res.failure_reason == "empty_valid_at_layer:1"
        assert len(calls) == 2, calls

        calls.clear()
        empty_layer = None
        drag_supported = False
        res = repair_mod.verify_se2_fast_binary(
            None, None, {0: object()}, [0], se2,
            torch.zeros(3), torch.eye(3), mi, cfg,
        )
        assert not res.hard_pass
        assert res.failure_reason == "unreachable_after_segment:0"
        assert len(calls) == 2, calls

        calls.clear()
        drag_supported = True
        res = repair_mod.verify_se2_fast_binary(
            None, None, {0: object()}, [0], se2,
            torch.zeros(3), torch.eye(3), mi, cfg,
        )
        assert res.hard_pass
        assert math.isfinite(res.j_shgdp)
        assert len(calls) == 3, calls
    finally:
        (
            repair_mod.real_pose_seq_from_se2_torch,
            repair_mod._collect_q_at_pose,
            repair_mod.family_indexed_Q,
            seeded_mod.build_drag_valid_seeded_segment,
        ) = originals
    print("PASS  test_fast_binary_check_stops_early_and_scores_success")


def test_repair_trajectory_v2_smoke_offline():
    """End-to-end smoke test of ``repair_trajectory_v2`` (Langevin search +
    top-K HG-DP + selection) with NO live WRS/EBM dependency, under the
    paper's default prior (``lambda_rg = lambda_sw = 0.5``):

    - the initial ``TaskContext`` is built directly from pure-math helpers
      (``fit_initial_spline``/``resample_once``/``hgdp_verify`` on an
      all-valid synthetic mask), so the "precomputed" fast path is
      exercised without a robot;
    - ``_verify_se2`` (used for top-K proposal verification) is
      monkeypatched to the SAME prior-weighted ``hgdp_verify`` on a
      synthetic all-valid mask, so the full pipeline still calls the real
      scoring code, just with a synthetic hard-graph oracle.

    This is the "smoke: 单轨迹 repair_v2" step of the migration plan; it
    validates the wiring end-to-end without requiring the live robot stack
    the module docstring notes is unavailable in this sandbox.
    """
    from experiment.protocol_v2 import repair_v2 as repair_mod
    from experiment.protocol_v2.bspline import build_dbs_reference, fit_initial_spline, resample_once
    from experiment.protocol_v2.proposal import ProposalWeights

    mi = ModeIndex(num_grasps=2, num_families=8)
    U = mi.num_modes
    weights = ProposalWeights(
        lambda_sdp=1.0, lambda_pos=1.0, lambda_btl=0.0, lambda_dev=1.0, lambda_cmp=0.0,
    )
    cfg = repair_mod.RepairConfig(weights=weights, S=2, K=2, opt_steps=2, n_ctrl=6)

    initial_se2 = np.stack([
        np.linspace(0.0, 0.3, 10),
        np.linspace(0.0, 0.1, 10),
        np.zeros(10),
    ], axis=1)
    ctrl0_np = fit_initial_spline(initial_se2, cfg.n_ctrl, degree=cfg.degree)
    ctrl0 = torch.as_tensor(ctrl0_np, dtype=torch.float64)
    resampled0 = resample_once(ctrl0_np, **cfg.resample_kwargs, degree=cfg.degree)
    n_pos0 = int(resampled0.se2.shape[0])
    valid0 = torch.ones(n_pos0, U, dtype=torch.bool)
    drag0 = torch.ones(max(n_pos0 - 1, 1), U, dtype=torch.bool)
    initial_result = hgdp_verify(
        valid0, drag0, mi, _default_action_matrix_fn(mi),
        mu_rg=cfg.mu_rg, mu_sw=cfg.mu_sw, t_h=cfg.t_h,
        lambda_rg=cfg.lambda_rg, lambda_sw=cfg.lambda_sw,
    )

    def local_cost_fn(p_bar):
        return (p_bar ** 2).sum(dim=-1, keepdim=True).expand(-1, U)

    interior_mask = np.zeros(cfg.n_ctrl, dtype=bool)
    interior_mask[1:-1] = True
    dbs_ref = build_dbs_reference(ctrl0, degree=cfg.degree, r_theta=cfg.r_theta)

    ctx = repair_mod.TaskContext(
        task_id="smoke", mode_index=mi,
        action_matrix=action_matrix(mi, cfg.mu_rg, cfg.mu_sw, dtype=torch.float64),
        ctrl0=ctrl0, resampled0=resampled0, initial_result=initial_result,
        initial_hard_pass=initial_result.hard_pass, local_cost_fn=local_cost_fn,
        interior_mask=interior_mask, dbs_ref=dbs_ref,
    )

    def fake_verify_se2(
        _robot, _obj_cmodel, _grasp_by_id, _grasp_ids, se2, _pos0, _rot0,
        mode_index, cfg2, drag_edge_mode="seeded_live", check_mode="fast_binary",
    ):
        n_pos = int(np.asarray(se2).shape[0])
        valid = torch.ones(n_pos, U, dtype=torch.bool)
        drag_valid = torch.ones(max(n_pos - 1, 1), U, dtype=torch.bool)
        return hgdp_verify(
            valid, drag_valid, mode_index, _default_action_matrix_fn(mode_index),
            mu_rg=cfg2.mu_rg, mu_sw=cfg2.mu_sw, t_h=cfg2.t_h,
            lambda_rg=cfg2.lambda_rg, lambda_sw=cfg2.lambda_sw,
        )

    original = repair_mod._verify_se2
    repair_mod._verify_se2 = fake_verify_se2
    try:
        out = repair_mod.repair_trajectory_v2(
            None, None, {0: object(), 1: object()}, [0, 1], initial_se2,
            torch.zeros(3), torch.eye(3), None, torch.zeros(2, 4), 0.0, 1.0,
            "connectivity", cfg, precomputed=ctx,
        )
    finally:
        repair_mod._verify_se2 = original

    assert out.initial_hard_pass
    assert math.isfinite(out.initial_result.j_shgdp)
    assert abs(out.initial_result.j_shgdp) < 1e-6, "all-valid synthetic mask must give J_shgdp ~= 0"
    assert len(out.proposal_results) == cfg.S
    for p in out.proposal_results:
        assert math.isfinite(p.j_pr)
    assert len(out.topk_results) == min(cfg.K, cfg.S)
    for r in out.topk_results:
        assert r.hard_pass and math.isfinite(r.j_shgdp)
    assert out.selection.ok
    print("PASS  test_repair_trajectory_v2_smoke_offline")


_ALL_TESTS = [
    test_mode_cost_matches_neg_log_probability,
    test_action_matrix,
    test_action_type_regrasp_never_adds_switch,
    test_softdp_bruteforce,
    test_softdp_gradients_finite_and_nonzero,
    test_softdp_gradient_matches_finite_difference,
    test_nmin_normalized_vs_unnormalized_same_ranking,
    test_pos_and_btl_terms,
    test_one_stage_diagnostic_differs_from_two_stage,
    test_softdp_fast_prior_matches_naive_reference,
    test_softdp_fast_prior_all_valid_zero_cost_gives_zero,
    test_softdp_hard_masked_open_masks_match_unmasked,
    test_softdp_hard_masked_zero_cost_matches_hgdp_partition,
    test_softdp_edge_fail_only_never_improves_score,
    test_softdp_fast_prior_gradients_match_finite_difference,
    test_softdp_fast_extreme_costs_remain_finite,
    test_softdp_fast_speed_benchmark_print,
    test_hgdp_toy_all_valid_gives_zero_j_shgdp,
    test_hgdp_toy_bruteforce_random_prior,
    test_transition_row_normalization,
    test_release_count_prior_stable_across_waypoint_counts,
    test_hgdp_monotonic_under_added_validity,
    test_hgdp_no_valid_path_gives_infinite_j_shgdp,
    test_hgdp_j_shgdp_nonnegative_when_finite,
    test_hgdp_viterbi_matches_bruteforce_min_cost,
    test_hgdp_soft_expected_counts_are_convex_combination,
    test_posterior_release_counts_match_prior_when_all_valid,
    test_prior_mass_binomial_and_k_max,
    test_log_s_h_by_release_matches_total_and_bruteforce,
    test_hgdp_path_width_matches_bruteforce,
    test_hgdp_anatomy_start_unreachable,
    test_hgdp_anatomy_empty_waypoint,
    test_hgdp_anatomy_drag_cut,
    test_hgdp_anatomy_release_rescue_hard_pass,
    test_hgdp_anatomy_hard_pass_matches_verify,
    test_hgdp_anatomy_matches_verify_random,
    test_cut_window_free_mask_respects_endpoints,
    test_broken_regions_release_rescue_not_marked_broken,
    test_broken_regions_multiple_disjoint_and_union_mask,
    test_broken_regions_hard_pass_matches_verify_random,
    test_fixed_endpoint_unrepairable_mask,
    test_region_signature_rebase_ordering,
    test_selection_empty_omega_typed_failure,
    test_selection_preserve_feasible_prefers_smallest_improving_dev,
    test_selection_infeasible_preserve_prioritizes_deviation,
    test_selection_connectivity_prioritizes_quality_without_budget,
    test_selection_connectivity_empty_set_fails_typed,
    test_bo_objective_feasible_penalizes_failures,
    test_bo_objective_infeasible_dominant_recovery_term,
    test_bo_objective_infeasible_no_recovery_fallback,
    test_bo_objective_rejects_eps_r_too_large,
    test_bo_case_eps_defaults_shared,
    test_bo_fp_improve_rate_dominates_keeping_tau0,
    test_bo_fp_d_first_among_improved,
    test_bo_ip_vs_ic_conditional_quality_priority,
    test_bo_dispatch_matches_case_helpers,
    test_bo_case_search_spaces_are_distinct,
    test_fixed_scale_normalization_does_not_move_with_batch_composition,
    test_fixed_scale_infeasible_maps_to_worst_q_sentinel,
    test_bo_objective_fixed_scale_dispatch_matches_helpers,
    test_bo_objective_fixed_scale_no_recovery_uses_worst_q,
    test_fixed_scale_rate_priority_survives_unbounded_raw_quality,
    test_bo_v3_search_spaces_are_at_most_four_dims,
    test_fast_binary_check_stops_early_and_scores_success,
    test_repair_trajectory_v2_smoke_offline,
    test_compute_bo_fixed_scales_falls_back_to_component_scale_when_all_infeasible,
]

if __name__ == "__main__":
    passed = 0
    failed = 0
    for fn in _ALL_TESTS:
        try:
            fn()
            passed += 1
        except Exception as e:  # noqa: BLE001
            print(f"FAIL  {fn.__name__}: {e}")
            import traceback

            traceback.print_exc()
            failed += 1
    print(f"\n{'=' * 40}")
    print(f"Passed: {passed}/{passed + failed}")
    if failed:
        sys.exit(1)
