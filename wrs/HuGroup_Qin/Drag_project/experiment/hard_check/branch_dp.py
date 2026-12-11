"""与 data_preprocess_switch_aware 一致的 family-switch DP（层图）。"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple


import numpy as np
from experiment.ik_branch import N_FAMILY, branch_family_id_from_q


def wrap_pi(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def joint_linf_dist_periodic(q0, q1):
    q0 = np.asarray(q0, dtype=np.float64).flatten()
    q1 = np.asarray(q1, dtype=np.float64).flatten()
    return float(np.max(np.abs(wrap_pi(q1 - q0))))


def _valid_q(q):
    q = np.asarray(q, dtype=np.float64)
    return bool(q.size and np.all(np.isfinite(q)))


def family_indexed_Q(Q, family_joints=(0, 2, 4), dof=6):
    """Eight regular-root slots. Degenerate roots stay unassigned.

    Equivalent 2*pi representatives can share a slot. Distinct configurations
    in one regular slot are an error rather than a silently discarded IK root.
    """
    Q = np.asarray(Q, dtype=np.float64)
    if Q.ndim == 1:
        Q = Q.reshape(1, -1) if Q.size else np.zeros((0, dof), dtype=np.float64)
    if Q.size and Q.shape[1] != dof:
        dof = int(Q.shape[1])
    out = np.full((N_FAMILY, dof), np.nan, dtype=np.float64)
    for q in Q:
        if not _valid_q(q):
            continue
        fam = branch_family_id_from_q(q, family_joints)
        if fam < 0:
            continue
        if not _valid_q(out[fam]):
            out[fam] = q
        elif joint_linf_dist_periodic(out[fam], q) > 1e-5:
            raise ValueError(f"Distinct IK solutions in regular analytic branch {fam}")
    return out


def edge_switch_cost(q_prev, fam_prev, q_next, fam_next, tau_joint):
    fp, fn = int(fam_prev), int(fam_next)
    if not (0 <= fp < N_FAMILY and 0 <= fn < N_FAMILY):
        return None
    if fp == fn:
        if joint_linf_dist_periodic(q_prev, q_next) <= tau_joint:
            return 0.0
        return None
    return 1.0


def min_family_switch_dp(layers_q, layers_fam, tau_joint):
    L = len(layers_q)
    if L == 0:
        return math.inf, []
    if layers_q[0].shape[0] == 0 or not any(_valid_q(q) for q in layers_q[0]):
        return math.inf, []
    INF = math.inf
    V = [np.full(layers_q[l].shape[0], INF, dtype=np.float64) for l in range(L)]
    back = [np.full(layers_q[l].shape[0], -1, dtype=np.int32) for l in range(L)]
    for i, q in enumerate(layers_q[0]):
        if _valid_q(q):
            V[0][i] = 0.0
    for l in range(L - 1):
        Qp, Fp = layers_q[l], layers_fam[l]
        Qn, Fn = layers_q[l + 1], layers_fam[l + 1]
        if Qn.shape[0] == 0 or not any(_valid_q(q) for q in Qn):
            return math.inf, []
        for j in range(Qn.shape[0]):
            qn = Qn[j]
            if not _valid_q(qn):
                continue
            fn = int(Fn[j])
            best, best_i = INF, -1
            for i in range(Qp.shape[0]):
                if V[l][i] == INF:
                    continue
                qp = Qp[i]
                if not _valid_q(qp):
                    continue
                fp = int(Fp[i])
                sw = edge_switch_cost(qp, fp, qn, fn, tau_joint)
                if sw is None:
                    continue
                val = V[l][i] + sw
                if val < best:
                    best, best_i = val, i
            V[l + 1][j] = best
            back[l + 1][j] = best_i
    last = L - 1
    if V[last].size == 0:
        return math.inf, []
    j_end = int(np.argmin(V[last]))
    k_h = float(V[last][j_end])
    if not math.isfinite(k_h):
        return math.inf, []
    path_idx = [0] * L
    path_idx[-1] = j_end
    for l in range(L - 1, 0, -1):
        path_idx[l - 1] = int(back[l][path_idx[l]])
    return k_h, path_idx


def min_family_switch_dp_with_V(layers_q, layers_fam, tau_joint):
    """Same as ``min_family_switch_dp`` but also return per-layer min-cost vector ``V`` (length 8 per row)."""
    L = len(layers_q)
    if L == 0:
        return math.inf, [], []
    if layers_q[0].shape[0] == 0 or not any(_valid_q(q) for q in layers_q[0]):
        return math.inf, [], []
    INF = math.inf
    V = [np.full(layers_q[l].shape[0], INF, dtype=np.float64) for l in range(L)]
    back = [np.full(layers_q[l].shape[0], -1, dtype=np.int32) for l in range(L)]
    for i, q in enumerate(layers_q[0]):
        if _valid_q(q):
            V[0][i] = 0.0
    for l in range(L - 1):
        Qp, Fp = layers_q[l], layers_fam[l]
        Qn, Fn = layers_q[l + 1], layers_fam[l + 1]
        if Qn.shape[0] == 0 or not any(_valid_q(q) for q in Qn):
            return math.inf, [], V
        for j in range(Qn.shape[0]):
            qn = Qn[j]
            if not _valid_q(qn):
                continue
            fn = int(Fn[j])
            best, best_i = INF, -1
            for i in range(Qp.shape[0]):
                if V[l][i] == INF:
                    continue
                qp = Qp[i]
                if not _valid_q(qp):
                    continue
                fp = int(Fp[i])
                sw = edge_switch_cost(qp, fp, qn, fn, tau_joint)
                if sw is None:
                    continue
                val = V[l][i] + sw
                if val < best:
                    best, best_i = val, i
            V[l + 1][j] = best
            back[l + 1][j] = best_i
    last = L - 1
    if V[last].size == 0:
        return math.inf, [], V
    j_end = int(np.argmin(V[last]))
    k_h = float(V[last][j_end])
    if not math.isfinite(k_h):
        return math.inf, [], V
    path_idx = [0] * L
    path_idx[-1] = j_end
    for l in range(L - 1, 0, -1):
        path_idx[l - 1] = int(back[l][path_idx[l]])
    return k_h, path_idx, V


def build_layers(Q0, steps_Q, steps_ok, family_joints):
    H = len(steps_Q)
    layers_q = []
    layers_fam = []
    q0 = np.asarray(Q0, dtype=np.float64)
    if q0.ndim == 1:
        q0 = q0.reshape(1, -1) if q0.size else np.zeros((0, 6), dtype=np.float64)
    dof = int(q0.shape[1]) if q0.ndim == 2 and q0.shape[1] else 6
    fam_ids = np.arange(N_FAMILY, dtype=np.int64)
    layers_q.append(family_indexed_Q(q0, family_joints, dof))
    layers_fam.append(fam_ids)
    for t in range(H):
        if not bool(steps_ok[t]):
            layers_q.append(np.full((N_FAMILY, dof), np.nan, dtype=np.float64))
            layers_fam.append(fam_ids)
            continue
        Qt = np.asarray(steps_Q[t], dtype=np.float64) if steps_Q[t] is not None else np.zeros((0, dof))
        if Qt.size == 0:
            layers_q.append(np.full((N_FAMILY, dof), np.nan, dtype=np.float64))
            layers_fam.append(fam_ids)
            continue
        layers_q.append(family_indexed_Q(Qt, family_joints, dof))
        layers_fam.append(fam_ids)
    return layers_q, layers_fam


def k_star_from_per_pose_Qlist(
    Qlist: list,
    family_joints: tuple = (0, 2, 4),
    tau_joint: float = 0.5,
) -> tuple:
    """
    离散路线上每点一组可行集 Qlist[k]（shape (n_k,6)），Qlist[0] 为起点。
    返回 (K_star, path_idx, failure_step, reason)；path_idx 为 family id 序列。
    不可行时 K=inf，reason= Q0_empty|no_branch|dp_infeasible|empty_path。
    """
    if not Qlist:
        return float("inf"), None, None, "empty_path"
    Q0 = Qlist[0]
    if Q0.size == 0:
        return float("inf"), None, 0, "Q0_empty"
    steps_Q = Qlist[1:]
    if not steps_Q:
        q0_fam = family_indexed_Q(Q0, family_joints)
        valid = [i for i, q in enumerate(q0_fam) if _valid_q(q)]
        if not valid:
            return float("inf"), None, 0, "no_regular_branch"
        return 0.0, [valid[0]], None, "ok"
    steps_ok = [st.shape[0] > 0 for st in steps_Q]
    lq, lf = build_layers(Q0, steps_Q, np.asarray(steps_ok, dtype=bool), family_joints)
    k, path_idx = min_family_switch_dp(lq, lf, tau_joint)
    if not math.isfinite(k):
        for t, ok in enumerate(steps_ok):
            if not ok:
                return float("inf"), None, t + 1, "no_branch"
        return float("inf"), None, len(steps_Q), "dp_infeasible"
    pidx = [int(x) for x in path_idx] if path_idx is not None else None
    return float(k), pidx, None, "ok"


def family_ids_for_Qk(Qk: np.ndarray, family_joints: tuple = (0, 2, 4)) -> np.ndarray:
    """Q_k 的每一行对应一个 8 类 family id（0..7）。"""
    if Qk is None or Qk.size == 0:
        return np.zeros((0,), dtype=np.int64)
    Qk = np.asarray(Qk, dtype=np.float64)
    return np.array(
        [
            int(branch_family_id_from_q(Qk[r], family_joints)) if _valid_q(Qk[r]) else -1
            for r in range(Qk.shape[0])
        ],
        dtype=np.int64,
    )


def dp_family_seq_from_path(
    Qlist: list, path_idx: list | None, family_joints: tuple = (0, 2, 4)
) -> list | None:
    """沿 DP 最优 path_idx 每个 pose 上的 family id。"""
    if path_idx is None or not Qlist:
        return None
    return [int(j) for j in path_idx]


def build_global_family_q_tensor(
    Qlists: dict,
    grasp_ids: Sequence[int],
    n_pose: int,
    family_joints: tuple[int, ...] = (0, 2, 4),
    dof_fallback: int = 6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Per (time ``t``, grasp column ``m``): 固定 8 槽，shape ``(n_pose, M, N_FAMILY, dof)``。"""
    gid_list = [int(g) for g in grasp_ids]
    M = len(gid_list)
    dof_max = dof_fallback
    for t in range(int(n_pose)):
        for gid in gid_list:
            Qi = np.asarray(Qlists[int(gid)][t], dtype=np.float64)
            if Qi.ndim == 1:
                Qi = Qi.reshape(1, -1) if Qi.size else np.zeros((0, dof_fallback), dtype=np.float64)
            if Qi.size and Qi.ndim == 2 and Qi.shape[1] > 0:
                dof_max = max(dof_max, int(Qi.shape[1]))

    tensor = np.full((int(n_pose), M, int(N_FAMILY), dof_max), np.nan, dtype=np.float64)
    feasible = np.zeros((int(n_pose), M, int(N_FAMILY)), dtype=bool)
    for t in range(int(n_pose)):
        for mi, gid in enumerate(gid_list):
            Qi = np.asarray(Qlists[int(gid)][t], dtype=np.float64)
            if Qi.ndim == 1:
                Qi = Qi.reshape(1, -1) if Qi.size else np.zeros((0, dof_max), dtype=np.float64)
            row = family_indexed_Q(Qi, family_joints, dof_max)
            tensor[t, mi, :, : row.shape[1]] = row
            for f in range(int(N_FAMILY)):
                feasible[t, mi, f] = bool(_valid_q(tensor[t, mi, f]))
    return tensor, feasible


def solve_global_grasp_family_dp(
    Qlists: dict,
    grasp_ids: Sequence[int],
    *,
    tau_joint: float,
    family_joints: Tuple[int, ...] = (0, 2, 4),
) -> Dict[str, Any]:
    """
    整条轨迹、(time × grasp × IK family) lexicographic 最小：(regrasp, IK switch)。
    grasp 仅在 grasp_ids 离散列中选；每一步必须落在可行槽上。
    """
    gid_list = [int(g) for g in grasp_ids]
    M = len(gid_list)
    n_pose_list = []
    for gid in gid_list:
        n_pose_list.append(len(Qlists[int(gid)]))
    if not n_pose_list:
        raise ValueError("solve_global_grasp_family_dp: grasp_ids empty")
    T = int(min(n_pose_list))
    if max(n_pose_list) != T:
        pass

    qt, feasible = build_global_family_q_tensor(Qlists, gid_list, T, family_joints)
    dof = qt.shape[-1]

    INF = math.inf
    Dp = np.full((T, M, int(N_FAMILY)), INF, dtype=np.float64)
    Ds = np.full((T, M, int(N_FAMILY)), INF, dtype=np.float64)
    back_m = np.full((T, M, int(N_FAMILY)), -1, dtype=np.int32)
    back_f = np.full((T, M, int(N_FAMILY)), -1, dtype=np.int32)

    for m in range(M):
        for f in range(int(N_FAMILY)):
            if feasible[0, m, f]:
                Dp[0, m, f] = 0.0
                Ds[0, m, f] = 0.0

    for t in range(1, T):
        q_next = qt[t]
        q_prev_layer = qt[t - 1]
        for m in range(M):
            for f in range(int(N_FAMILY)):
                if not feasible[t, m, f]:
                    continue
                qp = q_next[m, f]
                best: Tuple[float, float] | None = None
                best_bm, best_bf = -1, -1
                for n in range(M):
                    qn = q_prev_layer[n]
                    for fn in range(int(N_FAMILY)):
                        if Dp[t - 1, n, fn] >= INF:
                            continue
                        if not feasible[t - 1, n, fn]:
                            continue
                        q_pv = qn[fn]
                        sw = edge_switch_cost(q_pv, fn, qp, f, float(tau_joint))
                        if sw is None:
                            continue
                        rg = 0.0 if n == m else 1.0
                        cand = (
                            float(Dp[t - 1, n, fn] + rg),
                            float(Ds[t - 1, n, fn] + float(sw)),
                        )
                        if best is None or cand < best:
                            best = cand
                            best_bm, best_bf = int(n), int(fn)
                if best is not None:
                    Dp[t, m, f] = best[0]
                    Ds[t, m, f] = best[1]
                    back_m[t, m, f] = best_bm
                    back_f[t, m, f] = best_bf

    last_feasible: List[Tuple[float, float, int, int]] = []
    for m in range(M):
        for f in range(int(N_FAMILY)):
            if feasible[T - 1, m, f] and math.isfinite(Dp[T - 1, m, f]):
                last_feasible.append((float(Dp[T - 1, m, f]), float(Ds[T - 1, m, f]), m, f))

    if not last_feasible:
        return {
            "reachable": False,
            "Dp": Dp,
            "Ds": Ds,
            "back_m": back_m,
            "back_f": back_f,
            "feasible": feasible,
            "q_tensor": qt,
            "z_col_per_pose": None,
            "family_per_pose": None,
            "grasp_seq": None,
            "regrasp_count": -1,
            "ik_switch_total": math.nan,
            "grasp_ids": gid_list,
        }

    dp_end, ds_end, m_end, f_end = min(last_feasible, key=lambda u: (u[0], u[1]))
    z_col = np.zeros(T, dtype=np.int64)
    fam_seq = np.zeros(T, dtype=np.int64)
    z_col[T - 1] = int(m_end)
    fam_seq[T - 1] = int(f_end)
    bm, bf = m_end, f_end
    for t in range(T - 1, 0, -1):
        pm = int(back_m[t, bm, bf])
        pf = int(back_f[t, bm, bf])
        if pm < 0:
            raise RuntimeError("solve_global_grasp_family_dp: broken back-pointer")
        z_col[t - 1] = int(pm)
        fam_seq[t - 1] = int(pf)
        bm, bf = pm, pf

    gs = np.asarray([gid_list[z_col[t]] for t in range(T)], dtype=np.int64)
    rg = int(np.sum(z_col[1:] != z_col[:-1])) if T > 1 else 0

    return {
        "reachable": True,
        "Dp": Dp,
        "Ds": Ds,
        "back_m": back_m,
        "back_f": back_f,
        "feasible": feasible,
        "q_tensor": qt,
        "z_col_per_pose": z_col,
        "family_per_pose": fam_seq,
        "grasp_seq": gs,
        "regrasp_count": rg,
        "ik_switch_total": float(ds_end),
        "Dp_end_state": dp_end,
        "Ds_end_state": ds_end,
        "tau_joint": float(tau_joint),
        "grasp_ids": gid_list,
    }


def _logsumexp(xs: List[float]) -> float:
    if not xs:
        return -math.inf
    m = max(xs)
    if not math.isfinite(m):
        return m
    return m + math.log(sum(math.exp(x - m) for x in xs))


def soft_full_dp_path_mass(
    q_tensor: np.ndarray,
    feasible: np.ndarray,
    *,
    tau_joint: float,
    mu_rg: float,
    mu_sw: float,
    tau_F: float,
) -> float:
    """Soft-Full-DP path-mass score J_sFDP over the hard-valid graph.

    Runs a soft (log-sum-exp) version of ``solve_global_grasp_family_dp``'s
    forward recursion on the same (waypoint, grasp, IK-family) lattice, using
    the combined edge cost ``C_mu = mu_rg * N_rg + mu_sw * N_sw``:

        J_sFDP(tau) = -tau_F * log sum_{z in Z(tau)} exp(-C_mu(z;tau) / tau_F)

    Args:
        q_tensor: [T, M, B, dof] IK solutions, as returned in
                  ``solve_global_grasp_family_dp``'s output (``q_tensor``).
        feasible: [T, M, B] bool feasibility mask (``feasible`` field).
        tau_joint: Joint-continuity threshold for same-family edges.
        mu_rg:    Weight for grasp-switch (regrasp) transitions.
        mu_sw:    Weight for IK-family-switch transitions.
        tau_F:    Soft-Full-DP temperature (>0).

    Returns:
        J_sFDP, or +inf if the hard-valid graph has no path (unreachable).
    """
    if float(tau_F) <= 0.0:
        raise ValueError("tau_F must be positive")
    T, M, B = feasible.shape
    if T == 0 or M == 0:
        return math.inf
    tf = float(tau_F)

    S = np.full((M, B), math.inf, dtype=np.float64)
    for m in range(M):
        for f in range(B):
            if feasible[0, m, f]:
                S[m, f] = 0.0

    for t in range(1, T):
        q_next = q_tensor[t]
        q_prev = q_tensor[t - 1]
        S_new = np.full((M, B), math.inf, dtype=np.float64)
        for m in range(M):
            for f in range(B):
                if not feasible[t, m, f]:
                    continue
                qn = q_next[m, f]
                terms: List[float] = []
                for n in range(M):
                    for fn in range(B):
                        if not feasible[t - 1, n, fn] or not math.isfinite(S[n, fn]):
                            continue
                        qp = q_prev[n, fn]
                        sw = edge_switch_cost(qp, fn, qn, f, float(tau_joint))
                        if sw is None:
                            continue
                        rg = 0.0 if n == m else 1.0
                        cost = S[n, fn] + float(mu_rg) * rg + float(mu_sw) * float(sw)
                        terms.append(-cost / tf)
                if terms:
                    S_new[m, f] = -tf * _logsumexp(terms)
        S = S_new

    terminal_terms = [
        -S[m, f] / tf
        for m in range(M)
        for f in range(B)
        if feasible[T - 1, m, f] and math.isfinite(S[m, f])
    ]
    if not terminal_terms:
        return math.inf
    return -tf * _logsumexp(terminal_terms)


def solve_global_grasp_family_dp_topk(
    Qlists: dict,
    grasp_ids: Sequence[int],
    *,
    tau_joint: float,
    family_joints: Tuple[int, ...] = (0, 2, 4),
    K: int = 5,
) -> Dict[str, Any]:
    """
    Top-K paths ordered by lexicographic (regrasp, IK switch) cost.
    Each state (t, m, f) stores up to K candidate costs with backpointers.
    """
    gid_list = [int(g) for g in grasp_ids]
    M = len(gid_list)
    T = int(min(len(Qlists[g]) for g in gid_list))

    qt, feasible = build_global_family_q_tensor(Qlists, gid_list, T, family_joints)

    # top_k[t][m][f] = list of (dp, ds, prev_m, prev_f, prev_ki), sorted by (dp, ds)
    top_k: List[List[List[List[Tuple]]]] = [
        [[ [] for _ in range(N_FAMILY)] for _ in range(M)]
        for _ in range(T)
    ]

    for m in range(M):
        for f in range(N_FAMILY):
            if feasible[0, m, f]:
                top_k[0][m][f] = [(0.0, 0.0, -1, -1, -1)]

    for t in range(1, T):
        for m in range(M):
            for f in range(N_FAMILY):
                if not feasible[t, m, f]:
                    continue
                qcurr = qt[t, m, f]
                candidates: List[Tuple] = []
                for n in range(M):
                    for fn in range(N_FAMILY):
                        if not feasible[t - 1, n, fn] or not top_k[t - 1][n][fn]:
                            continue
                        q_prev = qt[t - 1, n, fn]
                        sw = edge_switch_cost(q_prev, fn, qcurr, f, float(tau_joint))
                        if sw is None:
                            continue
                        rg = 0.0 if n == m else 1.0
                        for ki, (dp_p, ds_p, *_) in enumerate(top_k[t - 1][n][fn]):
                            candidates.append((dp_p + rg, ds_p + float(sw), n, fn, ki))
                candidates.sort(key=lambda x: (x[0], x[1]))
                top_k[t][m][f] = candidates[:K]

    terminal: List[Tuple] = []
    for m in range(M):
        for f in range(N_FAMILY):
            if feasible[T - 1, m, f]:
                for ki, (dp, ds, *_) in enumerate(top_k[T - 1][m][f]):
                    terminal.append((dp, ds, m, f, ki))

    if not terminal:
        return {"reachable": False, "feasible": feasible, "paths": [], "grasp_ids": gid_list}

    terminal.sort(key=lambda x: (x[0], x[1]))

    paths = []
    for dp_end, ds_end, m_end, f_end, ki_end in terminal[:K]:
        z_col = np.zeros(T, dtype=np.int64)
        fam_arr = np.zeros(T, dtype=np.int64)
        z_col[T - 1] = m_end
        fam_arr[T - 1] = f_end
        cur_m, cur_f, cur_ki = m_end, f_end, ki_end
        for t in range(T - 1, 0, -1):
            _, _, prev_m, prev_f, prev_ki = top_k[t][cur_m][cur_f][cur_ki]
            z_col[t - 1] = prev_m
            fam_arr[t - 1] = prev_f
            cur_m, cur_f, cur_ki = prev_m, prev_f, prev_ki
        gs = np.array([gid_list[z_col[t]] for t in range(T)], dtype=np.int64)
        rg = int(np.sum(z_col[1:] != z_col[:-1])) if T > 1 else 0
        paths.append({
            "rank": len(paths),
            "regrasp_count": rg,
            "ik_switch_total": float(ds_end),
            "grasp_seq": gs,
            "family_per_pose": fam_arr,
            "z_col_per_pose": z_col,
        })

    return {"reachable": True, "feasible": feasible, "paths": paths, "grasp_ids": gid_list}
