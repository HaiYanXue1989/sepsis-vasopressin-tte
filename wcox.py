# -*- coding: utf-8 -*-
"""Weighted Cox PH (Breslow ties) with cluster-robust sandwich SE, numpy implementation."""
import numpy as np

def _risk_sums(ts, theta, Xs, ev_times):
    """按降序排列的 ts/theta/Xs，用前缀和计算每个事件时刻的风险集统计量。
    返回 dict: t -> (S0, S1(vec), S2(mat))，其中风险集 = time >= t 的受试者。"""
    S0c = np.cumsum(theta)
    S1c = np.cumsum(theta[:, None]*Xs, axis=0)
    S2c = np.cumsum(theta[:, None, None]*Xs[:, :, None]*Xs[:, None, :], axis=0)
    out = {}
    for t in ev_times:
        ilast = np.searchsorted(-ts, -t, side='right') - 1  # 降序数组中 ts>=t 的最后位置
        out[t] = (S0c[ilast], S1c[ilast], S2c[ilast])
    return out

def wcox(time, status, X, weights=None, cluster=None, max_iter=50, tol=1e-9,
         compute_se=True):
    """加权 Cox 比例风险模型（Breslow ties）+ 聚类稳健三明治 SE。
    compute_se=False 时只返回点估计（bootstrap 用，跳过 O(事件数×n×p) 的三明治循环）。"""
    time = np.asarray(time, float); status = np.asarray(status, float)
    X = np.asarray(X, float)
    n, p = X.shape
    w = np.ones(n) if weights is None else np.asarray(weights, float)

    order = np.argsort(-time, kind='stable')
    ts, Xs, ds, ws = time[order], X[order], status[order], w[order]
    ev_times = np.unique(ts[ds==1])

    beta = np.zeros(p)
    converged = False
    it = 0
    for it in range(1, max_iter+1):
        eta = Xs @ beta
        eta = eta - eta.max()
        theta = ws*np.exp(eta)
        risk = _risk_sums(ts, theta, Xs, ev_times)
        score = np.zeros(p)
        Info = np.zeros((p, p))
        for t in ev_times:
            ev_m = (ts == t) & (ds == 1)
            s0, s1, s2 = risk[t]
            Wt = ws[ev_m].sum()
            xb = s1/s0
            score += (ws[ev_m][:, None]*Xs[ev_m]).sum(axis=0) - Wt*xb
            Info += Wt*(s2/s0 - np.outer(xb, xb))
        step = np.linalg.solve(Info, score)
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            converged = True
            break

    se_model = np.sqrt(np.diag(np.linalg.inv(Info)))
    if not compute_se:
        return {'beta': beta, 'se_robust': None, 'se_model': None,
                'converged': converged, 'n_iter': it}

    # 聚类稳健 SE（score residuals）
    eta = Xs @ beta
    eta = eta - eta.max()
    theta = ws*np.exp(eta)
    risk = _risk_sums(ts, theta, Xs, ev_times)
    res = np.zeros((n, p))
    for t in ev_times:
        ev_m = (ts == t) & (ds == 1)
        s0, s1, _ = risk[t]
        xb = s1/s0
        Wt = ws[ev_m].sum()
        res[ev_m] += ws[ev_m][:, None]*(Xs[ev_m] - xb)
        atrisk = ts >= t
        res[atrisk] -= (theta[atrisk, None]*(Xs[atrisk] - xb))*(Wt/s0)
    if cluster is None:
        U = res
    else:
        cl = np.asarray(cluster)[order]
        uniq, inv = np.unique(cl, return_inverse=True)
        U = np.zeros((len(uniq), p))
        np.add.at(U, inv, res)
    meat = U.T @ U
    Iinv = np.linalg.inv(Info)
    V = Iinv @ meat @ Iinv
    se_robust = np.sqrt(np.maximum(np.diag(V), 0))
    return {'beta': beta, 'se_robust': se_robust, 'se_model': se_model,
            'converged': converged, 'n_iter': it}
