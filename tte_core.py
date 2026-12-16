# -*- coding: utf-8 -*-
"""Reusable clone-censor-weight pipeline for Plan 1 (parameterizable windows)."""
import pandas as pd, numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wcox import wcox

def ccw_pipeline(c, w_early=3.0, w_late=6.0, min_cohort_note="", verbose=True):
    """克隆-删失-加权。返回 (an 依从克隆数据集, 权重诊断dict)。
    c: 患者级数据，需含 stay_id, vp_delay_h, event_28d, time_28d 及协变量。
    策略: UE=0~w_early 小时内启动VP; E=(w_early, w_late] 小时启动。"""
    d = c.copy()
    d['female'] = (d['gender']=='F').astype(int)

    def censor_info(vpd, arm):
        if arm == 'UE':
            if pd.notna(vpd) and vpd <= w_early:
                return np.inf, 1
            return w_early, 0
        else:
            if pd.notna(vpd) and vpd <= w_early:
                return max(vpd, 0.5), 0
            if pd.notna(vpd) and vpd <= w_late:
                return np.inf, 1
            return w_late, 0

    rows = []
    for _, r in d.iterrows():
        for arm in ['UE','E']:
            ct, adh = censor_info(r['vp_delay_h'], arm)
            rows.append({'stay_id': r['stay_id'], 'arm': arm, 'censor_h': ct, 'adherent': adh})
    cl = pd.DataFrame(rows)
    d = d.merge(cl, on='stay_id', how='left')

    d['hfrs_c'] = (d['hfrs'] - d['hfrs'].mean())/d['hfrs'].std()
    d['age_c'] = (d['anchor_age']-75)/10
    d['lactate_c'] = d['lactate_max'].fillna(d['lactate_max'].median())
    d['map_c'] = d['map_min'].fillna(d['map_min'].median())
    covars = "hfrs_c + age_c + female + sofa_total + lactate_c + map_c + charlson + mv_pre"

    # UE 臂删失模型（单点 w_early）
    # 风险集 = w_early 时刻仍存活者（无论依从与否）；adherent 者 censor_h=inf，不能用其判定风险集
    ue = d[d['arm']=='UE'].copy()
    ue['alive_at_censor'] = ue['time_28d']*24 >= w_early
    ue['censored'] = ((ue['adherent']==0) & ue['alive_at_censor']).astype(int)
    m_ue = smf.glm(f"censored ~ {covars}", data=ue[ue['alive_at_censor']], family=sm.families.Binomial()).fit()
    ue['p_uncens'] = 1 - m_ue.predict(ue)
    ue['ipcw'] = np.where(ue['censored']==1, 0.0, 1/ue['p_uncens'].clip(0.01))

    # E 臂：逐小时离散删失模型（小时 1..w_late）
    e = d[d['arm']=='E'].copy()
    wl = int(w_late)
    e['censor_hour_disc'] = np.where(np.isfinite(e['censor_h']), np.ceil(e['censor_h']).clip(1,wl), np.inf)
    pp_rows = []
    for _, r in e.iterrows():
        death_h = r['time_28d']*24 if r['event_28d']==1 else np.inf
        for h in range(1, wl+1):
            if h > death_h or h > r['censor_hour_disc']:
                break
            ev = 1 if (r['censor_hour_disc']==h and r['adherent']==0) else 0
            pp_rows.append({'stay_id':r['stay_id'],'hour':h,'cens_ev':ev,
                            'hfrs_c':r['hfrs_c'],'age_c':r['age_c'],'female':r['female'],
                            'sofa_total':r['sofa_total'],'lactate_c':r['lactate_c'],'map_c':r['map_c'],
                            'charlson':r['charlson'],'mv_pre':r['mv_pre']})
    pp = pd.DataFrame(pp_rows)
    m_e = smf.glm(f"cens_ev ~ {covars} + C(hour)", data=pp, family=sm.families.Binomial()).fit()
    pp['p'] = m_e.predict(pp)
    cumprob = {sid: (1-g['p']).prod() for sid, g in pp.groupby('stay_id')}
    e['cumprob'] = e['stay_id'].map(cumprob).fillna(1.0)
    # 修复：仅当删失先于死亡时才视为人工删失（权重0）；
    # 死亡先于删失时刻者（如12h内死亡且未启动VP）结局在策略下可观测，须保留并加权
    death_h = np.where(e['event_28d']==1, e['time_28d']*24, np.inf)
    e['censored'] = ((e['adherent']==0) & (e['censor_h'] <= death_h)).astype(int)
    e['ipcw'] = np.where(e['censored']==1, 0.0, 1/e['cumprob'].clip(0.01))

    dd = pd.concat([ue, e])
    cap = dd.loc[dd['ipcw']>0,'ipcw'].quantile(0.99)
    dd['ipcw_t'] = dd['ipcw'].clip(upper=cap)
    dd['strategy_ue'] = (dd['arm']=='UE').astype(int)
    an = dd[dd['ipcw']>0].copy()
    diag = {'n_ue': int((an['arm']=='UE').sum()), 'n_e': int((an['arm']=='E').sum()),
            'cens_ue': float(ue['censored'].mean()), 'cens_e': float(e['censored'].mean()),
            'w_p99': float(cap)}
    if verbose:
        print(f"[{min_cohort_note}] 依从克隆 UE={diag['n_ue']} E={diag['n_e']}  删失率 UE={diag['cens_ue']:.2f} E={diag['cens_e']:.2f}  权重p99={cap:.1f}")
    return an, diag

def _design(an, extra=None):
    base = ['strategy_ue','hfrs_c','age_c','female','sofa_total','lactate_c','map_c','charlson','mv_pre']
    if extra:
        base = ['strategy_ue','hfrs_c'] + extra + [b for b in base if b not in ('strategy_ue','hfrs_c')]
    X = pd.get_dummies(an[['infection_source']], drop_first=True).join(an[base]).astype(float)
    return X

def fit_main(an, interaction=True):
    """加权 Cox（自写 wcox，Breslow + stay 聚类稳健 SE）主效应 + 连续HFRS交互 + 分层。"""
    res = {}
    X = _design(an)
    cols = list(X.columns)
    ix = cols.index('strategy_ue')
    m1 = wcox(an['time_28d'].values, an['event_28d'].values, X.values,
              weights=an['ipcw_t'].values, cluster=an['stay_id'].values)
    b, se = m1['beta'][ix], m1['se_robust'][ix]
    res['hr'] = float(np.exp(b))
    res['hr_lo'] = float(np.exp(b-1.96*se))
    res['hr_hi'] = float(np.exp(b+1.96*se))
    res['converged'] = bool(m1['converged'])

    if interaction:
        an = an.copy()
        an['ue_x_hfrs'] = an['strategy_ue']*an['hfrs_c']
        X2 = _design(an, extra=['ue_x_hfrs'])
        cols2 = list(X2.columns)
        i_s, i_x = cols2.index('strategy_ue'), cols2.index('ue_x_hfrs')
        m2 = wcox(an['time_28d'].values, an['event_28d'].values, X2.values,
                  weights=an['ipcw_t'].values, cluster=an['stay_id'].values)
        b_int, se_int = m2['beta'][i_x], m2['se_robust'][i_x]
        from scipy import stats
        res['int_hr'] = float(np.exp(b_int))
        res['int_lo'] = float(np.exp(b_int-1.96*se_int))
        res['int_hi'] = float(np.exp(b_int+1.96*se_int))
        res['int_p'] = float(2*(1-stats.norm.cdf(abs(b_int/se_int))))
        # 分层 HR（用稳健协方差矩阵重算 —— 三明治矩阵已有，用 delta 法）
        # V_full = Iinv meat Iinv 未返回；此处用稳健 SE 的 delta 近似: 仅含两参数方差需协方差，改用模型协方差
        Vmod = np.linalg.inv(_info_matrix(an, X2.values, m2['beta'], an['ipcw_t'].values))
        hfrs_mean = an['hfrs'].mean(); hfrs_sd = an['hfrs'].std()
        res['hr_by_hfrs'] = {}
        for hval in [5, 14, 25]:
            z = (hval-hfrs_mean)/hfrs_sd
            b_pt = m2['beta'][i_s] + b_int*z
            v = Vmod[i_s,i_s] + z**2*Vmod[i_x,i_x] + 2*z*Vmod[i_s,i_x]
            se_b = np.sqrt(v)
            res['hr_by_hfrs'][hval] = (float(np.exp(b_pt)), float(np.exp(b_pt-1.96*se_b)), float(np.exp(b_pt+1.96*se_b)))
    return res

def _info_matrix(an, Xv, beta, weights):
    """在给定 beta 处重算加权信息矩阵（供 delta 法用）。"""
    from wcox import _risk_sums
    t = np.asarray(an['time_28d'].values, float); d = np.asarray(an['event_28d'].values, float)
    w = np.asarray(weights, float)
    order = np.argsort(-t, kind='stable')
    ts, Xs, ds, ws = t[order], Xv[order].astype(float), d[order], w[order]
    eta = Xs @ beta; eta -= eta.max()
    theta = ws*np.exp(eta)
    ev_times = np.unique(ts[ds==1])
    risk = _risk_sums(ts, theta, Xs, ev_times)
    p = Xv.shape[1]
    Info = np.zeros((p,p))
    for tt in ev_times:
        ev_m = (ts==tt)&(ds==1)
        s0, s1, s2 = risk[tt]
        Wt = ws[ev_m].sum()
        xb = s1/s0
        Info += Wt*(s2/s0 - np.outer(xb, xb))
    return Info

def wkm_risk(df, t_horizon=28.0, wcol='ipcw_t'):
    dfa = df.sort_values('time_28d')
    S = 1.0
    for t in sorted(dfa['time_28d'].unique()):
        if t > t_horizon: break
        w_risk = dfa.loc[dfa['time_28d']>=t, wcol].sum()
        w_ev = dfa.loc[(dfa['time_28d']==t) & (dfa['event_28d']==1), wcol].sum()
        if w_risk>0:
            S *= (1 - w_ev/w_risk)
    return 1 - S

def evalue(hr):
    """E-value for HR>1 (or reciprocal if hr<1)."""
    rr = max(hr, 1.0/hr)
    ev = rr + np.sqrt(rr*(rr-1))
    return ev if hr>=1 else ev  # symmetric interpretation
