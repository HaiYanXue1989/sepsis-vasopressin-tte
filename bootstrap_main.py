# -*- coding: utf-8 -*-
"""全管线 cluster bootstrap（stay 级重抽样，含删失模型重估），200 次，双库。
向量化克隆以控制运行时间。输出 percentile 95% CI。"""
import pandas as pd, numpy as np, sys, json, time, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, r"E:/WorkBuddy Data/output/sepsis_plan1")
import statsmodels.api as sm
from wcox import wcox

out = r"E:/WorkBuddy Data/output/sepsis_plan1"
W_EARLY, W_LATE = 3.0, 12.0
B = 200
rng = np.random.default_rng(20261215)

COV = ['hfrs_c','age_c','female','sofa_total','lactate_c','map_c','charlson','mv_pre']

def prep(df):
    d = df.copy()
    d['female'] = (d['gender']=='F').astype(int)
    d['hfrs_c'] = (d['hfrs']-d['hfrs'].mean())/d['hfrs'].std()
    d['age_c'] = (d['anchor_age']-75)/10
    d['lactate_c'] = d['lactate_max'].fillna(d['lactate_max'].median())
    d['map_c'] = d['map_min'].fillna(d['map_min'].median())
    return d.reset_index(drop=True)

def _wkm(t, ev, w, horizon=28.0):
    order = np.argsort(t)
    ts, es, ws = t[order], ev[order], w[order]
    S = 1.0
    for ut in np.unique(ts):
        if ut > horizon: break
        risk = ws[ts>=ut].sum()
        evw = ws[(ts==ut)&(es==1)].sum()
        if risk>0: S *= (1 - evw/risk)
    return 1 - S

def one_estimate(d):
    """d: (可能经重抽样的) 患者级数据。返回 (主效应 logHR, 加权KM 28d RD)。失败返回 (nan, nan)。"""
    n = len(d)
    vpd = d['vp_delay_h'].values
    # --- 向量化克隆 ---
    # UE 臂: 依从 = vpd<=3; 删失时刻=3（不依从者）
    ue_adh = np.where(pd.notna(vpd) & (vpd<=W_EARLY), 1, 0)
    ue_ct  = np.where(ue_adh==1, np.inf, W_EARLY)
    # E 臂: 提前(vpd<=3) -> 在 vpd 删失; 3<vpd<=12 -> 依从; 否则 12h 删失
    e_adh = np.where(pd.notna(vpd) & (vpd>W_EARLY) & (vpd<=W_LATE), 1, 0)
    e_ct  = np.where(pd.notna(vpd) & (vpd<=W_EARLY), np.maximum(vpd,0.5),
                     np.where(e_adh==1, np.inf, W_LATE))
    # --- UE 删失模型（风险集=3h存活） ---
    alive3 = d['time_28d'].values*24 >= W_EARLY
    cens_ue = ((ue_adh==0) & alive3).astype(float)
    Xc = sm.add_constant(d[COV].values)
    try:
        mu = sm.GLM(cens_ue[alive3], Xc[alive3], family=sm.families.Binomial()).fit()
        p_cens = mu.predict(Xc)
    except Exception:
        return np.nan, np.nan
    p_uncens_ue = np.clip(1-p_cens, 0.01, 1)
    # 仅当删失(3h未启动)先于死亡才置0；3h前死亡者结局可观测，须保留
    truly_cens_ue = (ue_adh==0) & alive3
    w_ue = np.where(truly_cens_ue, 0.0, 1.0/p_uncens_ue)
    # --- E 臂逐小时删失模型 ---
    wl = int(W_LATE)
    death_h = np.where(d['event_28d'].values==1, d['time_28d'].values*24, np.inf)
    e_ct_disc = np.where(np.isfinite(e_ct), np.ceil(e_ct).clip(1,wl), np.inf)
    Xcov = d[COV].values  # 循环外只取一次（pandas 逐行取值是主要瓶颈）
    rows_sid, rows_h, rows_ev, rows_X = [], [], [], []
    for i in range(n):
        dh = death_h[i]; cd = e_ct_disc[i]
        for h in range(1, wl+1):
            if h > dh or h > cd: break
            rows_sid.append(i); rows_h.append(h)
            rows_ev.append(1.0 if (cd==h and e_adh[i]==0) else 0.0)
            rows_X.append(Xcov[i])
    if len(rows_ev)==0: return np.nan, np.nan
    Xe = np.column_stack([np.ones(len(rows_ev)), np.array(rows_X), np.eye(wl)[np.array(rows_h)-1][:,1:]])
    try:
        me = sm.GLM(np.array(rows_ev), Xe, family=sm.families.Binomial()).fit()
        pp = me.predict(Xe)
    except Exception:
        return np.nan, np.nan
    df_pp = pd.DataFrame({'i': rows_sid, 'p': pp})
    cumprob = df_pp.groupby('i')['p'].apply(lambda s: (1-s).prod())
    cp = np.ones(n); cp[cumprob.index.values] = cumprob.values
    # 修复：仅当删失先于死亡才置权重0；死亡先于删失者保留并加权
    truly_cens_e = (e_adh==0) & (e_ct <= death_h)
    w_e = np.where(truly_cens_e, 0.0, 1/np.clip(cp,0.01,1))
    # --- 合并、截断 ---
    arms = np.concatenate([np.ones(n,int), np.zeros(n,int)])  # 1=UE（直接输出 UE vs E）
    ww = np.concatenate([w_ue, w_e])
    keep = ww > 0
    cap = np.quantile(ww[keep], 0.99) if keep.any() else 1
    ww = np.minimum(ww, cap)
    dd = pd.concat([d, d], ignore_index=True)
    tt = dd['time_28d'].values; ev = dd['event_28d'].values
    Xo = np.column_stack([arms, dd[COV].values,
                          pd.get_dummies(dd['infection_source'], drop_first=True).values.astype(float)])
    grp = np.arange(2*n) % n  # 同一患者两个克隆同组
    # 加权 KM 28 天绝对风险与 RD
    m_ue = (arms==1)&keep; m_ea = (arms==0)&keep
    r_ue = _wkm(tt[m_ue], ev[m_ue], ww[m_ue]) if m_ue.sum()>=10 else np.nan
    r_ea = _wkm(tt[m_ea], ev[m_ea], ww[m_ea]) if m_ea.sum()>=10 else np.nan
    rd = r_ue - r_ea
    try:
        m = wcox(tt[keep], ev[keep], Xo[keep], weights=ww[keep], cluster=grp[keep],
                 compute_se=False)
        return m['beta'][0], rd
    except Exception:
        return np.nan, np.nan

results = {}
for tag, path in [('MIMIC', out+"/analytic_dataset.pkl"), ('eICU', out+"/eicu_analytic.pkl")]:
    d0 = prep(pd.read_pickle(path))
    # 点估计（原样本）
    b0, rd0 = one_estimate(d0)
    boots, boots_rd = [], []
    t0 = time.time()
    n = len(d0)
    for b in range(B):
        idx = rng.integers(0, n, n)
        est, rd = one_estimate(d0.iloc[idx].reset_index(drop=True))
        if np.isfinite(est): boots.append(est)
        if np.isfinite(rd): boots_rd.append(rd)
        if (b+1) % 25 == 0:
            print(f"{tag}: {b+1}/{B} done, {time.time()-t0:.0f}s, HR={np.exp(b0):.3f}", flush=True)
    boots = np.array(boots); boots_rd = np.array(boots_rd)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    rlo, rhi = np.percentile(boots_rd, [2.5, 97.5])
    results[tag] = {'hr': float(np.exp(b0)), 'lo': float(np.exp(lo)), 'hi': float(np.exp(hi)),
                    'n_boot': int(len(boots)),
                    'RD_pp': float(100*rd0), 'RD_lo': float(100*rlo), 'RD_hi': float(100*rhi),
                    'note': '方向：UE(0-3h) vs E(3-12h)，已含E臂早期死亡修复'}
    print(f"=== {tag} bootstrap: HR {np.exp(b0):.3f} ({np.exp(lo):.3f}-{np.exp(hi):.3f}); "
          f"RD {100*rd0:.1f}pp ({100*rlo:.1f} to {100*rhi:.1f}), {len(boots)} 成功 ===", flush=True)

with open(out+"/bootstrap_results.json","w") as f:
    json.dump(results, f, indent=2)
print("saved bootstrap_results.json")
