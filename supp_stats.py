# -*- coding: utf-8 -*-
"""补充材料统计：权重分布、依从率、加权KM绝对风险、缺失率（点估计，双库）。"""
import pandas as pd, numpy as np, sys, json, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, r"E:/WorkBuddy Data/output/sepsis_plan1")
from tte_core import ccw_pipeline, wkm_risk

out = r"E:/WorkBuddy Data/output/sepsis_plan1"
res = {}

for tag, path in [('MIMIC', out+"/analytic_dataset.pkl"), ('eICU', out+"/eicu_analytic.pkl")]:
    c = pd.read_pickle(path)
    n = len(c)

    # ---- 1. 依从率/启动时间分布（患者级） ----
    vpd = c['vp_delay_h']
    adh = {
        'n_total': int(n),
        'vp_0_3h': int((vpd <= 3).sum()),
        'vp_3_12h': int(((vpd > 3) & (vpd <= 12)).sum()),
        'vp_gt12h': int((vpd > 12).sum()),
        'vp_never': int(vpd.isna().sum()),
    }
    for k in ['vp_0_3h','vp_3_12h','vp_gt12h','vp_never']:
        adh[k+'_pct'] = round(100*adh[k]/n, 1)

    # ---- 2. 缺失率 ----
    miss = {}
    for v in ['lactate_max','map_min','sofa_total','hfrs','charlson','anchor_age','mv_pre']:
        miss[v] = round(100*c[v].isna().mean(), 1)

    # ---- 3. 重跑主分析管线拿权重 ----
    an, diag = ccw_pipeline(c, w_early=3.0, w_late=12.0, min_cohort_note=tag, verbose=False)
    wstat = {}
    for arm in ['UE','E']:
        sub = an[an['arm']==arm]
        w_raw = sub['ipcw'].values   # 截断前（>0 部分）
        w_tr  = sub['ipcw_t'].values # 截断后
        ess = lambda w: float((w.sum()**2)/np.sum(w**2))
        wstat[arm] = {
            'n_clones': int(len(sub)),
            'raw_mean': round(float(w_raw.mean()),2), 'raw_sd': round(float(w_raw.std()),2),
            'raw_min': round(float(w_raw.min()),2), 'raw_median': round(float(np.median(w_raw)),2),
            'raw_p99': round(float(np.quantile(w_raw,0.99)),2), 'raw_max': round(float(w_raw.max()),2),
            'trunc_max': round(float(w_tr.max()),2),
            'ess_raw': round(ess(w_raw),0), 'ess_trunc': round(ess(w_tr),0),
            'ess_pct_trunc': round(100*ess(w_tr)/len(sub),1),
        }
    wstat['censor_rate_UE'] = round(100*diag['cens_ue'],1)
    wstat['censor_rate_E'] = round(100*diag['cens_e'],1)
    wstat['cap_p99'] = round(diag['w_p99'],2)

    # ---- 4. 加权 KM 28 天（另加 7 天、14 天）绝对风险 ----
    risks = {}
    for arm in ['UE','E']:
        sub = an[an['arm']==arm]
        risks[arm] = {f'risk_{h}d': round(100*wkm_risk(sub, t_horizon=float(h)),1) for h in [7,14,28]}
    risks['RD_28d_pp'] = round(risks['UE']['risk_28d'] - risks['E']['risk_28d'], 1)
    risks['RD_7d_pp'] = round(risks['UE']['risk_7d'] - risks['E']['risk_7d'], 1)
    risks['RD_14d_pp'] = round(risks['UE']['risk_14d'] - risks['E']['risk_14d'], 1)

    # 粗（未加权）28天死亡率，供对照
    crude = {'UE': round(100*c.loc[c['vp_delay_h']<=3,'event_28d'].mean(),1),
             'E': round(100*c.loc[(c['vp_delay_h']>3)&(c['vp_delay_h']<=12),'event_28d'].mean(),1)}

    res[tag] = {'adherence': adh, 'missingness_pct': miss, 'weights': wstat,
                'weighted_risk': risks, 'crude_28d_mort': crude}

with open(out+"/supplementary_stats.json","w") as f:
    json.dump(res, f, indent=2, ensure_ascii=False)
print(json.dumps(res, indent=2, ensure_ascii=False))
print("saved supplementary_stats.json")
