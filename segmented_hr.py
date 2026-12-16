# -*- coding: utf-8 -*-
"""分段结局 HR：0-3天 vs 3-28天（新对照 0-3h vs 3-12h），双库"""
import pandas as pd, numpy as np, sys, json, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, r"E:/WorkBuddy Data/output/sepsis_plan1")
from tte_core import ccw_pipeline, _design, _info_matrix
from wcox import wcox

out = r"E:/WorkBuddy Data/output/sepsis_plan1"

def seg_hr(an, t_lo, t_hi):
    """窗口 [t_lo, t_hi) 天的分段 HR。t_lo=0 为早期段（窗口末删失）；t_lo>0 为 landmark 段。"""
    d = an.copy()
    if t_lo > 0:
        d = d[d['time_28d'] >= t_lo].copy()  # landmark：排除窗口前死亡/删失
    d['ev'] = ((d['event_28d']==1) & (d['time_28d'] >= t_lo) & (d['time_28d'] < t_hi)).astype(int)
    d['tt'] = d['time_28d'].clip(lower=max(t_lo, 0.01), upper=t_hi)
    d.loc[d['ev']==0, 'tt'] = t_hi
    X = _design(d)
    ix = list(X.columns).index('strategy_ue')
    m = wcox(d['tt'].values, d['ev'].values, X.values,
             weights=d['ipcw_t'].values, cluster=d['stay_id'].values)
    b, se = m['beta'][ix], m['se_robust'][ix]
    n_ev = int(d['ev'].sum())
    return np.exp(b), np.exp(b-1.96*se), np.exp(b+1.96*se), n_ev, len(d)

results = {}
for tag, path in [('MIMIC', out+"/analytic_dataset.pkl"), ('eICU', out+"/eicu_analytic.pkl")]:
    c = pd.read_pickle(path)
    an, _ = ccw_pipeline(c, 3.0, 12.0, f"{tag} seg", verbose=False)
    print(f"=== {tag} ===")
    results[tag] = {}
    for lab, lo, hi in [('0-1天', 0, 1), ('1-3天', 1, 3), ('3-7天', 3, 7), ('7-28天', 7, 28)]:
        hr, lo_, hi_, nev, n = seg_hr(an, lo, hi)
        results[tag][lab] = {'hr': float(hr), 'lo': float(lo_), 'hi': float(hi_), 'events': nev, 'n': n}
        print("  %s: HR = %.2f (%.2f-%.2f)  [事件 %d, n=%d]" % (lab, hr, lo_, hi_, nev, n))

with open(out+"/segmented_hr_results.json","w") as f:
    json.dump(results, f, indent=2)
print("saved segmented_hr_results.json")
