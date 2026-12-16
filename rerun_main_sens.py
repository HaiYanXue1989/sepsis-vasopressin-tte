# -*- coding: utf-8 -*-
"""E臂删失修复后的全链路重跑：主分析(3v12, 双库) + 敏感性 + 分段HR + meta。
输出结构与旧版 JSON 完全一致，保证下游绘图/报告脚本兼容。"""
import pandas as pd, numpy as np, sys, json, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, r"E:/WorkBuddy Data/output/sepsis_plan1")
from tte_core import ccw_pipeline, fit_main

out = r"E:/WorkBuddy Data/output/sepsis_plan1"

def meta_dl(hr1, lo1, hi1, hr2, lo2, hi2):
    """DerSimonian-Laird 随机效应合并 logHR。"""
    y = np.array([np.log(hr1), np.log(hr2)])
    v = np.array([((np.log(hi1)-np.log(lo1))/(2*1.96))**2,
                  ((np.log(hi2)-np.log(lo2))/(2*1.96))**2])
    w = 1/v
    yF = (w*y).sum()/w.sum()
    Q = (w*(y-yF)**2).sum()
    k = 2
    C = w.sum() - (w**2).sum()/w.sum()
    tau2 = max(0.0, (Q-(k-1))/C)
    wr = 1/(v+tau2)
    yR = (wr*y).sum()/wr.sum()
    seR = np.sqrt(1/wr.sum())
    I2 = max(0.0, (Q-(k-1))/Q)*100 if Q>0 else 0.0
    return {'hr': float(np.exp(yR)), 'lo': float(np.exp(yR-1.96*seR)),
            'hi': float(np.exp(yR+1.96*seR)), 'I2': float(I2)}

def pack(an, diag):
    return {'main': fit_main(an), 'diag': diag}

cm = pd.read_pickle(out+"/analytic_dataset.pkl")
ce = pd.read_pickle(out+"/eicu_analytic.pkl")

# ---------- 主分析 ----------
print("="*60); print("主分析 0-3h vs 3-12h"); print("="*60)
anm, dm = ccw_pipeline(cm, 3.0, 12.0, "MIMIC main")
ane, de = ccw_pipeline(ce, 3.0, 12.0, "eICU main")
rm, re_ = pack(anm, dm), pack(ane, de)
print("MIMIC: HR %.3f (%.3f-%.3f) 交互P=%.3f | nUE=%d nE=%d 删失E=%.2f" % (
    rm['main']['hr'], rm['main']['hr_lo'], rm['main']['hr_hi'], rm['main']['int_p'],
    dm['n_ue'], dm['n_e'], dm['cens_e']))
print("eICU : HR %.3f (%.3f-%.3f) 交互P=%.3f | nUE=%d nE=%d 删失E=%.2f" % (
    re_['main']['hr'], re_['main']['hr_lo'], re_['main']['hr_hi'], re_['main']['int_p'],
    de['n_ue'], de['n_e'], de['cens_e']))
meta = meta_dl(rm['main']['hr'], rm['main']['hr_lo'], rm['main']['hr_hi'],
               re_['main']['hr'], re_['main']['hr_lo'], re_['main']['hr_hi'])
print("meta : HR %.3f (%.3f-%.3f) I2=%.1f" % (meta['hr'], meta['lo'], meta['hi'], meta['I2']))

main_out = {'MIMIC': rm, 'eICU': re_, 'meta': meta}
with open(out+"/contrast_3v12_results.json","w") as f:
    json.dump(main_out, f, indent=2)

# ---------- 敏感性分析（沿用旧 JSON 键名） ----------
sens = {'main': rm}
print("\n--- landmark 24h ---")
c2 = cm[~((cm['event_28d']==1) & (cm['time_28d']<1.0))].copy()
an2, d2 = ccw_pipeline(c2, 3.0, 12.0, "MIMIC landmark24h")
sens['landmark24h'] = pack(an2, d2)
print("MIMIC landmark24h: HR %.3f (%.3f-%.3f)" % tuple(map(sens['landmark24h']['main'].get, ['hr','hr_lo','hr_hi'])))

print("\n--- complete-case ---")
c3 = cm.dropna(subset=['map_min','lactate_max']).copy()
an3, d3 = ccw_pipeline(c3, 3.0, 12.0, "MIMIC complete-case")
sens['complete_case'] = pack(an3, d3)
print("MIMIC complete-case: HR %.3f (%.3f-%.3f)" % tuple(map(sens['complete_case']['main'].get, ['hr','hr_lo','hr_hi'])))

print("\n--- unweighted ---")
an4 = anm.copy(); an4['ipcw_t'] = 1.0
sens['unweighted'] = {'r': fit_main(an4)}
print("MIMIC unweighted: HR %.3f (%.3f-%.3f)" % tuple(map(sens['unweighted']['r'].get, ['hr','hr_lo','hr_hi'])))

print("\n--- ICD-10 era ---")
base = r"E:/个人文件/论文数据库/mimic数据库/mimic-iv-3.1/mimic-iv-3.1"
dxv = pd.read_csv(base+"/hosp/diagnoses_icd.csv.gz", usecols=['hadm_id','icd_version'])
v10 = set(dxv.loc[dxv['icd_version']==10, 'hadm_id'])
c5 = cm[cm['hadm_id'].isin(v10)].copy()
an5, d5 = ccw_pipeline(c5, 3.0, 12.0, "MIMIC ICD-10 era")
sens['icd10_era'] = pack(an5, d5)
print("MIMIC ICD-10: HR %.3f (%.3f-%.3f)" % tuple(map(sens['icd10_era']['main'].get, ['hr','hr_lo','hr_hi'])))

print("\n--- window 3-24h ---")
an6, d6 = ccw_pipeline(cm, 3.0, 24.0, "MIMIC window 3-24")
sens['window_3_24'] = pack(an6, d6)
print("MIMIC 3-24h: HR %.3f (%.3f-%.3f)" % tuple(map(sens['window_3_24']['main'].get, ['hr','hr_lo','hr_hi'])))

print("\n--- eICU main / landmark ---")
sens['eICU_main'] = re_
c2e = ce[~((ce['event_28d']==1) & (ce['time_28d']<1.0))].copy()
an2e, d2e = ccw_pipeline(c2e, 3.0, 12.0, "eICU landmark24h")
sens['eICU_landmark24h'] = pack(an2e, d2e)
print("eICU landmark24h: HR %.3f (%.3f-%.3f)" % tuple(map(sens['eICU_landmark24h']['main'].get, ['hr','hr_lo','hr_hi'])))

with open(out+"/contrast_3v12_sensitivity.json","w") as f:
    json.dump(sens, f, indent=2)
print("\nsaved contrast_3v12_results.json / contrast_3v12_sensitivity.json")
