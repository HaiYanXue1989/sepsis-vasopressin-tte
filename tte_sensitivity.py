# -*- coding: utf-8 -*-
"""Plan 1 sensitivity analyses (MIMIC-IV)."""
import pandas as pd, numpy as np, sys, json, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, r"E:/WorkBuddy Data/output/sepsis_plan1")
from tte_core import ccw_pipeline, fit_main, wkm_risk, evalue

out = r"E:/WorkBuddy Data/output/sepsis_plan1"
c0 = pd.read_pickle(out + "/analytic_dataset.pkl")
results = {}

print("="*70)
print("S0 主分析复现（0-3h vs 3-6h）")
print("="*70)
an0, _ = ccw_pipeline(c0, 3.0, 6.0, "main")
r0 = fit_main(an0)
results['S0_main'] = r0
print("HR = %.3f (%.3f-%.3f) | 交互 HR/SD = %.3f (%.3f-%.3f) P=%.3f" % (
    r0['hr'], r0['hr_lo'], r0['hr_hi'], r0['int_hr'], r0['int_lo'], r0['int_hi'], r0['int_p']))
print("E-value(主效应点估计) = %.2f" % evalue(r0['hr']))
print("E-value(主效应CI下限, 朝无效侧) = %.2f" % (evalue(r0['hr_lo']) if r0['hr']>=1 else evalue(r0['hr_hi'])))

print()
print("="*70)
print("S1 替代时间窗：超早期 0-2h vs 早期 2-6h")
print("="*70)
an1, _ = ccw_pipeline(c0, 2.0, 6.0, "S1 0-2 vs 2-6")
r1 = fit_main(an1)
results['S1_window_2_6'] = r1
print("HR = %.3f (%.3f-%.3f) | 交互 HR/SD = %.3f P=%.3f" % (r1['hr'], r1['hr_lo'], r1['hr_hi'], r1['int_hr'], r1['int_p']))

print()
print("="*70)
print("S2 排除 zero time 后 24h 内死亡（landmark）")
print("="*70)
c2 = c0[~((c0['event_28d']==1) & (c0['time_28d']<1.0))].copy()
print("排除后 N =", len(c2))
an2, _ = ccw_pipeline(c2, 3.0, 6.0, "S2 landmark24h")
r2 = fit_main(an2)
results['S2_landmark24h'] = r2
print("HR = %.3f (%.3f-%.3f) | 交互 HR/SD = %.3f P=%.3f" % (r2['hr'], r2['hr_lo'], r2['hr_hi'], r2['int_hr'], r2['int_p']))

print()
print("="*70)
print("S3 完整病例（剔除 MAP/乳酸缺失）")
print("="*70)
c3 = c0.dropna(subset=['map_min','lactate_max']).copy()
print("完整病例 N =", len(c3))
an3, _ = ccw_pipeline(c3, 3.0, 6.0, "S3 complete-case")
r3 = fit_main(an3)
results['S3_complete_case'] = r3
print("HR = %.3f (%.3f-%.3f) | 交互 HR/SD = %.3f P=%.3f" % (r3['hr'], r3['hr_lo'], r3['hr_hi'], r3['int_hr'], r3['int_p']))

print()
print("="*70)
print("S4 未加权（仅克隆+删失，无IPCW）朴素对比")
print("="*70)
an4 = an0.copy()
an4['ipcw_t'] = 1.0
r4 = fit_main(an4)
results['S4_unweighted'] = r4
print("HR = %.3f (%.3f-%.3f) | 交互 HR/SD = %.3f P=%.3f" % (r4['hr'], r4['hr_lo'], r4['hr_hi'], r4['int_hr'], r4['int_p']))

print()
print("="*70)
print("S5 ICD-10 时代亚组（HFRS原生可算；MIMIC-IV v3.1 anchor_year已整体平移至2100+，按索引入院诊断的ICD版本划分）")
print("="*70)
base = r"E:/个人文件/论文数据库/mimic数据库/mimic-iv-3.1/mimic-iv-3.1"
dxv = pd.read_csv(base+"/hosp/diagnoses_icd.csv.gz", usecols=['hadm_id','icd_version'])
v10_hadm = set(dxv.loc[dxv['icd_version']==10, 'hadm_id'])
c5 = c0[c0['hadm_id'].isin(v10_hadm)].copy()
print("ICD-10 时代 N =", len(c5))
an5, _ = ccw_pipeline(c5, 3.0, 6.0, "S5 ICD-10 era")
r5 = fit_main(an5)
results['S5_icd10_era'] = r5
print("HR = %.3f (%.3f-%.3f) | 交互 HR/SD = %.3f P=%.3f" % (r5['hr'], r5['hr_lo'], r5['hr_hi'], r5['int_hr'], r5['int_p']))

with open(out+"/sensitivity_results.json","w") as f:
    json.dump(results, f, indent=2)
print()
print("saved sensitivity_results.json")
