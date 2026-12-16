# -*- coding: utf-8 -*-
"""
Plan 1 TTE main analysis: clone-censor-weight
Arms: ultra-early VP (0-3h) vs early VP (3-6h) after NE>=0.25 ug/kg/min
Outcome: 28-day mortality. Effect modification by continuous HFRS.
"""
import pandas as pd, numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf

out = r"E:/WorkBuddy Data/output/sepsis_plan1"
c = pd.read_pickle(out + "/analytic_dataset.pkl")
c['zero_time'] = pd.to_datetime(c['zero_time'])

# ---------- 1. 构建克隆与删失时间 ----------
d = c[['subject_id','hadm_id','stay_id','zero_time','vp_delay_h','event_28d','time_28d',
       'anchor_age','gender','hfrs','charlson','infection_source','mv_pre','rrt',
       'sofa_total','lactate_max','map_min','creatinine_max','platelet_min','bili_total_max',
       'pf_ratio','gcs_min','pre_phenylephrine','pre_epinephrine','pre_dopamine','pre_dobutamine']].copy()
d['female'] = (d['gender']=='F').astype(int)

def censor_info(row, arm):
    """返回 (censor_time_h, adherent)。censor_time_h 为相对 zero_time 的小时数；adherent=1 表示整个窗口内依从。"""
    vpd = row['vp_delay_h']  # NaT-safe: NaN
    if arm == 'UE':
        if pd.notna(vpd) and vpd <= 3:
            return np.inf, 1
        return 3.0, 0
    else:  # E
        if pd.notna(vpd) and vpd <= 3:
            return max(vpd, 0.5), 0   # 提前启动即偏离，于启动时刻删失
        if pd.notna(vpd) and vpd <= 6:
            return np.inf, 1
        return 6.0, 0

rows = []
for _, r in d.iterrows():
    for arm in ['UE','E']:
        ct, adh = censor_info(r, arm)
        rows.append({'clone_id': f"{r['stay_id']}_{arm}", 'stay_id': r['stay_id'], 'arm': arm,
                     'censor_h': ct, 'adherent': adh, 'vp_delay_h': r['vp_delay_h'],
                     'event_28d': r['event_28d'], 'time_28d': r['time_28d']})
cl = pd.DataFrame(rows)
d = d.merge(cl[['stay_id','arm','censor_h','adherent','clone_id']], on='stay_id', how='left')
print("克隆行数:", len(d))

# ---------- 2. IPCW ----------
# 基线协变量标准化
d['hfrs_c'] = (d['hfrs'] - d['hfrs'].mean())/d['hfrs'].std()
d['age_c'] = (d['anchor_age']-75)/10
d['lactate_c'] = d['lactate_max'].fillna(d['lactate_max'].median())
d['map_c'] = d['map_min'].fillna(d['map_min'].median())
covars = "hfrs_c + age_c + female + sofa_total + lactate_c + map_c + charlson + mv_pre"

ipcw_list = []
# UE 臂：仅在 t=3h 删失；仅对 3h 时仍存活者建模
ue = d[d['arm']=='UE'].copy()
ue['alive_at_censor'] = ue['time_28d']*24 >= ue['censor_h']
ue['censored'] = ((ue['adherent']==0) & ue['alive_at_censor']).astype(int)
m_ue = smf.glm(f"censored ~ {covars}", data=ue[ue['alive_at_censor']], family=sm.families.Binomial()).fit()
ue['p_uncens'] = 1 - m_ue.predict(ue)
ue['ipcw'] = np.where(ue['censored']==1, 0.0, 1/ue['p_uncens'].clip(0.01))
print("UE臂 删失率:", ue['censored'].mean().round(3), " 权重: median %.2f p99 %.2f" % (ue['ipcw'].median(), ue['ipcw'].quantile(0.99)))

# E 臂：偏离时刻 = vp_delay(<=3h) 或 6h；逐小时离散风险 + 6h 终末删失
e = d[d['arm']=='E'].copy()
# 离散化删失小时（上限6）
e['censor_hour_disc'] = np.where(np.isfinite(e['censor_h']), np.ceil(e['censor_h']).clip(1,6), np.inf)
# 人-时数据（小时 1..6），事件=该小时被删失；死亡者优先退出（死亡非删失）
pp_rows = []
for _, r in e.iterrows():
    death_h = r['time_28d']*24 if r['event_28d']==1 else np.inf
    max_h = 6
    for h in range(1, max_h+1):
        if h > death_h:   # 死亡后不再面临删失
            break
        if h > r['censor_hour_disc']:  # 已删失
            break
        ev = 1 if (r['censor_hour_disc']==h and r['adherent']==0) else 0
        pp_rows.append({'stay_id':r['stay_id'],'hour':h,'cens_ev':ev,
                        'hfrs_c':r['hfrs_c'],'age_c':r['age_c'],'female':r['female'],
                        'sofa_total':r['sofa_total'],'lactate_c':r['lactate_c'],'map_c':r['map_c'],
                        'charlson':r['charlson'],'mv_pre':r['mv_pre'],'infection_source':r['infection_source']})
pp = pd.DataFrame(pp_rows)
m_e = smf.glm(f"cens_ev ~ {covars} + C(hour)", data=pp, family=sm.families.Binomial()).fit()
# 每个 stay 的累积未删失概率
pp['p'] = m_e.predict(pp)
pp['surv_c'] = 1 - pp['p']
cum = pp.sort_values(['stay_id','hour']).groupby('stay_id')['surv_c'].prod()  # 用最后可及小时的累积概率
# 个体层面的累积概率 = 其经历过的最后一个小时的累积
last_hour = pp.groupby('stay_id')['hour'].max()
cumprob = []
for sid in e['stay_id']:
    g = pp[pp['stay_id']==sid]
    cumprob.append((1-g['p']).prod())
e['cumprob'] = cumprob
e['censored'] = (e['adherent']==0).astype(int)
e['ipcw'] = np.where(e['censored']==1, 0.0, 1/e['cumprob'].clip(0.01))
print("E臂 删失率:", e['censored'].mean().round(3), " 权重: median %.2f p99 %.2f" % (e['ipcw'].median(), e['ipcw'].quantile(0.99)))

dd = pd.concat([ue, e])
# 权重截断 p99
cap = dd.loc[dd['ipcw']>0,'ipcw'].quantile(0.99)
dd['ipcw_t'] = dd['ipcw'].clip(upper=cap)
print("权重截断于 p99 =", round(cap,2))

# ---------- 3. 结局模型：加权 Cox（PHReg, 稳健SE按stay聚类）----------
from statsmodels.duration.hazard_regression import PHReg
dd['strategy_ue'] = (dd['arm']=='UE').astype(int)
an = dd[dd['ipcw']>0].copy()
print("\n进入结局模型的依从克隆: UE %d, E %d" % ((an['arm']=='UE').sum(), (an['arm']=='E').sum()))

# 主效应模型
X = an[['strategy_ue','hfrs_c','age_c','female','sofa_total','lactate_c','map_c','charlson','mv_pre']]
X = pd.get_dummies(an[['infection_source']], drop_first=True).join(X)
X = X.astype(float)
m1 = PHReg(an['time_28d'], X, status=an['event_28d'], weights=an['ipcw_t']).fit(groups=an['stay_id'])
ix = list(X.columns).index('strategy_ue')
hr_ue = np.exp(m1.params[ix])
se = m1.bse[ix]
print("\n=== 主效应（未分层）===")
print("超早期 vs 早期 VP: HR = %.3f (95%%CI %.3f-%.3f)" % (hr_ue, np.exp(np.log(hr_ue)-1.96*se), np.exp(np.log(hr_ue)+1.96*se)))

# 交互模型
an['ue_x_hfrs'] = an['strategy_ue']*an['hfrs_c']
X2 = an[['strategy_ue','hfrs_c','ue_x_hfrs','age_c','female','sofa_total','lactate_c','map_c','charlson','mv_pre']]
X2 = pd.get_dummies(an[['infection_source']], drop_first=True).join(X2)
X2 = X2.astype(float)
m2 = PHReg(an['time_28d'], X2, status=an['event_28d'], weights=an['ipcw_t']).fit(groups=an['stay_id'])
cols2 = list(X2.columns)
i_s, i_h, i_x = cols2.index('strategy_ue'), cols2.index('hfrs_c'), cols2.index('ue_x_hfrs')
b_int = m2.params[i_x]; se_int = m2.bse[i_x]
from scipy import stats
p_int = 2*(1-stats.norm.cdf(abs(b_int/se_int)))
print("\n=== 交互（连续HFRS × 策略）===")
print("交互项 HR = %.3f (95%%CI %.3f-%.3f), P = %.4f" % (np.exp(b_int), np.exp(b_int-1.96*se_int), np.exp(b_int+1.96*se_int), p_int))
print("含义：HFRS 每升高 1 SD（%.1f 分），超早期策略的 HR 乘以 %.3f" % (d['hfrs'].std(), np.exp(b_int)))

# 各 HFRS 水平的 HR
cov = pd.DataFrame(m2.cov_params(), index=cols2, columns=cols2)
for q_name, hval in [('HFRS 5 (低)',5),('HFRS 14 (中)',14),('HFRS 25 (高)',25)]:
    z = (hval - d['hfrs'].mean())/d['hfrs'].std()
    b = m2.params[i_s] + b_int*z
    v = cov.loc['strategy_ue','strategy_ue'] + z**2*cov.loc['ue_x_hfrs','ue_x_hfrs'] + 2*z*cov.loc['strategy_ue','ue_x_hfrs']
    se_b = np.sqrt(v)
    print("  %s: HR = %.3f (%.3f-%.3f)" % (q_name, np.exp(b), np.exp(b-1.96*se_b), np.exp(b+1.96*se_b)))

# ---------- 4. 加权 28 天累积死亡风险（加权 KM） ----------
def wkm_risk(df, t_horizon=28.0):
    """加权 Kaplan-Meier，返回 t_horizon 天的累积死亡风险"""
    dfa = df.sort_values('time_28d')
    S = 1.0
    t_prev = 0.0
    for t in sorted(dfa['time_28d'].unique()):
        if t > t_horizon: break
        atrisk = dfa[dfa['time_28d']>=t]
        w_risk = atrisk['ipcw_t'].sum()
        ev = dfa[(dfa['time_28d']==t) & (dfa['event_28d']==1)]
        w_ev = ev['ipcw_t'].sum()
        if w_risk>0:
            S *= (1 - w_ev/w_risk)
    return 1 - S

r_ue = wkm_risk(an[an['arm']=='UE'])
r_e = wkm_risk(an[an['arm']=='E'])
print("\n=== 加权28天死亡风险 ===")
print("超早期: %.1f%%  早期: %.1f%%  RD = %.1f pp" % (r_ue*100, r_e*100, (r_ue-r_e)*100))

# ---------- 5. 按 HFRS 二分的亚组（描述性） ----------
an['hfrs_high'] = (an['hfrs']>=15).astype(int)
for lab, sub in [('HFRS<15', an[an['hfrs_high']==0]), ('HFRS>=15', an[an['hfrs_high']==1])]:
    if sub['arm'].nunique()<2: continue
    Xu = sub[['strategy_ue','age_c','female','sofa_total','lactate_c','map_c','charlson','mv_pre']]
    Xu = pd.get_dummies(sub[['infection_source']], drop_first=True).join(Xu)
    Xu = Xu.astype(float)
    try:
        ms = PHReg(sub['time_28d'], Xu, status=sub['event_28d'], weights=sub['ipcw_t']).fit(groups=sub['stay_id'])
        ixs = list(Xu.columns).index('strategy_ue')
        hr = np.exp(ms.params[ixs]); se2 = ms.bse[ixs]
        print("%s (n=%d): HR = %.3f (%.3f-%.3f)" % (lab, len(sub), hr, np.exp(np.log(hr)-1.96*se2), np.exp(np.log(hr)+1.96*se2)))
    except Exception as ex:
        print(lab, "模型失败:", ex)

an.to_pickle(out+"/analysis_ready.pkl")
print("\nsaved analysis_ready.pkl")
