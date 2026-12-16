# -*- coding: utf-8 -*-
"""更新图表：新对照森林图 + 敏感性稳健性图（双库），600dpi"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np, json
from matplotlib.ticker import NullFormatter

out = r"E:/WorkBuddy Data/output/sepsis_plan1"
plt.rcParams.update({'font.size': 10, 'font.family': 'DejaVu Sans', 'axes.linewidth': 0.8})
sens = json.load(open(out+"/contrast_3v12_sensitivity.json"))
meta12 = json.load(open(out+"/contrast_3v12_results.json"))

def get(tag): 
    r = sens[tag]['r'] if 'r' in sens[tag] else sens[tag]
    return r['hr'], r['hr_lo'], r['hr_hi']

# ---------- Figure 1: 新对照森林图 ----------
fig, ax = plt.subplots(figsize=(7.6, 3.4))
mm = meta12['MIMIC']['main']; ee = meta12['eICU']['main']; mp = meta12['meta']
rows = [('MIMIC-IV (n=1,831)', [mm['hr'], mm['hr_lo'], mm['hr_hi']], False),
        ('eICU-CRD (n=2,289)', [ee['hr'], ee['hr_lo'], ee['hr_hi']], False),
        ('Pooled (random effects)', [mp['hr'], mp['lo'], mp['hi']], True)]
ys = np.arange(len(rows), 0, -1).astype(float)
for y, (lab, v, pooled) in zip(ys, rows):
    hr, lo, hi = v
    if pooled:
        ax.fill([lo, hr, hi, hr], [y, y+0.26, y, y-0.26], color='#2980b9', alpha=0.9)
        txt = f"{hr:.2f} ({lo:.2f}\u2013{hi:.2f}); I\u00b2 = {mp['I2']:.0f}%"
        fw = 'bold'
    else:
        ax.plot([lo, hi], [y, y], '-', color='#2c3e50', lw=1.5)
        ax.plot(hr, y, 's', color='#c0392b', markersize=9)
        txt = f"{hr:.2f} ({lo:.2f}\u2013{hi:.2f})"
        fw = 'normal'
    ax.text(2.45, y, txt, va='center', fontsize=9.5, fontweight=fw, clip_on=False)
ax.axvline(1.0, color='#7f8c8d', ls='--', lw=0.9)
ax.set_xscale('log'); ax.set_xlim(0.6, 2.4)
ax.set_xticks([0.67, 1.0, 1.5, 2.0]); ax.set_xticklabels(['0.67','1.00','1.50','2.00'])
ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows], fontsize=9.5)
ax.set_ylim(0.4, 4.0)
ax.set_xlabel('Hazard ratio for 28-day mortality\n(ultra-early vasopressin 0\u20133 h vs deferred initiation, grace period 12 h)')
ax.text(0.68, 3.8, 'Favours ultra-early', fontsize=8.5, color='#555')
ax.text(1.75, 3.8, 'Favours deferral', fontsize=8.5, color='#555')
ax.spines[['top','right']].set_visible(False)
plt.tight_layout(); plt.subplots_adjust(right=0.60, left=0.24)
plt.savefig(out+"/fig1_forest.tiff", dpi=600, pil_kwargs={'compression':'tiff_lzw'})
plt.savefig(out+"/fig1_forest.png", dpi=600)
plt.close()
print("fig1 updated")

# ---------- Figure 2: 敏感性稳健性图（双库点估计+CI）----------
fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0))
panels = [
    ('MIMIC-IV', [('Primary (0\u20133 h vs 3\u201312 h)', get('main')),
                  ('Wider grace period (3\u201324 h)', get('window_3_24')),
                  ('Complete case', get('complete_case')),
                  ('ICD-10 era only', get('icd10_era')),
                  ('Unweighted', (sens['unweighted']['r']['hr'], sens['unweighted']['r']['hr_lo'], sens['unweighted']['r']['hr_hi'])),
                  ('24-h landmark', get('landmark24h'))]),
    ('eICU-CRD', [('Primary (0\u20133 h vs 3\u201312 h)', get('eICU_main')),
                  ('24-h landmark', get('eICU_landmark24h'))]),
]
for ax, (title, items) in zip(axes, panels):
    ys = np.arange(len(items), 0, -1)
    for y, (lab, (hr, lo, hi)) in zip(ys, items):
        col = '#2980b9' if 'landmark' in lab.lower() else '#c0392b'
        ax.plot([lo, hi], [y, y], '-', color=col, lw=1.5)
        ax.plot(hr, y, 'o', color=col, markersize=7)
        ax.text(2.6, y, f"{hr:.2f} ({lo:.2f}\u2013{hi:.2f})", va='center', fontsize=8.5, clip_on=False)
    ax.axvline(1.0, color='#7f8c8d', ls='--', lw=0.9)
    ax.set_xscale('log'); ax.set_xlim(0.5, 2.4)
    ax.set_xticks([0.5, 0.67, 1.0, 1.5, 2.0])
    ax.set_xticklabels(['0.50','0.67','1.00','1.50','2.00'], fontsize=8.5)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(ys); ax.set_yticklabels([i[0] for i in items], fontsize=9)
    ax.set_title(title, fontsize=11)
    ax.spines[['top','right']].set_visible(False)
axes[0].set_xlabel('Hazard ratio for 28-day mortality')
axes[1].set_xlabel('Hazard ratio for 28-day mortality')
fig.suptitle('Robustness across sensitivity analyses (blue = 24-h landmark)', fontsize=10, y=0.98)
plt.tight_layout(); plt.subplots_adjust(right=0.80)
plt.savefig(out+"/fig2_robustness.tiff", dpi=600, pil_kwargs={'compression':'tiff_lzw'})
plt.savefig(out+"/fig2_robustness.png", dpi=600)
plt.close()
print("fig2 updated (robustness)")

# 原 HFRS 曲线降级为附图（文件已存在 fig2_interaction.*）→ 重命名
import shutil, os
if os.path.exists(out+"/fig2_interaction.tiff"):
    shutil.copy(out+"/fig2_interaction.tiff", out+"/figS1_hfrs_interaction.tiff")
    shutil.copy(out+"/fig2_interaction.png", out+"/figS1_hfrs_interaction.png")
    print("figS1 archived")
