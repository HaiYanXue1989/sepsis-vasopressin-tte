# -*- coding: utf-8 -*-
"""Fig3 时间分层HR折线图（修复后数据），600dpi"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np, json

out = r"E:/WorkBuddy Data/output/sepsis_plan1"
plt.rcParams.update({'font.size': 10, 'font.family': 'DejaVu Sans', 'axes.linewidth': 0.8})
seg = json.load(open(out+"/segmented_hr_results.json"))
segs = ['0-1天','1-3天','3-7天','7-28天']
xlabs = ['Day 0–1','Day 1–3','Day 3–7','Day 7–28']
x = np.arange(4)

fig, ax = plt.subplots(figsize=(7.6, 4.2))
style = {'MIMIC': dict(color='#c0392b', marker='o', lab='MIMIC-IV', dx=-0.06),
         'eICU': dict(color='#2980b9', marker='s', lab='eICU-CRD', dx=0.06)}
for tag, st in style.items():
    hr = [seg[tag][s]['hr'] for s in segs]
    lo = [seg[tag][s]['lo'] for s in segs]
    hi = [seg[tag][s]['hi'] for s in segs]
    xs = x + st['dx']
    ax.errorbar(xs, hr, yerr=[np.array(hr)-np.array(lo), np.array(hi)-np.array(hr)],
                fmt=st['marker']+'-', color=st['color'], lw=1.8, markersize=8,
                capsize=4, elinewidth=1.4, label=st['lab'])
    for xi, v in zip(xs, hr):
        ax.annotate(f"{v:.2f}", (xi, v), textcoords='offset points',
                    xytext=(0, 12 if tag=='MIMIC' else -18), ha='center',
                    fontsize=9, color=st['color'])
ax.axhline(1.0, color='#7f8c8d', ls='--', lw=0.9)
ax.set_xticks(x); ax.set_xticklabels(xlabs)
ax.set_xlabel('Time from norepinephrine ≥ 0.25 μg/kg/min')
ax.set_ylabel('Hazard ratio for death\n(ultra-early vs deferred vasopressin)')
ax.set_ylim(0.3, 3.4)
ax.legend(frameon=False, loc='upper right')
ax.spines[['top','right']].set_visible(False)
# 注释
m01, e01 = seg['MIMIC']['0-1天'], seg['eICU']['0-1天']
ax.annotate(f"Early-harm signal\n(MIMIC {m01['hr']:.2f}, 95% CI {m01['lo']:.2f}–{m01['hi']:.2f})",
            xy=(0.0, m01['hr']), xytext=(0.55, 2.55), fontsize=8.5, style='italic',
            color='#c0392b', arrowprops=dict(arrowstyle='-', color='#c0392b', lw=0.7))
ax.text(2.0, 0.42, 'Neutral / protective trend\nafter day 1', fontsize=8.5,
        style='italic', color='#555', ha='center')
plt.tight_layout()
plt.savefig(out+"/fig3_segmented.tiff", dpi=600, pil_kwargs={'compression':'tiff_lzw'})
plt.savefig(out+"/fig3_segmented.png", dpi=600)
print("fig3 regenerated")
