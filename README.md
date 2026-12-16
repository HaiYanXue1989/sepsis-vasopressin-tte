# Ultra-early vs deferred vasopressin in older adults with septic shock

Analysis code for: **"Ultra-early versus deferred adjunctive vasopressin initiation in older adults with septic shock: a target trial emulation in MIMIC-IV and eICU-CRD"**

Pre-registered analysis plan: https://osf.io/f6gct

## Data access

This repository contains analysis code only — **no patient data**. The data are available to credentialed researchers from PhysioNet:

- MIMIC-IV v3.1: https://physionet.org/content/mimiciv/3.1/
- eICU-CRD v2.0: https://physionet.org/content/eicu-crd/2.0/

Access requires completion of the CITI "Data or Specimens Only Research" training and signature of the PhysioNet Data Use Agreement. Do not redistribute the data.

## Repository layout

| File | Role |
|---|---|
| `wcox.py` | Custom weighted Cox partial-likelihood estimator (Breslow ties, Newton–Raphson, cluster-robust sandwich SE). Written to retain full control over weighting and variance estimation; validated to reproduce standard unweighted estimates exactly and to respond correctly to weight perturbation on synthetic data. |
| `tte_core.py` | Clone–censor–weight pipeline: cloning into ultra-early (≤3 h) and deferred (3–12 h grace) strategies, hourly discrete-time censoring model (deferred arm) and single-timepoint model (ultra-early arm), 99th-percentile weight truncation, covariate-adjusted weighted Cox, weighted Kaplan–Meier risks. |
| `tte_main_analysis.py` | Primary analysis entry point. |
| `tte_sensitivity.py` | Pre-specified sensitivity analyses (24-h landmark, complete-case, unweighted, ICD-10 era, wider grace period, alternative windows, interaction). |
| `segmented_hr.py` | Time-segmented hazard ratios (day 0–1, 1–3, 3–7, 7–28). |
| `bootstrap_main.py` | 200 patient-level cluster bootstrap replications of the full pipeline (HR and weighted 28-day risk difference). |
| `rerun_main_sens.py` | Driver re-running primary + sensitivity analyses end-to-end. |
| `supp_stats.py` | Supplementary statistics: weight distributions, effective sample sizes, adherence tables, missingness, weighted absolute risks. |
| `make_figures_v2.py`, `make_fig3.py` | Figure generation. |

## Environment

- Python 3.13
- `pandas`, `numpy`, `statsmodels`, `duckdb` (2.0+), `matplotlib`, `scipy`

## Reproducibility notes

- Cohort construction requires local copies of MIMIC-IV v3.1 and eICU-CRD v2.0; paths are configured at the top of the cohort-build scripts.
- All randomness (bootstrap) uses fixed seeds recorded in the scripts.
- Intermediate analytic datasets (de-identified derived variables only) are produced as local `.pkl` files and are not part of this repository.

## License

MIT (code). The analysis plan is registered at https://osf.io/f6gct (CC-BY 4.0).
