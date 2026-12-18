# Under Pressure, Over Time — analysis code and data

Code, extracted data and analysis outputs for the systematic review and meta-analysis
*"Under Pressure, Over Time: A Systematic Review and Meta-Analysis of Chronic Psychological and
Physiological Stress, Executive Function, and Longitudinal Cognitive Decline Across Adulthood and Ageing"*
(PROSPERO CRD420261528835).

## Contents

| Folder | What is in it |
|---|---|
| `code/stress_cognition_meta_analysis.py` | The full analysis. It holds the data extracted from all 13 included studies (coefficient, SE or p, N, source page), converts each stress × time estimate to a partial correlation, pools each domain and runs every sensitivity analysis and figure. |
| `results/` | The output of the script: `effects.csv` (standardised effect for every outcome, Appendix Table A3), `pooled.csv` (pooled estimates and sensitivity analyses, Table 3 and Appendix Table A4), `by_stress_type.csv`, `leave_one_out_ef.csv` and `leave_one_out_ef_strict.csv` (Appendix Table A5). |
| `results/figures/` | Figures 2–5 of the manuscript and Figures A1–A3 of the appendix, at 300 dpi. |
| `jamovi/` | The independent reproduction of every pooled estimate in jamovi (MAJOR module, which uses the R package metafor): `.omv` project files, PDF output, and `jamovi_vs_python_agreement.csv` comparing the two. |

## How to run

Requires Python 3 with numpy, pandas, scipy and matplotlib.

```
pip install -r requirements.txt
python3 code/stress_cognition_meta_analysis.py --out results
```

The run prints every effect, pooled estimate and check, and ends with `Failed checks: 0`.
The optional `--pdf-text-dir` argument checks every extracted number against the text of the
source articles; those article texts are not included here because they are copyrighted.

## Methods in brief

1. Each reported stress × time estimate is converted to a t statistic (from B/SE, the p value or the 95% CI) and then to a partial correlation, r = t / sqrt(t² + df), with df ≈ N − 4. Negative r means faster decline with higher stress.
2. Independent strata of one cohort are combined by inverse-variance weighting (Paolillo et al.: men and women; Crook et al.: APOE groups). The MIDUS cohort is counted once (D'Amico et al. in the primary analysis, Chen et al. in a sensitivity analysis).
3. Each domain is pooled on the Fisher z scale with fixed-effect and REML random-effects models; the primary interval uses the Hartung–Knapp adjustment. Cochran's Q, I² and τ² are reported.
4. Sensitivity analyses: leave-one-out, alternative handling of strata and of MIDUS, Li et al. whole sample, Crook et al. added, word fluency in place of digit symbol for Estrella et al., exclusion of Li et al., and subgroups by type of stress measure.

The Python code was written with the assistance of Claude (Anthropic); every extracted value was checked against the source articles and all pooled estimates were reproduced independently in jamovi.

## Licence

Code: MIT License. Data and results: CC BY 4.0. See `LICENSE`.
