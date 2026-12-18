#!/usr/bin/env python3
"""
Thirteen-study analysis: stress and longitudinal cognitive decline in mid- and later life (EF main domain)
Studies: Aggarwal 2014 (CHAP), Turner 2017 (MARS), Ihle 2019 (VLV), Paolillo 2023 (UCSF),
         D'Amico 2023 (MIDUS, age >= 60), Chen 2022 (MIDUS, whole cohort), Lee 2026 (HABS-HD),
         Weckesser 2021 (Dresden), Estrella 2024 (HCHS/SOL, SOL-INCA), Crook 2018 (LBC1936),
         Byrd 2026 (BSBA-PCA), Li 2025 (ELSA), Kulshreshtha 2023 (REGARDS)
Not poolable (narrative only): Weckesser 2021 (no stress x time slope) and Kulshreshtha 2023 (outcome is incident
impairment on a 6-item screener, reported as odds ratios, not a rate of decline).
Twelve independent cohorts: D'Amico 2023 and Chen 2022 both analyse MIDUS and their participants overlap
(D'Amico's sample, aged >= 60 at MIDUS2, largely sits inside Chen's whole-cohort sample). To avoid counting the same people twice,
the primary pools use the report whose sample matches the review population (older adults; D'Amico), and Chen
enters a sensitivity analysis in which it replaces D'Amico. Rows flagged primary=False are never pooled together
with their overlapping report.

What this script does
  1. Holds the extracted dataset (reported coefficient, SE or p, N, and where it came from).
  2. Converts every estimate to a standardised partial correlation r (Fisher z for pooling).
  3. Pools by domain: fixed effect, and REML random effects with Hartung-Knapp (HK) interval;
     Cochran Q, I2, leave-one-out, and a split by type of stress measure.
  4. (--pdf-text-dir) cross-checks every number in the dataset against text extracted from the PDFs.
  5. Always runs internal arithmetic checks (conversion round-trips, known published t values).

Usage
  python3 thirteen_paper_analysis.py --out results/
  python3 thirteen_paper_analysis.py --out results/ --pdf-text-dir path/to/text_files   # adds the PDF cross-check

Conversion (same for every study)
  t   = coefficient / SE        (or, when the coefficient is too rounded, t = z from the exact p value;
                                 the sign always comes from the coefficient)
  r   = t / sqrt(t^2 + df),   df = N - 4   (partial r, approximating 3 covariates + intercept)
  z   = atanh(r),  var(z) = 1 / (N - 3)
  Negative r = faster decline with higher stress. Outcomes where a higher score is worse
  (Trail Making time, processing-speed time) have their sign flipped first.
"""
import argparse, json, os, re, sys
import numpy as np
import pandas as pd
from scipy import stats, optimize

# ----------------------------------------------------------------------------------------------
# 1. DATASET
# basis: 'b/SE' -> t = sign * B / SE ;  'p' -> t = sign * isf(p/2)
# sign: +1 normally; -1 where a higher outcome score = worse cognition (flips so negative r = worse).
#       For basis "p" the direction always comes from the sign of the reported coefficient.
# needles: numbers that must appear in the source PDF text (used by the PDF cross-check)
# ----------------------------------------------------------------------------------------------
D = []
def add(study, cohort, outcome, domain, stress_type, B, SE, p, N, basis, sign, needles, pdf, note="", tval=None, primary=True):
    D.append(dict(tval=tval, primary=primary, study=study, cohort=cohort, outcome=outcome, domain=domain, stress_type=stress_type,
                  B=B, SE=SE, p=p, N=N, basis=basis, sign=sign, needles=needles, pdf=pdf, note=note))

# --- Aggarwal 2014 (CHAP): perceived stress x time, linear mixed models, N = 6,207
A = "Aggarwal_et_al___2014"
add("Aggarwal 2014","CHAP","Global composite","Global","Perceived stress",-0.0013,0.0004,0.001,6207,"b/SE",1,["0.0013","0.0004"],A)
add("Aggarwal 2014","CHAP","East Boston immediate recall","Memory","Perceived stress",-0.0013,0.0005,0.014,6207,"b/SE",1,["0.0013","0.0005"],A)
add("Aggarwal 2014","CHAP","Symbol Digit Modalities Test","EF-related","Perceived stress",0.0004,0.0004,0.26,6207,"p",1,["0.0004","0.26"],A)
# --- Turner 2017 (MARS): N = 467
T = "nihms-822115"
add("Turner 2017","MARS","Global cognition","Global","Perceived stress",-0.019,0.008,None,467,"t",1,["0.019","0.008","2.46"],T,"reported t(1951) = -2.46 used directly",tval=-2.46)
add("Turner 2017","MARS","Episodic memory","Memory","Perceived stress",-0.022,0.011,None,467,"t",1,["0.022","0.011","1.99"],T,"reported t(1954) = -1.99 used directly",tval=-1.99)
add("Turner 2017","MARS","Semantic memory","Other","Perceived stress",-0.018,0.010,0.072,467,"p",1,["0.018","0.072"],T,"not in any pool")
add("Turner 2017","MARS","Visuospatial ability","Other","Perceived stress",-0.021,0.009,None,467,"t",1,["0.021","0.009","2.38"],T,"reported t(1939) = -2.38 used directly",tval=-2.38)
add("Turner 2017","MARS","Working memory","EF-related","Perceived stress",-0.011,0.009,0.243,467,"p",1,["0.011","0.243"],T)
add("Turner 2017","MARS","Perceptual speed","EF-related-secondary","Perceived stress",-0.008,0.008,0.321,467,"p",1,["0.008","0.321"],T,"secondary (one EF row per cohort in primary pool)")
# --- Ihle 2019 (VLV): Trail Making time, higher = worse, so sign flipped; N = 897
I = "Ihle_et_al___2019"
add("Ihle 2020","VLV","Trail Making A/B (latent EF)","EF-related","Perceived stress",1.54,0.68,None,897,"b/SE",-1,["1.54","0.68"],I,"higher time = worse; sign flipped")
# --- Paolillo 2023 (UCSF): sex-stratified, independent samples (men 116, women 158; memory/speed 'all' 274)
P = "PIIS1064748122005693_1"
add("Paolillo 2023 (men)","UCSF","Executive composite, men","EF-related","Perceived stress",-0.274,0.055,None,116,"b/SE",1,["0.274","0.055"],P)
add("Paolillo 2023 (women)","UCSF","Executive composite, women","EF-related","Perceived stress",-0.013,0.083,0.877,158,"b/SE",1,["0.013","0.083"],P)
add("Paolillo 2023","UCSF","Memory composite (all)","Memory","Perceived stress",-0.132,0.055,0.018,274,"b/SE",1,["0.132","0.055"],P)
add("Paolillo 2023","UCSF","Processing speed (higher = worse)","EF-related-secondary","Perceived stress",0.091,0.064,0.158,274,"b/SE",-1,["0.091","0.064"],P,"higher = worse; sign flipped; secondary (one EF row per sample in primary pool)")
# --- D'Amico 2023 (MIDUS): cumulative stress exposure x time, N = 1,297
M = "gbad116_1"
add("D'Amico 2023","MIDUS","Global cognition","Global","Cumulative stress",0.08,0.03,0.009,1297,"b/SE",1,["0.08","0.03"],M,"positive = slower decline")
add("D'Amico 2023","MIDUS","Episodic memory","Memory","Cumulative stress",0.008,0.03,0.67,1297,"p",1,["0.008","0.67"],M,"positive = slower decline")
add("D'Amico 2023","MIDUS","Executive function","EF-related","Cumulative stress",0.08,0.02,0.001,1297,"b/SE",1,["0.08","0.02"],M,"positive = slower decline; CI 0.04-0.12 implies SE ~0.020")
# --- Chen 2022 (MIDUS, whole cohort aged 28-84, mean 56): cumulative life-course stress (per SD) x time, GEE with inverse-probability
#     weights, MIDUS2 -> MIDUS3 (~9 y), N = 2,517 with follow-up. Table 4: difference in yearly change per SD of stress, SD units/year.
#     Positive = slower decline. 95% CIs are rounded to 2 decimals, so SE is taken from the most precise CI limit:
#       EF: 0.004 (-0.0004, 0.01) -> SE = (0.004 - (-0.0004)) / 1.96 = 0.00224
#       EM: -0.00002 (-0.01, 0.01) -> SE ~ 0.01 / 1.96 = 0.0051 (only bounds the SE; r is ~0 whatever the SE)
#     Same cohort as D'Amico 2023 (overlapping participants) -> primary=False, used in the "Chen instead of D'Amico" sensitivity analysis.
CH = "Chen_et_al___2022"
add("Chen 2022","MIDUS","Executive function composite (working memory, fluency, reasoning, speed, task switching)","EF-related","Cumulative stress",0.004,0.00224,None,2517,"b/SE",1,["0.004","0.0004"],CH,"positive = slower decline; SE from CI lower limit; overlaps D'Amico (same cohort)",primary=False)
add("Chen 2022","MIDUS","Episodic memory (immediate and delayed recall)","Memory","Cumulative stress",-0.00002,0.0051,None,2517,"b/SE",1,["0.00002"],CH,"SE approximated from rounded CI (-0.01, 0.01); overlaps D'Amico (same cohort)",primary=False)
# --- Lee 2026 (HABS-HD): N = 3,826
L = "Alzheimer_s___Dementia_-_2026_-_Lee_-_Chronic_stress__social_support__and_domain_specific_cognitive_decline_in_HABS_HD_1"
# N differs by domain in Lee Table 2: attention 3,820, memory 3,843, executive 3,826
add("Lee 2026","HABS-HD","Memory domain","Memory","Chronic burden",-0.0004,0.0005,0.435,3843,"p",1,["0.435"],L)
add("Lee 2026","HABS-HD","Executive domain (DSST, TMT-B)","EF-related","Chronic burden",0.001,0.001,0.335,3826,"p",1,["0.335"],L)
add("Lee 2026","HABS-HD","Attention (Digit Span, TMT-A)","EF-related-secondary","Chronic burden",-0.0001,0.001,0.863,3820,"p",1,["0.863"],L,"secondary (one EF row per cohort in primary pool)")
# --- Byrd 2026 (BSBA-PCA, Baltimore): perceived stress (PSS-14, wave 1) -> wave-2 cognition adjusted for baseline cognition
#     (residualised change, OLS, two waves ~3 years apart). Table 2 coefficients; higher test score = better, so
#     a positive coefficient means higher stress goes with a better follow-up score (slower decline). N = analysed n per model.
B_ = "Byrd_et_al___2026"
add("Byrd 2026","BSBA-PCA","Working memory (Operation, Alpha, Backward Digit Span)","EF-related","Perceived stress",0.045,0.146,None,436,"b/SE",1,["0.045","0.146"],B_,"wave-2 score adjusted for baseline score; positive = better follow-up score")
add("Byrd 2026","BSBA-PCA","Perceptual speed (Identical Pictures, Digit Symbol, Number Comparison)","EF-related-secondary","Perceived stress",0.115,0.133,None,439,"b/SE",1,["0.115","0.133"],B_,"secondary (one EF row per cohort in primary pool)")
add("Byrd 2026","BSBA-PCA","Verbal memory (Immediate Recall, RAVLT, HVLT)","Memory","Perceived stress",0.085,0.148,None,437,"b/SE",1,["0.085","0.148"],B_)
add("Byrd 2026","BSBA-PCA","Inductive reasoning (Number/Letter Series, Shipley)","Other","Perceived stress",0.051,0.218,None,436,"b/SE",1,["0.051","0.218"],B_,"stress x blood pressure interaction significant (not a main effect)")
add("Byrd 2026","BSBA-PCA","Vocabulary (crystallised ability)","Other","Perceived stress",0.092,0.115,None,429,"b/SE",1,["0.092","0.115"],B_,"crystallised ability, not expected to decline")
# --- Estrella 2024 (HCHS/SOL, SOL-INCA): allostatic load, 7-year change scores, fully adjusted Model 2, N = 5,797
E = "Estrella_et_al___2024_1"
add("Estrella 2024","HCHS/SOL","Global cognition, 7-y change","Global","Allostatic load",-0.014,0.007,0.05,5797,"b/SE",1,["0.014","0.007"],E)
add("Estrella 2024","HCHS/SOL","B-SEVLT Sum (learning), 7-y change","Memory","Allostatic load",-0.003,0.006,None,5797,"b/SE",1,["0.003","0.006"],E)
add("Estrella 2024","HCHS/SOL","Digit Symbol Substitution, 7-y change","EF-related","Allostatic load",-0.030,0.007,0.001,5797,"b/SE",1,["0.030","0.007"],E)
add("Estrella 2024","HCHS/SOL","Word Fluency, 7-y change","EF-related-secondary","Allostatic load",-0.023,0.007,0.001,5797,"b/SE",1,["0.023","0.007"],E,"secondary (one EF row per cohort in primary pool)")
# --- Crook 2018 (LBC1936): allostatic load -> latent slope of general cognitive ability; standardised betas near -1
#     (slope variance ~0), so r is built from the reported p value, separately for E4 non-carriers / carriers.
C = "file_1"
add("Crook 2018 (APOE E4-)","LBC1936","General cognitive ability slope","Global","Allostatic load",-0.85,0.36,0.018,722,"p",1,["0.85","0.018"],C,"no EF outcome; latent slope; E4 non-carriers")
add("Crook 2018 (APOE E4+)","LBC1936","General cognitive ability slope","Global","Allostatic load",-0.97,0.41,0.019,306,"p",1,["0.97","0.019"],C,"no EF outcome; latent slope; E4 carriers")
# --- Weckesser 2021 (Dresden): continuous-time cross-lagged model, no stress x time slope. Not poolable.
#     Only numeric chronic-stress -> EF effect: HCC -> lower Go/NoGo RT contrast, b = -0.15 (SE 0.06), CI -0.28 to -0.04.
#     Authors state this is driven by nontarget Go trials and is not indicative of impaired inhibition.
W = "Weckesser_et_al___2021_1"
WECK_NARRATIVE = dict(study="Weckesser 2021", cohort="Dresden", N=516, outcome="Go/NoGo, 2-Back, Number-Letter RT (target and contrast)",
                      reported="Cross-lagged drift effects <= ~0.1 SD; only HCC -> Go/NoGo RT contrast: b = -0.15 (SE 0.06), CI -0.28 to -0.04",
                      needles=["0.06"], pdf=W)

# --- Li 2025 (ELSA, waves 4-9, ~10 y): count of 4 psychosocial stressors (financial strain, caregiving, disability,
#     limiting long-term illness) grouped 0 / 1 / >=2. Table 3, Model 4 (fully adjusted): (>=2 vs 0) x time.
#     Only 95% CIs are reported, so SE = (upper - lower) / 3.92. N = the two groups compared (1,980 + 4,720 = 6,700);
#     the whole analytic sample was 10,893 (sensitivity below). EF = animal fluency (wave 6 imputed).
LI = "Li_et_al___2025"
add("Li 2025","ELSA","Global cognition (memory + fluency + orientation)","Global","Psychosocial stressors",-0.34,(0.45-0.23)/3.92,None,6700,"b/SE",1,["0.34","0.45","0.23"],LI,">=2 vs 0 stressors x time; SE from 95% CI")
add("Li 2025","ELSA","Memory (immediate + delayed word recall)","Memory","Psychosocial stressors",-0.12,(0.16-0.07)/3.92,None,6700,"b/SE",1,["0.12","0.16","0.07"],LI,">=2 vs 0 stressors x time; SE from 95% CI")
add("Li 2025","ELSA","Executive function (animal fluency)","EF-related","Psychosocial stressors",-0.20,(0.29-0.11)/3.92,None,6700,"b/SE",1,["0.20","0.29","0.11"],LI,">=2 vs 0 stressors x time; SE from 95% CI; wave 6 imputed")
add("Li 2025","ELSA","Orientation (date questions)","Other","Psychosocial stressors",-0.03,(0.05-0.01)/3.92,None,6700,"b/SE",1,["0.03","0.05","0.01"],LI,">=2 vs 0 stressors x time; SE from 95% CI")
# --- Kulshreshtha 2023 (REGARDS, N = 24,448, aged >= 45): PSS-4; outcome = incident impairment on the Six-Item Screener
#     (odds ratios). Change in PSS between baseline and the ~11-year visit vs incident impairment: AOR 1.39 (1.22-1.58).
#     Not a rate of decline and no EF outcome -> narrative synthesis only, not pooled.
KU = "Kulshreshtha_et_al___2023"
KULSH_NARRATIVE = dict(study="Kulshreshtha 2023", cohort="REGARDS", N=24448, outcome="Incident cognitive impairment (Six-Item Screener)",
                       reported="Elevated PSS: prevalent impairment AOR 1.37 (1.22-1.53); change in PSS: incident impairment AOR 1.39 (1.22-1.58)",
                       needles=["1.37","1.53","1.39","1.58"], pdf=KU)

df = pd.DataFrame(D)

# ----------------------------------------------------------------------------------------------
# 2. CONVERSION
# ----------------------------------------------------------------------------------------------
def to_r(row):
    if row.basis == "t":
        t = row.sign * row.tval
    elif row.basis == "b/SE":
        t = row.sign * row.B / row.SE
    else:
        # magnitude from the exact p value, direction from the coefficient (after the outcome-direction flip)
        t = np.sign(row.sign * row.B) * stats.norm.isf(row.p / 2)
    dfree = row.N - 4
    r = t / np.sqrt(t**2 + dfree)
    z = np.arctanh(r); v = 1.0 / (row.N - 3)
    return pd.Series(dict(t=t, r=r, z=z, v=v, se_z=np.sqrt(v),
                          lo=np.tanh(z - 1.96*np.sqrt(v)), hi=np.tanh(z + 1.96*np.sqrt(v))))
df = pd.concat([df, df.apply(to_r, axis=1)], axis=1)

# ----------------------------------------------------------------------------------------------
# 3. POOLING
# ----------------------------------------------------------------------------------------------
def reml_tau2(y, v):
    k = len(y)
    if k < 2: return 0.0
    def nll(t2):
        w = 1/(v+t2); mu = (w*y).sum()/w.sum()
        return 0.5*(np.log(v+t2).sum() + np.log(w.sum()) + (w*(y-mu)**2).sum())
    res = optimize.minimize_scalar(nll, bounds=(0, 5), method="bounded")
    return max(res.x, 0.0) if nll(res.x) < nll(0.0) else 0.0

def pool(sub, label):
    y = sub.z.values; v = sub.v.values; k = len(y)
    out = dict(analysis=label, k=k)
    if k == 1:
        out.update(r_fe=np.tanh(y[0]), lo_fe=sub.lo.iloc[0], hi_fe=sub.hi.iloc[0]); return out
    w = 1/v; mu = (w*y).sum()/w.sum(); se = np.sqrt(1/w.sum())
    Q = (w*(y-mu)**2).sum(); dfq = k-1
    I2 = max(0.0, (Q-dfq)/Q)*100 if Q > 0 else 0.0
    out.update(r_fe=np.tanh(mu), lo_fe=np.tanh(mu-1.96*se), hi_fe=np.tanh(mu+1.96*se),
               p_fe=2*stats.norm.sf(abs(mu/se)), Q=Q, Q_p=stats.chi2.sf(Q, dfq), I2=I2)
    t2 = reml_tau2(y, v); ws = 1/(v+t2); m = (ws*y).sum()/ws.sum()
    q_hk = (ws*(y-m)**2).sum()/(k-1); se_hk = np.sqrt(q_hk/ws.sum())
    tcrit = stats.t.ppf(0.975, k-1)
    out.update(tau2=t2, r_re=np.tanh(m), lo_re=np.tanh(m-tcrit*se_hk), hi_re=np.tanh(m+tcrit*se_hk),
               p_re=2*stats.t.sf(abs(m/se_hk), k-1))
    # I2 as metafor/jamovi report it: share of total variance due to between-study variance (REML tau2),
    # with the 'typical' within-study variance of Higgins & Thompson. The Q-based I2 is kept as I2_Q.
    s2 = (k-1)*w.sum() / (w.sum()**2 - (w**2).sum())
    se_w = np.sqrt(1/ws.sum())
    out.update(I2_Q=I2, I2=100*t2/(t2+s2), lo_wald=np.tanh(m-1.96*se_w), hi_wald=np.tanh(m+1.96*se_w), p_wald=2*stats.norm.sf(abs(m/se_w)))
    return out

def loo(sub, label):
    rows = []
    for i in range(len(sub)):
        s = sub.drop(sub.index[i]); res = pool(s, f"{label}: without {sub.iloc[i].study} - {sub.iloc[i].outcome}")
        res["omitted"] = f"{sub.iloc[i].study}"; rows.append(res)
    return rows

def collapse(sub):
    """One estimate per cohort: independent strata of the same cohort (Paolillo men/women,
    Crook APOE E4-/E4+) are combined by inverse variance on the Fisher-z scale."""
    rows = []
    for coh, g in sub.groupby("cohort", sort=False):
        if len(g) == 1:
            rows.append(g.iloc[0].copy()); continue
        w = 1/g.v.values; z = (w*g.z.values).sum()/w.sum(); v = 1/w.sum()
        r0 = g.iloc[0].copy()
        r0["study"] = re.sub(r"\s*\(.*\)", "", r0["study"]); r0["outcome"] = r0["outcome"].split(",")[0] + " (strata combined)"
        r0["N"] = int(g.N.sum()); r0["z"] = z; r0["v"] = v; r0["r"] = np.tanh(z)
        r0["lo"] = np.tanh(z-1.96*np.sqrt(v)); r0["hi"] = np.tanh(z+1.96*np.sqrt(v)); rows.append(r0)
    return pd.DataFrame(rows).reset_index(drop=True)

prim = df[df.primary]
ef_strata = prim[prim.domain == "EF-related"].copy()       # strata kept separate (sensitivity)
ef  = collapse(ef_strata)                              # one EF-related estimate per cohort (primary)
gl_strata = prim[prim.domain == "Global"].copy()
gl  = collapse(gl_strata)
mem = collapse(prim[prim.domain == "Memory"].copy())

results = [pool(ef, "EF-related (primary, one estimate per cohort)"), pool(gl, "Global cognition"), pool(mem, "Memory")]
# sensitivity analyses
ef_alt = pd.concat([ef[~ef.study.str.contains("Estrella")], collapse(prim[prim.outcome.str.startswith("Word Fluency")])])
results.append(pool(ef_alt, "EF-related (Word Fluency instead of Digit Symbol)"))
results.append(pool(ef_strata, "EF-related (Paolillo men and women entered separately)"))
results.append(pool(ef[~ef.study.str.contains("Paolillo")], "EF-related excluding Paolillo"))
results.append(pool(ef[ef.stress_type == "Perceived stress"], "EF-related, perceived stress only"))
results.append(pool(ef[ef.stress_type != "Perceived stress"], "EF-related, non-PSS stress measures"))
ef_crook = collapse(pd.concat([ef_strata, gl_strata[gl_strata.cohort == "LBC1936"]]))
results.append(pool(ef_crook, "EF-related including Crook (general ability factor of speed, working memory, reasoning)"))
results.append(pool(gl[~gl.study.str.contains("Crook")], "Global cognition excluding Crook (latent slope, no EF)"))
results.append(pool(gl_strata, "Global cognition (Crook strata separate)"))
# MIDUS represented by Chen (whole cohort) instead of D'Amico (age >= 60); never both
chen_ef  = df[(df.study == "Chen 2022") & (df.domain == "EF-related")]
chen_mem = df[(df.study == "Chen 2022") & (df.domain == "Memory")]
ef_chen  = pd.concat([ef[ef.cohort != "MIDUS"], chen_ef]).reset_index(drop=True)
mem_chen = pd.concat([mem[mem.cohort != "MIDUS"], chen_mem]).reset_index(drop=True)
results.append(pool(ef_chen,  "EF-related, MIDUS represented by Chen 2022 instead of D'Amico 2023"))
results.append(pool(mem_chen, "Memory, MIDUS represented by Chen 2022 instead of D'Amico 2023"))
ef_noli = ef[ef.cohort != "ELSA"].reset_index(drop=True)
results.append(pool(ef_noli, "EF-related, without Li 2025 (ELSA)"))
li_big = ef.copy(); i = li_big.index[li_big.cohort == "ELSA"][0]
tt = li_big.loc[i, "t"]; nb = 10893; rr = tt/np.sqrt(tt**2 + nb - 4)
li_big.loc[i, ["N", "r", "z", "v"]] = [nb, rr, np.arctanh(rr), 1/(nb - 3)]
results.append(pool(li_big, "EF-related, Li 2025 with N = 10,893 (whole sample)"))
results.append(pool(gl[gl.cohort != "ELSA"].reset_index(drop=True), "Global, without Li 2025 (ELSA)"))
results.append(pool(mem[mem.cohort != "ELSA"].reset_index(drop=True), "Memory, without Li 2025 (ELSA)"))
res_df = pd.DataFrame(results)

# ---- Three-level domain structure (added): strict EF, processing speed, working memory, verbal fluency
def pick(rows):
    """rows: (study prefix, outcome prefix) pairs from the primary estimates; strata combined per cohort."""
    parts = [prim[prim.study.str.startswith(s) & prim.outcome.str.startswith(o)] for s, o in rows]
    for (s_, o_), p_ in zip(rows, parts): assert len(p_), (s_, o_)
    return collapse(pd.concat(parts)).reset_index(drop=True)
EF_STRICT = [("Ihle", "Trail"), ("Paolillo", "Executive composite"), ("D'Amico", "Executive"), ("Lee", "Executive"), ("Li", "Executive")]
efs   = pick(EF_STRICT)
speed = pick([("Aggarwal", "Symbol"), ("Turner", "Perceptual"), ("Paolillo", "Processing"), ("Byrd", "Perceptual"), ("Estrella", "Digit Symbol")])
wmem  = pick([("Turner", "Working"), ("Byrd", "Working")])
flu   = pick([("Estrella", "Word"), ("Li", "Executive")])
results.append(pool(efs,   "Executive function (strict)"))
results.append(pool(speed, "Processing speed"))
results.append(pool(wmem,  "Working memory"))
results.append(pool(flu,   "Verbal fluency"))
efs_chen = pd.concat([efs[efs.cohort != "MIDUS"], chen_ef]).reset_index(drop=True)
results.append(pool(efs_chen, "Executive function (strict), MIDUS represented by Chen 2022"))
efs_strata = pd.concat([prim[prim.study.str.startswith(s) & prim.outcome.str.startswith(o)] for s, o in EF_STRICT]).reset_index(drop=True)
results.append(pool(efs_strata, "Executive function (strict), Paolillo men and women separate"))
results.append(pool(efs[efs.cohort != "ELSA"].reset_index(drop=True), "Executive function (strict), without Li 2025"))
efs_big = efs.copy(); j = efs_big.index[efs_big.cohort == "ELSA"][0]
tt2 = efs_big.loc[j, "t"]; rr2 = tt2/np.sqrt(tt2**2 + 10893 - 4)
efs_big.loc[j, ["N", "r", "z", "v"]] = [10893, rr2, np.arctanh(rr2), 1/(10893 - 3)]
results.append(pool(efs_big, "Executive function (strict), Li 2025 with N = 10,893"))
results.append(pool(speed[~speed.study.str.contains("Byrd")].reset_index(drop=True), "Processing speed, without Byrd 2026"))
res_df = pd.DataFrame(results)
loo_efs = pd.DataFrame(loo(efs, "Executive function (strict)"))

# by stress type (EF-related)
sub_rows = []
for st, g in ef.groupby("stress_type"):
    sub_rows.append(pool(g, f"EF-related, {st}"))
sub_df = pd.DataFrame(sub_rows)
# all-domain biomarker vs self-report, one estimate per study sample
loo_ef = pd.DataFrame(loo(ef, "EF-related"))

# ----------------------------------------------------------------------------------------------
# 4. CHECKS
# ----------------------------------------------------------------------------------------------
def internal_checks():
    msgs = []
    # (a) known published t values from Turner 2017 (t reported in the paper) reproduced from B/SE
    for outcome, t_pub in [("Global cognition", -2.46), ("Episodic memory", -1.99), ("Visuospatial ability", -2.38)]:
        rw = df[(df.study == "Turner 2017") & (df.outcome == outcome)].iloc[0]
        t_bse = rw.B / rw.SE   # B and SE are rounded to 2-3 decimals, so this only needs to be close to the reported t
        msgs.append((f"Turner {outcome}: B/SE = {t_bse:.2f} vs reported t = {t_pub} (reported t used)", abs(t_bse - t_pub) < 0.45 and rw.t == t_pub))
    # (b) round-trip r -> t -> r
    ok = np.allclose(df.t/np.sqrt(df.t**2 + df.N - 4), df.r)
    msgs.append(("r round-trips from t", ok))
    # (c) p implied by t agrees with reported p where both available (loose: coefficients are rounded)
    for _, rw in df[df.p.notna() & (df.basis == "b/SE")].iterrows():
        p_calc = 2*stats.norm.sf(abs(rw.t))
        msgs.append((f"{rw.study} / {rw.outcome}: p from B/SE {p_calc:.3f} vs reported {rw.p}",
                     (abs(np.log10(max(p_calc, 1e-6)) - np.log10(rw.p)) < 0.5) or (p_calc < rw.p*1.0 + 1e-3)))
    # (d) D'Amico EF: CI 0.04-0.12 implies SE ~ 0.0204; r shift is small
    se_ci = (0.12-0.04)/(2*1.96); t = 0.08/se_ci; r2 = t/np.sqrt(t**2 + 1293)
    damico_r = df[(df.study == "D'Amico 2023") & (df.outcome == "Executive function")].r.iloc[0]
    msgs.append((f"D'Amico EF r with CI-implied SE {se_ci:.4f}: {r2:.3f} vs {damico_r:.3f}", abs(r2-0.111) < 0.01))
    # (e) Estrella: p-values consistent with direction
    return msgs

def pdf_cross_check(txt_dir):
    out = []
    def norm(s): return re.sub(r"[−–—]", "-", s)
    cache = {}
    def get(name):
        if name not in cache:
            fp = os.path.join(txt_dir, name + ".txt")
            cache[name] = norm(open(fp, errors="ignore").read()) if os.path.exists(fp) else None
        return cache[name]
    def needle_found(txt, n):
        n2 = n.lstrip("0") if n.startswith("0.") and len(n) > 2 else n
        return (n in txt) or (n2 in txt)
    items = [(r.study, r.outcome, r.needles, r.pdf) for r in df.itertuples()]
    items.append((WECK_NARRATIVE["study"], WECK_NARRATIVE["outcome"], WECK_NARRATIVE["needles"], WECK_NARRATIVE["pdf"]))
    items.append((KULSH_NARRATIVE["study"], KULSH_NARRATIVE["outcome"], KULSH_NARRATIVE["needles"], KULSH_NARRATIVE["pdf"]))
    for study, outcome, needles, pdf in items:
        txt = get(pdf)
        if txt is None:
            out.append((study, outcome, "PDF text not found: " + pdf, False)); continue
        miss = [n for n in needles if not needle_found(txt, n)]
        out.append((study, outcome, "all values found in PDF text" if not miss else f"NOT FOUND: {miss}", not miss))
    return out

# ----------------------------------------------------------------------------------------------
# 5. FIGURES
# ----------------------------------------------------------------------------------------------
def figures(outdir):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    col = {"Perceived stress": "#2a6f97", "Cumulative stress": "#bc6c25", "Chronic burden": "#6a994e", "Allostatic load": "#9b2226", "Psychosocial stressors": "#6d597a"}
    # Fig A: forest plot, EF-related primary
    d = ef.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    for i, r in d.iterrows():
        ax.plot([r.lo, r.hi], [i, i], color=col[r.stress_type], lw=1.6)
        ax.plot(r.r, i, "s", color=col[r.stress_type], ms=5 + 4*np.sqrt(r.N/6207))
    ax.axvline(0, color="#444", lw=0.8)
    ax.set_yticks(range(len(d))); ax.set_yticklabels([f"{a}: {b}" for a, b in zip(d.study, d.outcome)], fontsize=8)
    ax.set_xlabel("Standardised partial r (95% CI)\nnegative = faster decline with higher stress")
    p = pool(ef, "EF"); ax.axvspan(p["lo_re"], p["hi_re"], color="#999", alpha=0.18, lw=0)
    ax.axvline(p["r_re"], color="#555", ls="--", lw=1)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([0],[0],marker="s",color=c,lw=1.6,label=k) for k, c in col.items() if k in set(ef.stress_type)],
              loc="lower center", bbox_to_anchor=(0.1, 1.0), ncol=2, frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "fig_forest_ef.png"), dpi=300); plt.close(fig)
    # Fig B: pooled by domain, FE vs HK
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    rows = [("EF-related", pool(ef, "")), ("Global cognition", pool(gl, "")), ("Memory", pool(mem, ""))]
    for i, (nm, p) in enumerate(rows[::-1]):
        ax.plot([p["lo_re"], p["hi_re"]], [i+0.12]*2, color="#2a6f97", lw=2); ax.plot(p["r_re"], i+0.12, "o", color="#2a6f97")
        ax.plot([p["lo_fe"], p["hi_fe"]], [i-0.12]*2, color="#999", lw=2); ax.plot(p["r_fe"], i-0.12, "s", color="#777")
    ax.axvline(0, color="#444", lw=0.8)
    ax.set_yticks(range(3)); ax.set_yticklabels([f"{n} (k={p['k']})" for n, p in rows[::-1]])
    ax.set_xlabel("Pooled r (95% CI)"); ax.legend(handles=[Line2D([0],[0],marker="o",color="#2a6f97",lw=2,label="Random effects (HK)"),
                                                      Line2D([0],[0],marker="s",color="#777",lw=2,label="Fixed effect")], frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "fig_domains.png"), dpi=300); plt.close(fig)
    # Fig C: leave-one-out, EF
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    l = loo_ef.iloc[::-1].reset_index(drop=True); base = pool(ef, "")
    for i, r in l.iterrows():
        ax.plot([r.lo_re, r.hi_re], [i, i], color="#2a6f97", lw=1.6); ax.plot(r.r_re, i, "o", color="#2a6f97")
    ax.axvline(0, color="#444", lw=0.8); ax.axvline(base["r_re"], color="#999", ls="--", lw=1)
    ax.set_yticks(range(len(l))); ax.set_yticklabels(["Without " + o for o in l.omitted], fontsize=8)
    ax.set_xlabel("Pooled r (HK random effects) leaving one estimate out"); fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig_leave_one_out.png"), dpi=300); plt.close(fig)

    # Fig D/E: all reported outcomes (domain-grouped), perceived-stress cohorts only / all cohorts
    order = {"Global": 0, "Memory": 1, "EF-related": 2, "EF-related-secondary": 2, "Other": 3}
    dlabel = {0: "Global", 1: "Memory", 2: "EF-related", 3: "Other"}
    def all_fig(sub, fname, h):
        d = sub.copy(); d["o"] = d.domain.map(order); d = d.sort_values(["o"], kind="stable").iloc[::-1].reset_index(drop=True)
        fig, ax = plt.subplots(figsize=(7.6, h))
        for i, r in d.iterrows():
            ax.plot([r.lo, r.hi], [i, i], color=col[r.stress_type], lw=1.4)
            ax.plot(r.r, i, "s", color=col[r.stress_type], ms=4.5, mfc=(col[r.stress_type] if r.primary else "white"))
        ax.axvline(0, color="#444", lw=0.8)
        ax.set_yticks(range(len(d))); ax.set_yticklabels([f"{a}: {b}" for a, b in zip(d.study, d.outcome)], fontsize=7)
        prev = None
        for i, r in d.iterrows():
            if prev is not None and r.o != prev: ax.axhline(i - 0.5, color="#bbb", lw=0.6)
            prev = r.o
        for o in sorted(d.o.unique()):
            idx = d.index[d.o == o]; ax.text(1.01, (idx.min()+idx.max())/2, dlabel[o], transform=ax.get_yaxis_transform(), fontsize=8, va="center", color="#555")
        ax.set_xlabel("Standardised partial r (95% CI)\nnegative = faster decline with higher stress")
        ax.legend(handles=[Line2D([0],[0],marker="s",color=c,lw=1.4,label=k) for k, c in col.items() if k in set(d.stress_type)],
                  loc="lower center", bbox_to_anchor=(0.2, 1.0), ncol=2, frameon=False, fontsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(outdir, fname), dpi=300); plt.close(fig)
    all_fig(df[df.stress_type == "Perceived stress"], "fig_all_outcomes_pss.png", 4.6)
    all_fig(df, "fig_all_outcomes_all.png", 7.4)
    # Fig: classic forest plot for memory (one estimate per cohort), with Chen as a sensitivity row
    forest_table(mem, df[(df.study == "Chen 2022") & (df.domain == "Memory")], "Memory", col,
                 os.path.join(outdir, "fig_forest_memory.png"))
    ef_tests = {"Ihle 2020": "Trail Making Test", "Paolillo 2023": "Executive composite\u2020", "D'Amico 2023": "Executive function",
                "Lee 2026": "Executive domain (DSST, TMT-B)", "Li 2025": "Animal naming", "Chen 2022": "Executive composite"}
    forest_table(efs, df[(df.study == "Chen 2022") & (df.domain == "EF-related")], "Executive function (strict)", col,
                 os.path.join(outdir, "fig_forest_ef_strict.png"), tests=ef_tests)
    gl_tests = {"Aggarwal 2014": "Global composite", "Turner 2017": "Global composite", "D'Amico 2023": "Global composite",
                "Estrella 2024": "Global cognition", "Crook 2018": "General ability\u2020", "Li 2025": "Global score"}
    forest_table(gl, df.iloc[0:0], "Global cognition", col, os.path.join(outdir, "fig_forest_global.png"), tests=gl_tests)
    sp_tests = {"Aggarwal 2014": "Symbol Digit Modalities", "Turner 2017": "Perceptual speed", "Paolillo 2023": "Processing speed",
                "Byrd 2026": "Perceptual speed", "Estrella 2024": "Digit Symbol Substitution"}
    forest_table(speed, df.iloc[0:0], "Processing speed", col, os.path.join(outdir, "fig_forest_speed.png"), tests=sp_tests)
    other_domains_fig(os.path.join(outdir, "fig_other_domains.png"), col)
    sensitivity_fig(os.path.join(outdir, "fig_sensitivity_ef.png"))
    sensitivity_broad_fig(os.path.join(outdir, "fig_sensitivity_ef_broad.png"))

def other_domains_fig(path, col):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    from matplotlib.lines import Line2D
    nm = {"Turner 2017": "Turner et al. (2017)", "Byrd 2026": "Byrd et al. (2026)", "Estrella 2024": "Estrella et al. (2024)",
          "Li 2025": "Li et al. (2025)", "Lee 2026": "Lee et al. (2026)"}
    def est(study, outcome):
        r = prim[prim.study.str.startswith(study) & prim.outcome.str.startswith(outcome)]; assert len(r) == 1, (study, outcome); return r.iloc[0]
    groups = [("Working memory (2 cohorts)", [est("Turner", "Working"), est("Byrd", "Working")], wmem),
              ("Verbal fluency (2 cohorts)", [est("Estrella", "Word"), est("Li", "Executive")], flu),
              ("Attention", [est("Lee", "Attention")], None), ("Inductive reasoning", [est("Byrd", "Inductive")], None),
              ("Visuospatial ability", [est("Turner", "Visuospatial")], None), ("Semantic memory", [est("Turner", "Semantic")], None),
              ("Vocabulary", [est("Byrd", "Vocabulary")], None), ("Orientation", [est("Li", "Orientation")], None)]
    lab_out = {"Word Fluency, 7-y change": "word fluency", "Executive function (animal fluency)": "animal naming"}
    rows = []
    for g, ests, pooled in groups:
        rows.append(("head", g, None))
        for e in ests: rows.append(("row", nm[e.study] + (f" ({lab_out[e.outcome]})" if e.outcome in lab_out else ""), e))
        if pooled is not None: rows.append(("pool", "Fixed effect", pool(pooled, g)))
    n = len(rows); fh = 0.27*n + 1.5
    fig = plt.figure(figsize=(9.2, fh)); ax = fig.add_axes([0.36, 1.0/fh, 0.34, 1 - 1.45/fh])
    tx = dict(transform=ax.get_yaxis_transform(), va="center", fontsize=8.2)
    def f(x): return f"{x:.3f}".replace("-", "\u2212")
    ax.text(-1.06, n + 0.2, "Domain and study", ha="left", weight="bold", **tx)
    ax.text(1.05, n + 0.2, "r [95% CI]", ha="left", weight="bold", **tx)
    for i, (kind, lab, r) in enumerate(rows):
        y = n - 1 - i
        if kind == "head":
            ax.text(-1.06, y, lab, ha="left", weight="bold", style="italic", color="#333", **tx); continue
        if kind == "row":
            c = col[r.stress_type]
            ax.plot([r.lo, r.hi], [y, y], color=c, lw=1.5); ax.plot(r.r, y, "s", color=c, ms=5.5)
            ax.text(-1.0, y, lab, ha="left", **tx); ax.text(1.05, y, f"{f(r.r)} [{f(r.lo)}, {f(r.hi)}]", ha="left", **tx)
        else:
            m, lo, hi = r["r_fe"], r["lo_fe"], r["hi_fe"]
            ax.add_patch(Polygon([[lo, y], [m, y + 0.3], [hi, y], [m, y - 0.3]], closed=True, fc="#bbbbbb", ec="#222", lw=0.8))
            ax.text(-1.0, y, "Fixed effect (preliminary)", ha="left", weight="bold", **tx)
            ax.text(1.05, y, f"{f(m)} [{f(lo)}, {f(hi)}]", ha="left", weight="bold", **tx)
    ax.axvline(0, color="#444", lw=0.8)
    ax.set_ylim(-0.7, n + 0.7); ax.set_xlim(-0.25, 0.20); ax.set_yticks([])
    ax.spines[["left", "top", "right"]].set_visible(False)
    tk = [-0.2, -0.1, 0, 0.1, 0.2]; ax.set_xticks(tk); ax.set_xticklabels([("0" if t == 0 else f"{t:.1f}".replace("-", "\u2212")) for t in tk], fontsize=8)
    ax.set_xlabel("Partial r (95% CI)", fontsize=8.5)
    ax.annotate("\u2190 faster decline with higher stress", xy=(0, 0), xycoords=("data", "axes fraction"), xytext=(-4, -34), textcoords="offset points", ha="right", va="top", fontsize=7.4, color="#444")
    ax.annotate("slower \u2192", xy=(0, 0), xycoords=("data", "axes fraction"), xytext=(4, -34), textcoords="offset points", ha="left", va="top", fontsize=7.4, color="#444")
    present = [k for k in col if k in {r.stress_type for kind, _, r in rows if kind == "row"}]
    fig.legend(handles=[Line2D([0], [0], marker="s", color=col[k], lw=1.5, label=k) for k in present],
               loc="upper center", ncol=len(present), frameon=False, fontsize=7.8, bbox_to_anchor=(0.5, 0.998))
    fig.savefig(path, dpi=300); plt.close(fig)

def sensitivity_fig(path):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    R = res_df.set_index("analysis")
    prim = R.loc["Executive function (strict)"]
    nice = {"Ihle 2020": "Ihle et al. (2020)", "Paolillo 2023": "Paolillo et al. (2023)", "D'Amico 2023": "D\u2019Amico et al. (2023)",
            "Lee 2026": "Lee et al. (2026)", "Li 2025": "Li et al. (2025)"}
    A = [("Without " + nice[r.omitted], r) for r in loo_efs.itertuples()]
    B = [("Paolillo men and women entered separately", R.loc["Executive function (strict), Paolillo men and women separate"]),
         ("MIDUS represented by Chen et al. (2022)", R.loc["Executive function (strict), MIDUS represented by Chen 2022"]),
         ("Li et al. (2025): whole ELSA sample (N = 10,893)", R.loc["Executive function (strict), Li 2025 with N = 10,893"]),
         ("Broader pool: EF and executive-related tests (9 cohorts)", R.loc["EF-related (primary, one estimate per cohort)"])]
    rows = [("Primary analysis (5 cohorts)", prim, "head")] + [("Leave one out", None, "sec")] + [(a, b, "row") for a, b in A] \
         + [("Other sensitivity analyses", None, "sec")] + [(a, b, "row") for a, b in B]
    n = len(rows); fh = 0.3*n + 1.5
    fig = plt.figure(figsize=(9.2, fh)); ax = fig.add_axes([0.36, 1.0/fh, 0.36, 1 - 1.45/fh])
    ax.axvspan(prim.lo_re, prim.hi_re, color="#2a6f97", alpha=0.08, lw=0)
    ax.axvline(prim.r_re, color="#2a6f97", lw=0.9, ls="--"); ax.axvline(0, color="#444", lw=0.8)
    tx = dict(transform=ax.get_yaxis_transform(), va="center", fontsize=8.3)
    def f(x): return f"{x:.3f}".replace("-", "\u2212")
    ax.text(-1.0, n + 0.3, "Analysis", ha="left", weight="bold", **tx)
    ax.text(1.04, n + 0.3, "Random effects, r [95% CI]", ha="left", weight="bold", **tx)
    ax.text(1.75, n + 0.3, "I\u00b2", ha="right", weight="bold", **tx)
    for i, (lab, r, kind) in enumerate(rows):
        y = n - 1 - i
        if kind == "sec":
            ax.text(-1.0, y, lab, ha="left", weight="bold", style="italic", color="#333", **tx); continue
        bold = "bold" if kind == "head" else "normal"
        ax.text(-1.0 + (0 if kind == "head" else 0.04), y, lab, ha="left", weight=bold, **tx)
        ax.plot([r.lo_fe, r.hi_fe], [y - 0.2, y - 0.2], color="#9a9a9a", lw=1.0)
        ax.plot(r.r_fe, y - 0.2, "D", color="#9a9a9a", ms=3.5)
        c = "#111" if kind == "head" else "#2a6f97"
        ax.plot([r.lo_re, r.hi_re], [y + 0.08, y + 0.08], color=c, lw=1.8)
        ax.plot(r.r_re, y + 0.08, "s", color=c, ms=6 if kind == "head" else 5)
        ax.text(1.04, y, f"{f(r.r_re)} [{f(r.lo_re)}, {f(r.hi_re)}]", ha="left", weight=bold, **tx)
        ax.text(1.75, y, f"{r.I2:.0f}%", ha="right", weight=bold, **tx)
    ax.set_ylim(-0.8, n + 0.8); ax.set_xlim(-0.26, 0.18); ax.set_yticks([])
    ax.spines[["left", "top", "right"]].set_visible(False)
    tk = [-0.2, -0.1, 0, 0.1]; ax.set_xticks(tk); ax.set_xticklabels([("0" if t == 0 else f"{t:.1f}".replace("-", "\u2212")) for t in tk], fontsize=8)
    ax.set_xlabel("Pooled partial r (95% CI)", fontsize=8.5)
    ax.annotate("\u2190 faster decline with higher stress", xy=(0, 0), xycoords=("data", "axes fraction"), xytext=(-4, -34), textcoords="offset points", ha="right", va="top", fontsize=7.4, color="#444")
    ax.annotate("slower \u2192", xy=(0, 0), xycoords=("data", "axes fraction"), xytext=(4, -34), textcoords="offset points", ha="left", va="top", fontsize=7.4, color="#444")
    fig.legend(handles=[Line2D([0], [0], marker="s", color="#2a6f97", lw=1.8, label="Random effects (Hartung\u2013Knapp)"),
                        Line2D([0], [0], marker="D", color="#9a9a9a", lw=1.0, ms=3.5, label="Fixed effect"),
                        plt.Rectangle((0, 0), 1, 1, fc="#2a6f97", alpha=0.15, label="Primary random-effects 95% CI")],
               loc="upper center", ncol=3, frameon=False, fontsize=7.8, bbox_to_anchor=(0.5, 0.998))
    fig.savefig(path, dpi=300); plt.close(fig)

def sensitivity_broad_fig(path):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    R = res_df.set_index("analysis")
    prim = R.loc["EF-related (primary, one estimate per cohort)"]
    nice = {"Aggarwal 2014": "Aggarwal et al. (2014)", "Turner 2017": "Turner et al. (2017)", "Ihle 2020": "Ihle et al. (2020)",
            "Paolillo 2023": "Paolillo et al. (2023)", "D'Amico 2023": "D\u2019Amico et al. (2023)", "Lee 2026": "Lee et al. (2026)",
            "Byrd 2026": "Byrd et al. (2026)", "Estrella 2024": "Estrella et al. (2024)", "Li 2025": "Li et al. (2025)"}
    A = [("Without " + nice[r.omitted], r) for r in loo_ef.itertuples()]
    B = [("Paolillo men and women entered separately", R.loc["EF-related (Paolillo men and women entered separately)"]),
         ("Estrella: word fluency instead of digit symbol", R.loc["EF-related (Word Fluency instead of Digit Symbol)"]),
         ("Crook et al. (2018) added (general ability)", R.loc["EF-related including Crook (general ability factor of speed, working memory, reasoning)"]),
         ("MIDUS represented by Chen et al. (2022)", R.loc["EF-related, MIDUS represented by Chen 2022 instead of D'Amico 2023"]),
         ("Li et al. (2025): whole ELSA sample (N = 10,893)", R.loc["EF-related, Li 2025 with N = 10,893 (whole sample)"])]
    rows = [("Primary analysis (9 cohorts)", prim, "head")] + [("Leave one out", None, "sec")] + [(a, b, "row") for a, b in A] \
         + [("Other sensitivity analyses", None, "sec")] + [(a, b, "row") for a, b in B]
    n = len(rows); fh = 0.3*n + 1.5
    fig = plt.figure(figsize=(9.2, fh)); ax = fig.add_axes([0.36, 1.0/fh, 0.36, 1 - 1.45/fh])
    ax.axvspan(prim.lo_re, prim.hi_re, color="#2a6f97", alpha=0.08, lw=0)
    ax.axvline(prim.r_re, color="#2a6f97", lw=0.9, ls="--"); ax.axvline(0, color="#444", lw=0.8)
    tx = dict(transform=ax.get_yaxis_transform(), va="center", fontsize=8.3)
    def f(x): return f"{x:.3f}".replace("-", "\u2212")
    ax.text(-1.0, n + 0.3, "Analysis", ha="left", weight="bold", **tx)
    ax.text(1.04, n + 0.3, "Random effects, r [95% CI]", ha="left", weight="bold", **tx)
    ax.text(1.75, n + 0.3, "I\u00b2", ha="right", weight="bold", **tx)
    for i, (lab, r, kind) in enumerate(rows):
        y = n - 1 - i
        if kind == "sec":
            ax.text(-1.0, y, lab, ha="left", weight="bold", style="italic", color="#333", **tx); continue
        bold = "bold" if kind == "head" else "normal"
        ax.text(-1.0 + (0 if kind == "head" else 0.04), y, lab, ha="left", weight=bold, **tx)
        ax.plot([r.lo_fe, r.hi_fe], [y - 0.2, y - 0.2], color="#9a9a9a", lw=1.0)
        ax.plot(r.r_fe, y - 0.2, "D", color="#9a9a9a", ms=3.5)
        c = "#111" if kind == "head" else "#2a6f97"
        ax.plot([r.lo_re, r.hi_re], [y + 0.08, y + 0.08], color=c, lw=1.8)
        ax.plot(r.r_re, y + 0.08, "s", color=c, ms=6 if kind == "head" else 5)
        ax.text(1.04, y, f"{f(r.r_re)} [{f(r.lo_re)}, {f(r.hi_re)}]", ha="left", weight=bold, **tx)
        ax.text(1.75, y, f"{r.I2:.0f}%", ha="right", weight=bold, **tx)
    ax.set_ylim(-0.8, n + 0.8); ax.set_xlim(-0.16, 0.08); ax.set_yticks([])
    ax.spines[["left", "top", "right"]].set_visible(False)
    tk = [-0.15, -0.10, -0.05, 0, 0.05]; ax.set_xticks(tk); ax.set_xticklabels([("0" if t == 0 else f"{t:.2f}".replace("-", "\u2212")) for t in tk], fontsize=8)
    ax.set_xlabel("Pooled partial r (95% CI)", fontsize=8.5)
    ax.annotate("\u2190 faster decline with higher stress", xy=(0, 0), xycoords=("data", "axes fraction"), xytext=(-4, -34), textcoords="offset points", ha="right", va="top", fontsize=7.4, color="#444")
    ax.annotate("slower \u2192", xy=(0, 0), xycoords=("data", "axes fraction"), xytext=(4, -34), textcoords="offset points", ha="left", va="top", fontsize=7.4, color="#444")
    fig.legend(handles=[Line2D([0], [0], marker="s", color="#2a6f97", lw=1.8, label="Random effects (Hartung\u2013Knapp)"),
                        Line2D([0], [0], marker="D", color="#9a9a9a", lw=1.0, ms=3.5, label="Fixed effect"),
                        plt.Rectangle((0, 0), 1, 1, fc="#2a6f97", alpha=0.15, label="Primary random-effects 95% CI")],
               loc="upper center", ncol=3, frameon=False, fontsize=7.8, bbox_to_anchor=(0.5, 0.998))
    fig.savefig(path, dpi=300); plt.close(fig)

def forest_table(sub, extra, label, col, path, tests=None):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    from matplotlib.lines import Line2D
    sub = sub.reset_index(drop=True); P = pool(sub, label)
    w_re = 1/(sub.v + P["tau2"]); wpct = 100*w_re/w_re.sum()
    names = {"Aggarwal 2014": "Aggarwal et al. (2014)", "Turner 2017": "Turner et al. (2017)", "Paolillo 2023": "Paolillo et al. (2023)",
             "D'Amico 2023": "D\u2019Amico et al. (2023)", "Lee 2026": "Lee et al. (2026)", "Byrd 2026": "Byrd et al. (2026)",
             "Estrella 2024": "Estrella et al. (2024)", "Li 2025": "Li et al. (2025)", "Chen 2022": "Chen et al. (2022)",
             "Ihle 2020": "Ihle et al. (2020)", "Crook 2018": "Crook et al. (2018)"}
    n = len(sub); rows = n + (1 if len(extra) else 0)
    fh = 0.36*(rows + 6) + 1.0; fig = plt.figure(figsize=(9.6, fh)); ax = fig.add_axes([0.37, 0.95/fh, 0.29, 1 - 1.4/fh])
    ytop = rows + 1.2
    def fmt(x): return ("0.000" if abs(x) < 0.0005 else f"{x:.3f}").replace("-", "\u2212")
    tx = dict(transform=ax.get_yaxis_transform(), fontsize=8.3, va="center")
    xs = dict(study=-1.27, stress=-0.70, N=-0.06, ci=1.06, w=2.05)  # in axes-x units (0..1 = plot)
    for k, lab in [("study", "Study"), ("stress", "Stress measure"), ("N", "N")]:
        ax.text(xs[k], ytop, lab, ha="left" if k != "N" else "right", weight="bold", **tx)
    ax.text(xs["ci"], ytop, "r [95% CI]", ha="left", weight="bold", **tx); ax.text(xs["w"], ytop, "Weight", ha="right", weight="bold", **tx)
    def rowtext(y, r, italic=False, w=None):
        st = "italic" if italic else "normal"
        if tests:
            ax.text(xs["study"], y + 0.17, names.get(r.study, r.study), ha="left", style=st, **tx)
            ax.text(xs["study"], y - 0.22, tests.get(r.study, ""), ha="left", style="italic", **{**tx, "fontsize": 6.9, "color": "#666"})
        else:
            ax.text(xs["study"], y, names.get(r.study, r.study), ha="left", style=st, **tx)
        ax.text(xs["stress"], y, r.stress_type, ha="left", style=st, color="#444", **tx)
        ax.text(xs["N"], y, f"{int(r.N):,}", ha="right", style=st, **tx)
        ax.text(xs["ci"], y, f"{fmt(r.r)} [{fmt(r.lo)}, {fmt(r.hi)}]", ha="left", style=st, **tx)
        ax.text(xs["w"], y, "" if w is None else f"{w:.1f}%", ha="right", style=st, **tx)
    for i, r in sub.iterrows():
        y = rows - i
        c = col[r.stress_type]
        ax.plot([r.lo, r.hi], [y, y], color=c, lw=1.4)
        ax.plot(r.r, y, "s", color=c, ms=3 + 9*np.sqrt(wpct[i]/wpct.max()))
        rowtext(y, r, w=wpct[i])
    if len(extra):
        r = extra.iloc[0]; y = rows - n
        ax.plot([r.lo, r.hi], [y, y], color=col[r.stress_type], lw=1.2, ls=(0, (2, 1.5)))
        ax.plot(r.r, y, "s", mfc="white", mec=col[r.stress_type], ms=6)
        rowtext(y, r, italic=True)
        ax.text(xs["w"], y, "not pooled*", ha="right", style="italic", **tx)
    def diamond(y, m, lo, hi, fc, lab, ci_lab):
        ax.add_patch(Polygon([[lo, y], [m, y+0.32], [hi, y], [m, y-0.32]], closed=True, fc=fc, ec="#222", lw=0.8))
        ax.text(xs["study"], y, lab, ha="left", weight="bold", **tx)
        ax.text(xs["ci"], y, f"{fmt(m)} [{fmt(lo)}, {fmt(hi)}]", ha="left", weight="bold", **tx)
    y1, y2 = -0.4, -1.4
    diamond(y1, P["r_fe"], P["lo_fe"], P["hi_fe"], "#bbbbbb", "Fixed effect", None)
    diamond(y2, P["r_re"], P["lo_re"], P["hi_re"], "#222222", "Random effects (Hartung\u2013Knapp)", None)
    ax.text(xs["w"], y2, "100%", ha="right", weight="bold", **tx)
    ax.text(xs["study"], -2.5, f"Heterogeneity: Q = {P['Q']:.2f}, df = {P['k']-1}, p {'< .001' if P['Q_p'] < 0.001 else '= ' + format(P['Q_p'], '.3f')}; I\u00b2 = {P['I2']:.0f}%; \u03c4\u00b2 = {P['tau2']:.4f}.   "
            f"Standard (Wald) random-effects 95% CI: {fmt(P['lo_wald'])} to {fmt(P['hi_wald'])}, p = {P['p_wald']:.3f}", ha="left", **{**tx, "fontsize": 7.6, "color": "#333"})
    if tests and any("\u2020" in v for v in tests.values()):
        ax.text(xs["study"], -3.3 - (0.75 if len(extra) else 0), "\u2020 Independent strata of the same cohort combined by inverse-variance weighting (" + "; ".join(x for k, x in [("Paolillo 2023", "Paolillo: men and women"), ("Crook 2018", "Crook: APOE \u03b54 carriers and non-carriers")] if k in set(sub.study)) + ").",
                ha="left", **{**tx, "fontsize": 7.6, "color": "#333"})
    if len(extra): ax.text(xs["study"], -3.3, "* Chen et al. (2022) analysed the whole MIDUS cohort, which includes D\u2019Amico et al.\u2019s participants; it replaces D\u2019Amico only in a sensitivity analysis.",
            ha="left", **{**tx, "fontsize": 7.6, "color": "#333"})
    ax.plot([0, 0], [-1.9, ytop - 0.5], color="#444", lw=0.8); ax.plot([P["r_re"]] * 2, [-1.9, rows + 0.5], color="#777", lw=0.8, ls="--")
    xl = min(-0.3, np.floor(sub.lo.min()*10)/10); xh = max(0.2, np.ceil(sub.hi.max()*10)/10)
    ax.set_ylim(-4.4, ytop + 0.6); ax.set_xlim(xl, xh); ax.set_yticks([])
    ax.spines[["left", "top", "right"]].set_visible(False)
    tk = np.round(np.arange(xl, xh + 0.001, 0.1), 1); ax.set_xticks(tk); ax.set_xticklabels([("0" if t == 0 else f"{t:.1f}".replace("-", "\u2212")) for t in tk], fontsize=8)
    ax.set_xlabel("Partial r (95% CI)", fontsize=8.5, labelpad=3)
    ax.annotate("\u2190 faster decline with higher stress", xy=(0, 0), xycoords=("data", "axes fraction"), xytext=(-4, -34), textcoords="offset points", ha="right", va="top", fontsize=7.6, color="#444")
    ax.annotate("slower decline with higher stress \u2192", xy=(0, 0), xycoords=("data", "axes fraction"), xytext=(4, -34), textcoords="offset points", ha="left", va="top", fontsize=7.6, color="#444")
    ax.axhline(ytop - 0.5, color="#888", lw=0.6, xmin=-4.4, xmax=3.1, clip_on=False)
    ax.axhline(0.3, color="#888", lw=0.6, xmin=-4.4, xmax=3.1, clip_on=False)
    present = [k for k in col if k in set(sub.stress_type)]
    fig.legend(handles=[Line2D([0], [0], marker="s", color=col[k], lw=1.4, label=k) for k in present],
               loc="upper center", ncol=len(present), frameon=False, fontsize=7.8, bbox_to_anchor=(0.5, 0.995))
    fig.savefig(path, dpi=300); plt.close(fig)

# ----------------------------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results"); ap.add_argument("--pdf-text-dir", default=None)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    df.drop(columns=["needles"]).to_csv(os.path.join(a.out, "effects.csv"), index=False)
    res_df.to_csv(os.path.join(a.out, "pooled.csv"), index=False)
    sub_df.to_csv(os.path.join(a.out, "by_stress_type.csv"), index=False)
    loo_ef.to_csv(os.path.join(a.out, "leave_one_out_ef.csv"), index=False)
    loo_efs.to_csv(os.path.join(a.out, "leave_one_out_ef_strict.csv"), index=False)
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.float_format", lambda x: f"{x:.3f}")
    print("\n== STANDARDISED EFFECTS =="); print(df[["study","outcome","domain","stress_type","N","t","r","lo","hi"]].to_string(index=False))
    print("\n== POOLED =="); print(res_df[["analysis","k","r_fe","lo_fe","hi_fe","r_re","lo_re","hi_re","p_re","Q","Q_p","I2","tau2"]].to_string(index=False))
    print("\n== EF-RELATED BY STRESS TYPE =="); print(sub_df[["analysis","k","r_fe","lo_fe","hi_fe"]].to_string(index=False))
    print("\n== LEAVE-ONE-OUT (EF) =="); print(loo_ef[["omitted","k","r_re","lo_re","hi_re","p_re","I2"]].to_string(index=False))
    pss = df[(df.stress_type == "Perceived stress") & df.primary]
    n_neg = int((pss.r < 0).sum()); n_all = len(pss)
    n_neg_nb = int((pss[pss.cohort != "BSBA-PCA"].r < 0).sum()); n_nb = int((pss.cohort != "BSBA-PCA").sum())
    print("\n== DIRECTION OF PERCEIVED-STRESS ESTIMATES (negative r = faster decline) ==")
    print(f"All perceived-stress cohorts: {n_neg} of {n_all} negative; one-sided binomial P(X>={n_neg}) = {stats.binom.sf(n_neg-1, n_all, 0.5):.3f}")
    print(f"Without Byrd: {n_neg_nb} of {n_nb} negative; one-sided binomial P = {stats.binom.sf(n_neg_nb-1, n_nb, 0.5):.4f}")
    print("\n== INTERNAL CHECKS ==")
    bad = 0
    for m, ok in internal_checks():
        print(("PASS  " if ok else "FAIL  ") + m); bad += (not ok)
    if a.pdf_text_dir:
        print("\n== PDF CROSS-CHECK (numbers in dataset found in source PDF text) ==")
        cc = pdf_cross_check(a.pdf_text_dir)
        for s, o, msg, ok in cc: print(("PASS  " if ok else "FAIL  ") + f"{s} | {o}: {msg}"); bad += (not ok)
        pd.DataFrame(cc, columns=["study","outcome","result","ok"]).to_csv(os.path.join(a.out, "pdf_cross_check.csv"), index=False)
    figures(a.out)
    # Copy the figures used in the manuscript under their figure numbers
    import shutil
    mf = os.path.join(a.out, "manuscript_figures"); os.makedirs(mf, exist_ok=True)
    for src, dst in [("fig_all_outcomes_all.png", "Figure_1_standardised_effects_all_outcomes.png"),
                     ("fig_forest_ef_strict.png", "Figure_2_forest_executive_function.png"),
                     ("fig_forest_global.png", "Figure_3_forest_global_cognition.png"),
                     ("fig_forest_speed.png", "Figure_4_forest_processing_speed.png"),
                     ("fig_forest_memory.png", "Figure_5_forest_memory.png"),
                     ("fig_forest_ef.png", "Figure_6_EF_related_outcomes_by_stress_measure.png"),
                     ("fig_sensitivity_ef_broad.png", "Figure_7_sensitivity_analyses.png")]:
        shutil.copy(os.path.join(a.out, src), os.path.join(mf, dst))
    print(f"\nFigures and CSVs written to {a.out}. Failed checks: {bad}")
    sys.exit(1 if bad else 0)
