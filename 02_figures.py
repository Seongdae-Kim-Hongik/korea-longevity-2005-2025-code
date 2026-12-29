#!/usr/bin/env python3
"""Generate 4 publication-grade 300-DPI figures for W2-P2-1 ."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

import os
OUT = Path(os.environ.get("OUT_DIR", "outputs"))
FIG = Path(os.environ.get("FIG_DIR", "figures"))
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#CCCCCC",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.18,
})

with open(OUT / "master_results.json", "r", encoding="utf-8") as f:
    res = json.load(f)

lt = pd.read_csv(OUT / "national_life_tables_2005_2025.csv")
arr_c = pd.read_csv(OUT / "arriaga_cause_decomposition.csv")
arr_a = pd.read_csv(OUT / "arriaga_age_cause_decomposition.csv")
sexgap = pd.read_csv(OUT / "arriaga_sexgap_decomposition.csv")
prov = pd.read_csv(OUT / "provincial_life_tables_2005_2025.csv")

# Colorblind-safe Okabe-Ito palette
C_FEM = "#C44E52"
C_TOT = "#1F4E79"
C_MAL = "#2E8B57"
C_SHK = "#D95F02"
C_GRY = "#666666"

# =============================================================================
# FIGURE 1: 21-Year Life Expectancy Trajectory & Lifespan Disparity (e-dagger)
# =============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"wspace": 0.28})

for s_lab, col, mk, lw in [("Female", C_FEM, "o", 2.3), ("Total", C_TOT, "s", 2.5), ("Male", C_MAL, "^", 2.3)]:
    sub = lt[lt["sex"] == s_lab].sort_values("year")
    ax1.plot(sub["year"], sub["e0"], color=col, marker=mk, markersize=4.5, linewidth=lw, label=s_lab)

ax1.axvspan(2021.55, 2022.45, color="#FDEBD0", alpha=0.75, zorder=0, label="2022 Omicron shock")
ax1.annotate("2025 Female: 86.92", xy=(2025, 86.922), xytext=(2017.2, 87.95),
             fontsize=9, fontweight="bold", color=C_FEM,
             arrowprops=dict(arrowstyle="->", color=C_FEM, lw=1.0))
ax1.annotate("2022 Dip: 82.84\n(-0.98 yr vs 2021)", xy=(2022, 82.835), xytext=(2014.3, 81.1),
             fontsize=8.8, fontweight="bold", color="#A04000",
             bbox=dict(boxstyle="round,pad=0.25", fc="#FFF7EC", ec="#D95F02", lw=0.8),
             arrowprops=dict(arrowstyle="->", color="#D95F02", lw=1.0))
ax1.annotate("2025 Male: 81.33", xy=(2025, 81.331), xytext=(2018.8, 78.6),
             fontsize=9, fontweight="bold", color=C_MAL,
             arrowprops=dict(arrowstyle="->", color=C_MAL, lw=1.0))
ax1.annotate("Sex gap:\n6.73 -> 5.59 yr", xy=(2006, 78.3), xytext=(2005.5, 84.3),
             fontsize=8.8, color="#333333",
             bbox=dict(boxstyle="round,pad=0.25", fc="#F4F6F9", ec="#999999", lw=0.8))

ax1.set_title("A. Period Life Expectancy at Birth (e0), 2005–2025", loc="left", pad=10)
ax1.set_xlabel("Calendar Year")
ax1.set_ylabel("Life Expectancy at Birth (Years)")
ax1.set_xlim(2004.5, 2025.8)
ax1.set_ylim(74.0, 89.2)
ax1.set_xticks(range(2005, 2026, 4))
ax1.grid(axis="y", linestyle="--", alpha=0.35)
ax1.legend(loc="lower right", fontsize=8.8)

# Panel B: Lifespan Disparity e-dagger (Vaupel & Canudas-Romo)
for s_lab, col, mk, lw in [("Male", C_MAL, "^", 2.2), ("Total", C_TOT, "s", 2.4), ("Female", C_FEM, "o", 2.2)]:
    sub = lt[lt["sex"] == s_lab].sort_values("year")
    ax2.plot(sub["year"], sub["e_dagger"], color=col, marker=mk, markersize=4.5, linewidth=lw, label=f"{s_lab} e†")

ax2.axvspan(2021.55, 2022.45, color="#FDEBD0", alpha=0.75, zorder=0)
tot_sub = lt[lt["sex"] == "Total"].sort_values("year")
e_dag_05 = float(tot_sub[tot_sub["year"] == 2005]["e_dagger"].iloc[0])
e_dag_25 = float(tot_sub[tot_sub["year"] == 2025]["e_dagger"].iloc[0])
e_dag_22 = float(tot_sub[tot_sub["year"] == 2022]["e_dagger"].iloc[0])

ax2.annotate(f"Total 2005: {e_dag_05:.2f} yr", xy=(2005, e_dag_05), xytext=(2006.2, 11.75),
             fontsize=8.8, color=C_TOT, fontweight="bold",
             arrowprops=dict(arrowstyle="->", color=C_TOT, lw=0.9))
ax2.annotate(f"Total 2025: {e_dag_25:.2f} yr", xy=(2025, e_dag_25), xytext=(2017.0, 8.70),
             fontsize=8.8, color=C_TOT, fontweight="bold",
             arrowprops=dict(arrowstyle="->", color=C_TOT, lw=0.9))
ax2.annotate(f"2022 Omicron old-age dip\n(Total e† = {e_dag_22:.2f} yr)", xy=(2022, e_dag_22), xytext=(2012.2, 11.25),
             fontsize=8.5, color="#A04000",
             bbox=dict(boxstyle="round,pad=0.25", fc="#FFF7EC", ec="#D95F02", lw=0.8),
             arrowprops=dict(arrowstyle="->", color="#D95F02", lw=0.9))

ax2.set_title("B. Lifespan Disparity (e†, Life Years Lost at Death)", loc="left", pad=10)
ax2.set_xlabel("Calendar Year")
ax2.set_ylabel("Lifespan Disparity e† (Years)")
ax2.set_xlim(2004.5, 2025.8)
ax2.set_ylim(7.8, 13.6)
ax2.set_xticks(range(2005, 2026, 4))
ax2.grid(axis="y", linestyle="--", alpha=0.35)
ax2.legend(loc="upper right", fontsize=8.8)

fig.suptitle("Figure 1. National Period Life Expectancy and Lifespan Disparity in South Korea, 2005–2025 (N = 6,048,662 Deaths)",
             fontsize=12.5, fontweight="bold", y=1.02)
fig.savefig(FIG / "Fig1_Korea_LifeExpectancy_Disparity_2005_2025.png")
plt.close(fig)

# =============================================================================
# FIGURE 2: Exact Arriaga (1984) Cause & Age Decomposition Across 3 Regimes
# =============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.6), gridspec_kw={"wspace": 0.30, "width_ratios": [1.08, 1.0]})

cause_order = [
    ("Circulatory", "Circulatory (I00–I99)"),
    ("Cancers", "Cancers (C00–D48)"),
    ("Senility_IllDef", "Senility / Ill-Defined (R00–R99)"),
    ("Other_External", "Transport & External (excl. Suicide)"),
    ("Endocrine_Digestive", "Endocrine & Digestive (E, K)"),
    ("COVID19", "COVID-19 (U07, U10)"),
    ("Suicide", "Suicide (X60–X84)"),
    ("Respiratory", "Respiratory (J00–J99)"),
    ("Neuro_Dementia", "Dementia & Nervous (G, F01–F03)"),
    ("Other", "All Other Causes"),
]
c_keys = [k for k, _ in cause_order]
c_labs = [l for _, l in cause_order]

tot_arr = arr_c[arr_c["sex"] == "Total"].set_index("contrast")
y_pos = np.arange(len(c_keys))
h = 0.25

v_surge = [float(tot_arr.loc["2005_to_2019_Surge", k]) for k in c_keys]
v_shock = [float(tot_arr.loc["2019_to_2022_OmicronShock", k]) for k in c_keys]
v_reb = [float(tot_arr.loc["2022_to_2025_Rebound", k]) for k in c_keys]

ax1.barh(y_pos - h, v_surge, height=h, color="#1F4E79", label="2005→2019 Surge (+5.11 yr)")
ax1.barh(y_pos, v_shock, height=h, color="#D95F02", label="2019→2022 Omicron (−0.76 yr)")
ax1.barh(y_pos + h, v_reb, height=h, color="#2E8B57", label="2022→2025 Rebound (+1.35 yr)")
ax1.axvline(0, color="#333333", linewidth=1.0)

ax1.set_yticks(y_pos)
ax1.set_yticklabels(c_labs, fontsize=9.2)
ax1.invert_yaxis()
ax1.set_xlabel("Arriaga Contribution to Δe0 (Years)")
ax1.set_xlim(-0.98, 1.72)
ax1.set_title("A. Cause-Specific Contributions Across Three Regimes", loc="left", pad=10)
ax1.grid(axis="x", linestyle="--", alpha=0.35)
ax1.legend(loc="lower right", fontsize=8.6)

# Panel B: Age-Specific Arriaga Profile (0-4 through 95+)
a_tot = arr_a[arr_a["sex"] == "Total"]
ages_lbl = a_tot[a_tot["contrast"] == "2005_to_2019_Surge"].sort_values("age_idx")["age_group"].values
x_age = np.arange(len(ages_lbl))

s_age = a_tot[a_tot["contrast"] == "2005_to_2019_Surge"].sort_values("age_idx")["delta_age"].values
o_age = a_tot[a_tot["contrast"] == "2019_to_2022_OmicronShock"].sort_values("age_idx")["delta_age"].values
r_age = a_tot[a_tot["contrast"] == "2022_to_2025_Rebound"].sort_values("age_idx")["delta_age"].values

ax2.plot(x_age, s_age, color="#1F4E79", marker="o", markersize=4.5, lw=2.2, label="2005→2019 Surge")
ax2.fill_between(x_age, 0, s_age, color="#1F4E79", alpha=0.10)
ax2.plot(x_age, o_age, color="#D95F02", marker="s", markersize=4.5, lw=2.2, label="2019→2022 Omicron")
ax2.fill_between(x_age, 0, o_age, color="#D95F02", alpha=0.15)
ax2.plot(x_age, r_age, color="#2E8B57", marker="^", markersize=4.5, lw=2.2, label="2022→2025 Rebound")
ax2.axhline(0, color="#333333", linewidth=1.0)

ax2.annotate("Omicron losses\nconcentrated at 75+", xy=(17, o_age[17]), xytext=(10.0, -0.255),
             fontsize=8.6, color="#A04000", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.22", fc="#FFF7EC", ec="#D95F02", lw=0.8),
             arrowprops=dict(arrowstyle="->", color="#D95F02", lw=0.9))
ax2.annotate("Peak pre-pandemic\ngains at 65–84", xy=(15, s_age[15]), xytext=(9.2, 0.76),
             fontsize=8.6, color="#1F4E79", fontweight="bold",
             arrowprops=dict(arrowstyle="->", color="#1F4E79", lw=0.9))

ax2.set_xticks(x_age[::2])
ax2.set_xticklabels(ages_lbl[::2], rotation=40, ha="right", fontsize=8.8)
ax2.set_xlabel("Age Group (Years)")
ax2.set_ylabel("Age-Specific Contribution to Δe0 (Years)")
ax2.set_ylim(-0.32, 0.90)
ax2.set_title("B. Age-Specific Arriaga Decomposition Profile (0–4 to 95+)", loc="left", pad=10)
ax2.grid(axis="y", linestyle="--", alpha=0.35)
ax2.legend(loc="upper left", fontsize=8.8)

fig.suptitle("Figure 2. Exact Arriaga Age- and Cause-of-Death Decomposition of Korean Life Expectancy Changes, 2005–2025",
             fontsize=12.5, fontweight="bold", y=1.02)
fig.savefig(FIG / "Fig2_Arriaga_Age_Cause_Decomposition.png")
plt.close(fig)

# =============================================================================
# FIGURE 3: Lee-Carter Pandemic Counterfactual (2020-2025) & 2035 Forecast
# =============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), gridspec_kw={"wspace": 0.27})

# Panel A: Pre-pandemic 2005-2019 Lee-Carter counterfactual vs Observed 2020-2025 (Total)
tot_lt = lt[lt["sex"] == "Total"].sort_values("year")
lc_pre = res["lee_carter"]["Total"]["pre_pandemic_backtest"]
cf_yrs = lc_pre["forecast_years"]
cf_mean = lc_pre["e0_fc_mean"]
cf_lo = lc_pre["e0_fc_lo"]
cf_hi = lc_pre["e0_fc_hi"]

ax1.plot(tot_lt["year"], tot_lt["e0"], color=C_TOT, marker="o", markersize=4.5, lw=2.3, label="Observed Total e0 (2005–2025)")
# Bridge from 2019
y_2019 = float(tot_lt[tot_lt["year"] == 2019]["e0"].iloc[0])
ax1.plot([2019] + cf_yrs, [y_2019] + cf_mean, color="#D95F02", linestyle="--", lw=2.2, label="Pre-Pandemic LC Counterfactual")
ax1.fill_between(cf_yrs, cf_lo, cf_hi, color="#D95F02", alpha=0.18, label="Counterfactual 95% PI")

ax1.annotate("2022 Deficit: −1.49 yr\n(+56,460 excess deaths)", xy=(2022, 82.835), xytext=(2011.2, 80.5),
             fontsize=8.6, fontweight="bold", color="#A04000",
             bbox=dict(boxstyle="round,pad=0.25", fc="#FFF7EC", ec="#D95F02", lw=0.8),
             arrowprops=dict(arrowstyle="->", color="#D95F02", lw=1.0))
ax1.annotate("2025 Persistent Gap:\n−1.01 yr vs pre-COVID trend\n(Cumulative 2020–25: +159,226 deaths)",
             xy=(2025, 84.188), xytext=(2008.2, 84.55),
             fontsize=8.4, color="#1F4E79", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.25", fc="#EEF4FA", ec="#1F4E79", lw=0.8),
             arrowprops=dict(arrowstyle="->", color="#1F4E79", lw=0.9))

ax1.set_title("A. Pre-Pandemic Lee–Carter Backtest (2020–2025)", loc="left", pad=10)
ax1.set_xlabel("Calendar Year")
ax1.set_ylabel("Life Expectancy at Birth e0 (Years)")
ax1.set_xlim(2004.5, 2025.8)
ax1.set_ylim(78.0, 86.8)
ax1.set_xticks(range(2005, 2026, 4))
ax1.grid(axis="y", linestyle="--", alpha=0.35)
ax1.legend(loc="lower right", fontsize=8.4)

# Panel B: Full 2005-2025 Lee-Carter Probabilistic Forecasts (2026-2035) by Sex
fc_yrs = res["lee_carter"]["Total"]["full_2005_2025"]["forecast_years"]
for s_lab, col in [("Female", C_FEM), ("Total", C_TOT), ("Male", C_MAL)]:
    sub = lt[lt["sex"] == s_lab].sort_values("year")
    lc_f = res["lee_carter"][s_lab]["full_2005_2025"]
    y25 = float(sub[sub["year"] == 2025]["e0"].iloc[0])
    ax2.plot(sub["year"], sub["e0"], color=col, lw=2.2, label=f"{s_lab} observed & forecast")
    ax2.plot([2025] + fc_yrs, [y25] + lc_f["e0_fc_mean"], color=col, linestyle="--", lw=2.1)
    ax2.fill_between(fc_yrs, lc_f["e0_fc_lo"], lc_f["e0_fc_hi"], color=col, alpha=0.16)

ax2.axhline(90.0, color="#444444", linestyle=":", lw=1.2)
ax2.text(2005.4, 90.25, "90-year longevity threshold (Kontis et al. 2017 benchmark)", fontsize=8.4, color="#444444", style="italic")

# Clean right-edge annotations (no overlap!)
ax2.text(2035.3, 88.67, "88.67\n(86.5–90.3)", fontsize=8.4, color=C_FEM, fontweight="bold", va="center")
ax2.text(2035.3, 86.11, "86.11\n(84.4–87.9)", fontsize=8.4, color=C_TOT, fontweight="bold", va="center")
ax2.text(2035.3, 83.41, "83.41\n(81.5–85.2)", fontsize=8.4, color=C_MAL, fontweight="bold", va="center")

ax2.axvline(2025.5, color="#888888", linestyle="-.", lw=0.9)
ax2.text(2026.0, 88.85, "Forecast\n2026–2035", fontsize=8.3, color="#555555", va="top")

ax2.set_title("B. Probabilistic Lee–Carter Forecasts to 2035 (500-Draw PI)", loc="left", pad=10)
ax2.set_xlabel("Calendar Year")
ax2.set_ylabel("Life Expectancy at Birth e0 (Years)")
ax2.set_xlim(2004.5, 2040.2)
ax2.set_ylim(74.2, 91.6)
ax2.set_xticks([2005, 2010, 2015, 2020, 2025, 2030, 2035])
ax2.grid(axis="y", linestyle="--", alpha=0.35)
ax2.legend(loc="lower right", fontsize=8.4)

fig.suptitle("Figure 3. Lee–Carter SVD Counterfactual Excess Mortality (2020–2025) and Probabilistic Longevity Forecasts (2026–2035)",
             fontsize=12.3, fontweight="bold", y=1.02)
fig.savefig(FIG / "Fig3_LeeCarter_Counterfactual_and_2035_Forecast.png")
plt.close(fig)

# =============================================================================
# FIGURE 4: 16-Province Beta-Convergence & Sex-Gap Decomposition
# =============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), gridspec_kw={"wspace": 0.30})

p05 = prov[(prov["year"] == 2005) & (prov["prov"] != 29)].set_index("prov")
p25 = prov[(prov["year"] == 2025) & (prov["prov"] != 29)].set_index("prov")
conv = p05[["province", "e0", "is_capital_region"]].rename(columns={"e0": "e0_05"}).join(p25[["e0"]].rename(columns={"e0": "e0_25"}))
conv["gain"] = conv["e0_25"] - conv["e0_05"]

cap = conv[conv["is_capital_region"] == 1]
noncap = conv[conv["is_capital_region"] == 0]
ax1.scatter(noncap["e0_05"], noncap["gain"], s=65, color="#1F4E79", edgecolor="white", linewidth=0.8, zorder=3, label="Non-Capital Provinces (n=13)")
ax1.scatter(cap["e0_05"], cap["gain"], s=85, marker="D", color="#D95F02", edgecolor="white", linewidth=0.8, zorder=4, label="Capital Region (Seoul/Incheon/Gyeonggi)")

# OLS fit line
xs = np.linspace(conv["e0_05"].min() - 0.15, conv["e0_05"].max() + 0.15, 100)
b1 = res["provincial_convergence"]["beta_slope"]
b0 = float(conv["gain"].mean() - b1 * conv["e0_05"].mean())
ax1.plot(xs, b0 + b1 * xs, color="#444444", linestyle="--", lw=1.6, zorder=2, label=f"β-convergence slope = {b1:.3f} (p = 0.0075)")

# Clean non-overlapping anchor province labels with short leader lines
label_offsets = {
    "Seoul": (-14, 12),
    "Jeju": (14, -14),
    "Gyeonggi": (12, 8),
    "Incheon": (12, 12),
    "Busan": (-26, -20),
    "Gangwon": (14, 14),
    "Gyeongnam": (-6, 18),
}
for _, row in conv.iterrows():
    nm = row["province"]
    if nm in label_offsets:
        dx_p, dy_p = label_offsets[nm]
        ax1.annotate(nm, xy=(row["e0_05"], row["gain"]), xytext=(dx_p, dy_p),
                     textcoords="offset points", fontsize=8.4, color="#222222",
                     fontweight="bold" if row["is_capital_region"] == 1 else "normal",
                     arrowprops=dict(arrowstyle="-", color="#888888", lw=0.7))

ax1.text(0.03, 0.04,
         "σ-convergence: SD(e0) 0.817 → 0.667 yr\nCapital-Region WCB advantage: +1.04 yr (p = 0.030)",
         transform=ax1.transAxes, fontsize=8.5,
         bbox=dict(boxstyle="round,pad=0.3", fc="#F7F9FC", ec="#888888", lw=0.8))
ax1.set_title("A. 16-Province Longevity Convergence (2005–2025)", loc="left", pad=10)
ax1.set_xlabel("Baseline Provincial Life Expectancy e0 in 2005 (Years)")
ax1.set_ylabel("21-Year Life Expectancy Gain, 2005→2025 (Years)")
ax1.set_xlim(77.0, 80.5)
ax1.set_ylim(4.65, 6.65)
ax1.grid(True, linestyle="--", alpha=0.30)
ax1.legend(loc="upper right", fontsize=8.3)

# Panel B: Sex Gap Narrowing Cause Decomposition (2005 vs 2025)
sg05 = sexgap[sexgap["year"] == 2005].iloc[0]
sg25 = sexgap[sexgap["year"] == 2025].iloc[0]
sg_causes = [
    ("Cancers", "Cancers"),
    ("Circulatory", "Circulatory"),
    ("Respiratory", "Respiratory"),
    ("Endocrine_Digestive", "Endocrine & Dig."),
    ("Suicide", "Suicide"),
    ("Other_External", "Other External"),
    ("Senility_IllDef", "Senility / Ill-Def."),
    ("Other", "Other + Neuro/COVID"),
]
labels_sg = [l for _, l in sg_causes]
v05 = [float(sg05[k]) if k != "Other" else float(sg05["Other"] + sg05["Neuro_Dementia"] + sg05["COVID19"]) for k, _ in sg_causes]
v25 = [float(sg25[k]) if k != "Other" else float(sg25["Other"] + sg25["Neuro_Dementia"] + sg25["COVID19"]) for k, _ in sg_causes]

y_sg = np.arange(len(labels_sg))
bh = 0.34
ax2.barh(y_sg - bh / 2, v05, height=bh, color="#5B84B1", label="2005 Female–Male Gap (6.73 yr)")
ax2.barh(y_sg + bh / 2, v25, height=bh, color="#C44E52", label="2025 Female–Male Gap (5.59 yr)")

for i, (a, b) in enumerate(zip(v05, v25)):
    ax2.text(max(a, b) + 0.04, i, f"{b - a:+.2f}", va="center", fontsize=8.2,
             color=("#B03A2E" if (b - a) > 0.05 else "#1E8449"), fontweight="bold")

ax2.set_yticks(y_sg)
ax2.set_yticklabels(labels_sg, fontsize=9.2)
ax2.invert_yaxis()
ax2.set_xlabel("Arriaga Contribution to Female–Male e0 Gap (Years)")
ax2.set_xlim(0, 3.15)
ax2.set_title("B. Cause Drivers of Sex-Gap Narrowing (2005 vs 2025)", loc="left", pad=10)
ax2.grid(axis="x", linestyle="--", alpha=0.35)
ax2.legend(loc="lower right", fontsize=8.3)
fig.suptitle("Figure 4. Subnational Longevity Convergence, and Sex-Gap Decomposition",
             fontsize=12.3, fontweight="bold", y=1.02)
fig.savefig(FIG / "Fig4_Provincial_Convergence_and_Sex_Gap.png")
plt.close(fig)

print("Generated all 4 figures cleanly!")
