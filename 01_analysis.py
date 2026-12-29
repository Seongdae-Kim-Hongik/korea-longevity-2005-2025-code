#!/usr/bin/env python3
"""Life tables, Arriaga decomposition, Lee-Carter models and provincial convergence, Korea 2005-2025.

Inputs (not distributed here):
  DEATH_PQ   Statistics Korea MDIS cause-of-death annual microdata (Type A), one parquet file
  KOSIS_DIR  folder with KOSIS mid-year population tables DT_1B040M5 and DT_1B040M5_1 (CSV)
Set both as environment variables. OUT_DIR defaults to ./outputs.
"""
import os, sys, json, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
import statsmodels.api as sm

warnings.filterwarnings("ignore")

OUT = Path(os.environ.get("OUT_DIR", "outputs"))
OUT.mkdir(parents=True, exist_ok=True)
DEATH_PQ = Path(os.environ["DEATH_PQ"])
KOSIS_DIR = Path(os.environ["KOSIS_DIR"])

# 20 abridged age groups: 0-4, 5-9, ..., 90-94, 95+
AGE_BOUNDS = [(0, 4), (5, 9), (10, 14), (15, 19), (20, 24), (25, 29),
              (30, 34), (35, 39), (40, 44), (45, 49), (50, 54), (55, 59),
              (60, 64), (65, 69), (70, 74), (75, 79), (80, 84), (85, 89),
              (90, 94), (95, 200)]
AGE_LABELS = [f"{a}-{b}" if b < 200 else "95+" for a, b in AGE_BOUNDS]
C3_TO_IDX = {
    20: 0, 50: 1, 70: 2, 100: 3, 120: 4, 130: 5, 150: 6, 160: 7, 180: 8, 190: 9,
    210: 10, 230: 11, 260: 12, 280: 13, 310: 14, 330: 15, 360: 16, 380: 17, 410: 18,
    430: 19, 440: 19  # 95-99 + 100+ -> 95+
}
CAUSES = [
    "Cancers", "Circulatory", "Respiratory", "Neuro_Dementia", "COVID19",
    "Suicide", "Other_External", "Endocrine_Digestive", "Senility_IllDef", "Other"
]
PROV_NAMES = {
    11: "Seoul", 21: "Busan", 22: "Daegu", 23: "Incheon", 24: "Gwangju",
    25: "Daejeon", 26: "Ulsan", 29: "Sejong", 31: "Gyeonggi", 32: "Gangwon",
    33: "Chungbuk", 34: "Chungnam", 35: "Jeonbuk", 36: "Jeonnam",
    37: "Gyeongbuk", 38: "Gyeongnam", 39: "Jeju"
}


def load_kosis_pop():
    cols = ["PRD_DE", "C1", "C2", "C3", "DT"]
    d1 = pd.read_csv(KOSIS_DIR / "DT_1B040M5_주민등록연앙인구_시군구_성_연령5세별_2005_2023.csv", usecols=cols, low_memory=False)
    d2 = pd.read_csv(KOSIS_DIR / "DT_1B040M5_1_주민등록연앙인구_시군구_성_연령5세별_2023_2025.csv", usecols=cols, low_memory=False)
    df = pd.concat([d1[d1["PRD_DE"] < 2023], d2], ignore_index=True)
    df["DT"] = pd.to_numeric(df["DT"], errors="coerce")
    df = df[df["C3"].isin(C3_TO_IDX.keys()) & df["C2"].isin([0, 1, 2])].copy()
    valid_c1 = [0] + list(PROV_NAMES.keys())
    df = df[df["C1"].isin(valid_c1)].copy()
    df["age_idx"] = df["C3"].map(C3_TO_IDX)
    pop = df.groupby(["PRD_DE", "C1", "C2", "age_idx"], as_index=False)["DT"].sum()
    pop.rename(columns={"PRD_DE": "year", "C1": "prov", "C2": "sex", "DT": "pop"}, inplace=True)
    return pop


def classify_causes(c1_series, c2_series):
    c1 = c1_series.fillna("").astype(str).str.strip().str.upper()
    c2 = c2_series.fillna("").astype(str).str.strip().str.upper()
    # Coalesce external cause from 사망원인2코드 when 사망원인1코드 is injury nature (S/T) or blank
    is_st = c1.str.startswith(("S", "T")) | (c1 == "")
    code = np.where(is_st & (c2 != ""), c2, c1)
    s = pd.Series(code, index=c1.index)

    out = np.full(len(s), "Other", dtype=object)
    # Order carefully
    m_c = s.str.startswith("C") | s.str.match(r"^D[0-4]")
    m_i = s.str.startswith("I")
    m_j = s.str.startswith("J")
    m_neuro = s.str.startswith("G") | s.str.startswith(("F01", "F02", "F03"))
    m_covid = s.str.startswith(("U07", "U10"))
    m_suic = s.str.match(r"^X(6[0-9]|7[0-9]|8[0-4])")
    m_ext = s.str.startswith(("V", "W", "X", "Y")) & (~m_suic)
    m_ed = s.str.startswith(("E", "K"))
    m_r = s.str.startswith("R")

    out[m_c] = "Cancers"
    out[m_i] = "Circulatory"
    out[m_j] = "Respiratory"
    out[m_neuro] = "Neuro_Dementia"
    out[m_covid] = "COVID19"
    out[m_suic] = "Suicide"
    out[m_ext] = "Other_External"
    out[m_ed] = "Endocrine_Digestive"
    out[m_r] = "Senility_IllDef"
    return out


WEBB6 = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])


def wild_cluster_bootstrap_wls(y, X, treat_idx, clusters, weights=None, B=999, seed=42):
    """
    Exact Wild Cluster Bootstrap (Restricted null imposition WCR with Webb 6-point weights)
    for WLS linear models with few clusters.
    Returns dict: beta, se_cr, t_obs, p_asymp, p_wcb, ci_wcb_lo, ci_wcb_hi, n_clusters.
    """
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    n, k = X.shape
    if weights is None:
        w = np.ones(n, dtype=float)
    else:
        w = np.asarray(weights, dtype=float)
    sw = np.sqrt(w)
    Xw = X * sw[:, None]
    yw = y * sw

    # Unrestricted WLS
    XtX_inv = np.linalg.pinv(Xw.T @ Xw)
    beta_hat = XtX_inv @ (Xw.T @ yw)
    resid_w = yw - Xw @ beta_hat

    # Cluster mapping
    uniq_c, c_idx = np.unique(clusters, return_inverse=True)
    G = len(uniq_c)

    def cr_se_t(b_vec, rw):
        # CR1 cluster-robust variance matrix: (G/(G-1)) * ((n-1)/(n-k)) * (X'X)^-1 (sum_g s_g s_g') (X'X)^-1
        scores = Xw * rw[:, None]
        # Aggregate scores by cluster
        Sg = np.zeros((G, k), dtype=float)
        np.add.at(Sg, c_idx, scores)
        meat = Sg.T @ Sg
        dfc = (G / max(G - 1, 1)) * ((n - 1) / max(n - k, 1))
        V = dfc * (XtX_inv @ meat @ XtX_inv)
        se = float(np.sqrt(max(V[treat_idx, treat_idx], 1e-18)))
        return se

    se_obs = cr_se_t(beta_hat, resid_w)
    b_obs = float(beta_hat[treat_idx])
    t_obs = b_obs / se_obs
    p_asymp = float(2.0 * stats.t.sf(abs(t_obs), df=max(G - 1, 1)))

    # Restricted WLS (imposing H0: beta[treat_idx] = 0)
    mask_r = np.arange(k) != treat_idx
    Xr = Xw[:, mask_r]
    br = np.linalg.pinv(Xr.T @ Xr) @ (Xr.T @ yw)
    yhat_r = Xr @ br
    er_w = yw - yhat_r

    # Precompute cluster-level projections for ultra-fast vectorized WCB!
    # For each bootstrap draw b: y*_w = yhat_r + v_g * er_w
    # Since Xw' yhat_r is orthogonal to Xr but not necessarily treat col, compute directly:
    # beta* = XtX_inv @ Xw' y*_w = beta_r_full + XtX_inv @ (sum_g v_g * S_r_g)
    # where S_r_g = sum_{i in g} Xw_i * er_w_i
    S_r_g = np.zeros((G, k), dtype=float)
    np.add.at(S_r_g, c_idx, Xw * er_w[:, None])
    # Also need M_g = sum_{i in g} Xw_i Xw_i' for exact CR residuals per bootstrap draw
    # Exact fast cluster-score identity:
    # For each cluster g, score*_g = sum_{i in g} Xw_i (v_g er_w_i - Xw_i' delta_b) = v_g S_r_g - M_g delta_b
    # where delta_b = beta*_b - beta_r_full = XtX_inv @ (sum_h v_h S_r_h)
    M_g = np.einsum("ij,ik->ijk", Xw, Xw)
    Mg_sum = np.zeros((G, k, k), dtype=float)
    np.add.at(Mg_sum, c_idx, M_g)
    dfc = (G / max(G - 1, 1)) * ((n - 1) / max(n - k, 1))

    rng = np.random.default_rng(seed)
    t_boots = np.empty(B, dtype=float)
    b_boots = np.empty(B, dtype=float)
    for b in range(B):
        v = rng.choice(WEBB6, size=G, replace=True)
        delta_b = XtX_inv @ (v @ S_r_g)
        b_star = float(delta_b[treat_idx])
        Sg_star = v[:, None] * S_r_g - np.einsum("gij,j->gi", Mg_sum, delta_b)
        meat_s = Sg_star.T @ Sg_star
        V_s = dfc * (XtX_inv @ meat_s @ XtX_inv)
        se_s = float(np.sqrt(max(V_s[treat_idx, treat_idx], 1e-18)))
        t_boots[b] = b_star / se_s
        b_boots[b] = b_star

    p_wcb = float((np.sum(np.abs(t_boots) >= abs(t_obs)) + 1.0) / (B + 1.0))
    # Symmetric percentile-t CI centered at b_obs
    t_crit = float(np.quantile(np.abs(t_boots), 0.95))
    return {
        "beta": b_obs,
        "se_cr": se_obs,
        "t_obs": t_obs,
        "p_asymp": p_asymp,
        "p_wcb": p_wcb,
        "ci_wcb_lo": b_obs - t_crit * se_obs,
        "ci_wcb_hi": b_obs + t_crit * se_obs,
        "n_clusters": G,
    }


def build_life_table(mx, ax=None):
    """Exact abridged life table (Preston et al. 2001) for 20 age groups (0-4,...,90-94,95+)."""
    n_ages = len(mx)
    n = np.array([5.0] * (n_ages - 1) + [np.inf])
    if ax is None:
        ax = np.array([0.55] + [2.5] * (n_ages - 2) + [np.nan])
    mx = np.clip(np.asarray(mx, dtype=float), 1e-9, 5.0)
    qx = np.zeros(n_ages)
    for i in range(n_ages - 1):
        qx[i] = (n[i] * mx[i]) / (1.0 + (n[i] - ax[i]) * mx[i])
        qx[i] = min(max(qx[i], 0.0), 1.0)
    qx[-1] = 1.0

    lx = np.zeros(n_ages)
    lx[0] = 1.0
    for i in range(n_ages - 1):
        lx[i + 1] = lx[i] * (1.0 - qx[i])

    dx = np.zeros(n_ages)
    dx[:-1] = lx[:-1] - lx[1:]
    dx[-1] = lx[-1]

    Lx = np.zeros(n_ages)
    for i in range(n_ages - 1):
        Lx[i] = n[i] * lx[i + 1] + ax[i] * dx[i]
    a_open = 1.0 / mx[-1]
    Lx[-1] = lx[-1] * a_open

    Tx = np.cumsum(Lx[::-1])[::-1]
    ex = Tx / np.maximum(lx, 1e-12)

    # Lifespan disparity e-dagger (Vaupel & Canudas-Romo 2003): sum dx * e(x + ax)
    # Approximate e(x + ax) linearly between ex[i] and ex[i+1]
    ax_eff = ax.copy()
    ax_eff[-1] = a_open
    e_dagger = 0.0
    for i in range(n_ages - 1):
        frac = ax_eff[i] / n[i]
        e_mid = ex[i] * (1.0 - frac) + ex[i + 1] * frac
        e_dagger += dx[i] * e_mid
    e_dagger += dx[-1] * (0.5 * ex[-1])

    # Lifespan Gini G0 (Shkolnikov et al. 2003 discrete approximation)
    x_bar = np.array([a for a, _ in AGE_BOUNDS], dtype=float) + ax_eff
    # Pairwise mean absolute difference / (2 * e0)
    diff_mat = np.abs(x_bar[:, None] - x_bar[None, :])
    gini = 0.5 * np.sum((dx[:, None] * dx[None, :]) * diff_mat) / ex[0]

    # Adult modal age at death (from age 10+ density dx/n)
    dens = dx[:-1] / 5.0
    m_idx = 2 + int(np.argmax(dens[2:]))
    modal_age = AGE_BOUNDS[m_idx][0] + 2.5

    return {
        "mx": mx, "qx": qx, "lx": lx, "dx": dx, "Lx": Lx, "Tx": Tx, "ex": ex,
        "e0": float(ex[0]), "e65": float(ex[13]), "e80": float(ex[16]),
        "e_dagger": float(e_dagger), "gini": float(gini), "modal_age": float(modal_age)
    }


def arriaga_decompose(lt1, lt2, cause_shares1, cause_shares2):
    """Exact Arriaga (1984) age x cause decomposition of e0(2) - e0(1)."""
    n_ages = len(lt1["lx"])
    l1, L1, T1 = lt1["lx"], lt1["Lx"], lt1["Tx"]
    l2, L2, T2 = lt2["lx"], lt2["Lx"], lt2["Tx"]

    delta_age = np.zeros(n_ages)
    for i in range(n_ages - 1):
        direct = (l1[i] / l1[0]) * ((L2[i] / l2[i]) - (L1[i] / l1[i]))
        indirect = (T2[i + 1] / l1[0]) * ((l1[i] / l2[i]) - (l1[i + 1] / l2[i + 1]))
        delta_age[i] = direct + indirect
    # Open interval
    delta_age[-1] = (l1[-1] / l1[0]) * ((T2[-1] / l2[-1]) - (T1[-1] / l1[-1]))

    # Cause decomposition within each age x
    m1 = lt1["mx"]
    m2 = lt2["mx"]
    n_causes = cause_shares1.shape[1]
    delta_age_cause = np.zeros((n_ages, n_causes))
    for i in range(n_ages):
        dm = m2[i] - m1[i]
        if abs(dm) > 1e-12:
            mc1 = m1[i] * cause_shares1[i]
            mc2 = m2[i] * cause_shares2[i]
            delta_age_cause[i] = delta_age[i] * ((mc2 - mc1) / dm)
        else:
            delta_age_cause[i] = 0.0
    return delta_age, delta_age_cause


def fit_lee_carter(M_mat, years, forecast_years, ax_ref, n_boot=500, seed=42):
    """
    Lee-Carter (1992) SVD model: log(m_{x,t}) = a_x + b_x k_t + eps_{x,t}.
    M_mat: shape (n_ages, n_years).
    """
    logM = np.log(np.clip(M_mat, 1e-8, None))
    a_x = logM.mean(axis=1)
    Z = logM - a_x[:, None]
    U, s, Vt = np.linalg.svd(Z, full_matrices=False)
    b_raw = U[:, 0]
    k_raw = s[0] * Vt[0, :]
    # Identify: sum(b_x) = 1, sum(k_t) = 0; orient so b_x positive on average
    sign = 1.0 if b_raw.sum() > 0 else -1.0
    b_x = (sign * b_raw) / (sign * b_raw).sum()
    k_t = (sign * k_raw) * (sign * b_raw).sum()
    k_t = k_t - k_t.mean()

    var_explained = float((s[0] ** 2) / np.sum(s ** 2))

    # Random walk with drift: k_t = k_{t-1} + d + e_t
    dk = np.diff(k_t)
    drift = float(dk.mean())
    sigma = float(dk.std(ddof=1))
    se_drift = sigma / np.sqrt(len(dk))

    h = len(forecast_years)
    rng = np.random.default_rng(seed)
    k_last = k_t[-1]

    # Point forecast
    k_fc_mean = np.array([k_last + (step + 1) * drift for step in range(h)])
    e0_fc_mean = []
    for kf in k_fc_mean:
        mx_f = np.exp(a_x + b_x * kf)
        e0_fc_mean.append(build_life_table(mx_f, ax=ax_ref)["e0"])

    # Bootstrap 95% PI (including drift estimation uncertainty + innovation variance)
    e0_boots = np.zeros((n_boot, h))
    k_boots = np.zeros((n_boot, h))
    for b in range(n_boot):
        d_b = rng.normal(drift, se_drift)
        eps_b = rng.normal(0.0, sigma, size=h)
        kb = k_last + np.cumsum(d_b + eps_b)
        k_boots[b] = kb
        for j in range(h):
            mx_b = np.exp(a_x + b_x * kb[j])
            e0_boots[b, j] = build_life_table(mx_b, ax=ax_ref)["e0"]

    return {
        "years": [int(y) for y in years],
        "forecast_years": [int(y) for y in forecast_years],
        "a_x": a_x.tolist(), "b_x": b_x.tolist(), "k_t": k_t.tolist(),
        "var_explained_pct": round(var_explained * 100.0, 2),
        "drift": round(drift, 4), "sigma": round(sigma, 4),
        "k_fc_mean": k_fc_mean.tolist(),
        "k_fc_lo": np.percentile(k_boots, 2.5, axis=0).tolist(),
        "k_fc_hi": np.percentile(k_boots, 97.5, axis=0).tolist(),
        "e0_fc_mean": [round(v, 3) for v in e0_fc_mean],
        "e0_fc_lo": [round(v, 3) for v in np.percentile(e0_boots, 2.5, axis=0)],
        "e0_fc_hi": [round(v, 3) for v in np.percentile(e0_boots, 97.5, axis=0)],
    }


def main():
    print("Loading KOSIS 5-year age x sex x province mid-year populations (2005–2025)...")
    pop = load_kosis_pop()
    print(f"  KOSIS pop rows: {len(pop):,}, years: {pop['year'].min()}-{pop['year'].max()}")

    print("Loading MDIS Death Registry (2001–2025)...")
    use_cols = [
        "연도", "성별코드", "사망각세연령(결측값999포함)", "사망자주소행정구역시도코드",
        "사망원인1코드", "사망원인2코드"
    ]
    raw = pd.read_parquet(DEATH_PQ, columns=use_cols)
    n_raw_all = len(raw)
    raw["year"] = pd.to_numeric(raw["연도"], errors="coerce").astype("Int64")
    raw["sex"] = pd.to_numeric(raw["성별코드"], errors="coerce").astype("Int64")
    raw["age"] = pd.to_numeric(raw["사망각세연령(결측값999포함)"], errors="coerce")
    raw["prov"] = pd.to_numeric(raw["사망자주소행정구역시도코드"], errors="coerce").astype("Int64")

    # Clean analytic sample: 2005-2025 (matching exact KOSIS denominators), valid age (<999) and sex (1,2)
    df = raw[(raw["year"] >= 2005) & (raw["year"] <= 2025) & (raw["age"] >= 0) & (raw["age"] < 200) & raw["sex"].isin([1, 2])].copy()
    n_analytic = len(df)
    n_dropped_age = int(((raw["year"] >= 2005) & (raw["year"] <= 2025) & ((raw["age"] >= 200) | raw["age"].isna())).sum())
    print(f"  Total 2001-2025 deaths: {n_raw_all:,} | Analytic 2005-2025 valid deaths: {n_analytic:,} (dropped unknown age: {n_dropped_age})")

    df["cause"] = classify_causes(df["사망원인1코드"], df["사망원인2코드"])
    # Map exact age to 20 age groups
    age_bins = [-1] + [b for _, b in AGE_BOUNDS[:-1]] + [300]
    df["age_idx"] = pd.cut(df["age"], bins=age_bins, labels=False).astype(int)

    # Empirical a_0 for 0-4 age group by sex
    ax_by_sex = {}
    for s_code in [0, 1, 2]:
        sub0 = df[df["age_idx"] == 0] if s_code == 0 else df[(df["age_idx"] == 0) & (df["sex"] == s_code)]
        # deaths at age 0 are assigned 0.12 years; ages 1-4 are assigned age + 0.5
        a0_exact = float(np.where(sub0["age"] == 0, 0.12, sub0["age"] + 0.5).mean())
        ax_arr = np.array([a0_exact] + [2.5] * 18 + [np.nan])
        ax_by_sex[s_code] = ax_arr
    print("  Empirical a_{0-4}:", {k: round(float(v[0]), 3) for k, v in ax_by_sex.items()})

    # -------------------------------------------------------------------------
    # DESIGN 1: National Period Life Tables (2005–2025) by Sex (0=Total, 1=Male, 2=Female)
    # -------------------------------------------------------------------------
    years = list(range(2005, 2026))
    lt_rows = []
    lt_store = {}       # (sex, year) -> lt dict
    cs_store = {}       # (sex, year) -> (20, 10) cause shares
    mx_mats = {0: np.zeros((20, len(years))), 1: np.zeros((20, len(years))), 2: np.zeros((20, len(years)))}

    # Pre-aggregate deaths by year, sex, age_idx, cause
    d_agg = df.groupby(["year", "sex", "age_idx", "cause"]).size().unstack(fill_value=0)
    for c in CAUSES:
        if c not in d_agg.columns:
            d_agg[c] = 0
    d_agg = d_agg[CAUSES]
    d_tot_sex = d_agg.groupby(["year", "age_idx"]).sum()

    pop_nat = pop[pop["prov"] == 0].set_index(["year", "sex", "age_idx"])["pop"]

    for s_code, s_label in [(0, "Total"), (1, "Male"), (2, "Female")]:
        for y_idx, yr in enumerate(years):
            deaths_ac = np.zeros((20, len(CAUSES)))
            pop_a = np.zeros(20)
            for a in range(20):
                pop_a[a] = float(pop_nat.loc[(yr, s_code, a)])
                if s_code == 0:
                    if (yr, a) in d_tot_sex.index:
                        deaths_ac[a] = d_tot_sex.loc[(yr, a)].values
                else:
                    if (yr, s_code, a) in d_agg.index:
                        deaths_ac[a] = d_agg.loc[(yr, s_code, a)].values
            d_a = deaths_ac.sum(axis=1)
            mx = d_a / np.maximum(pop_a, 1.0)
            mx_mats[s_code][:, y_idx] = mx
            lt = build_life_table(mx, ax=ax_by_sex[s_code])
            lt_store[(s_code, yr)] = lt
            shares = deaths_ac / np.maximum(d_a[:, None], 1.0)
            cs_store[(s_code, yr)] = shares
            lt_rows.append({
                "year": yr, "sex": s_label, "deaths": int(d_a.sum()),
                "population": float(pop_a.sum()),
                "e0": round(lt["e0"], 3), "e65": round(lt["e65"], 3), "e80": round(lt["e80"], 3),
                "e_dagger": round(lt["e_dagger"], 3), "gini": round(lt["gini"], 4),
                "modal_age": lt["modal_age"],
                "covid_deaths": int(deaths_ac[:, CAUSES.index("COVID19")].sum()),
                "suicide_deaths": int(deaths_ac[:, CAUSES.index("Suicide")].sum()),
            })
    lt_df = pd.DataFrame(lt_rows)
    lt_df.to_csv(OUT / "national_life_tables_2005_2025.csv", index=False)
    print("\n--- National Period Life Expectancy Highlights ---")
    print(lt_df[lt_df["year"].isin([2005, 2010, 2015, 2019, 2020, 2021, 2022, 2023, 2024, 2025])].pivot(index="year", columns="sex", values="e0").to_string())

    # -------------------------------------------------------------------------
    # DESIGN 2: Exact Arriaga (1984) Age x 10-Cause Decomposition
    # -------------------------------------------------------------------------
    contrasts = [
        ("2005_to_2019_Surge", 2005, 2019),
        ("2019_to_2022_OmicronShock", 2019, 2022),
        ("2022_to_2025_Rebound", 2022, 2025),
        ("2005_to_2025_Full21Yr", 2005, 2025),
    ]
    arr_cause_rows = []
    arr_age_rows = []
    for cname, y1, y2 in contrasts:
        for s_code, s_label in [(0, "Total"), (1, "Male"), (2, "Female")]:
            d_age, d_ac = arriaga_decompose(
                lt_store[(s_code, y1)], lt_store[(s_code, y2)],
                cs_store[(s_code, y1)], cs_store[(s_code, y2)]
            )
            true_diff = lt_store[(s_code, y2)]["e0"] - lt_store[(s_code, y1)]["e0"]
            check_err = abs(d_ac.sum() - true_diff)
            assert check_err < 1e-6, f"Arriaga mismatch {check_err}"
            c_sums = d_ac.sum(axis=0)
            row = {"contrast": cname, "sex": s_label, "delta_e0": round(true_diff, 4)}
            for ci, c_name in enumerate(CAUSES):
                row[c_name] = round(float(c_sums[ci]), 4)
            arr_cause_rows.append(row)
            for ai, alab in enumerate(AGE_LABELS):
                arow = {"contrast": cname, "sex": s_label, "age_group": alab, "age_idx": ai, "delta_age": round(float(d_age[ai]), 5)}
                for ci, c_name in enumerate(CAUSES):
                    arow[c_name] = round(float(d_ac[ai, ci]), 5)
                arr_age_rows.append(arow)

    # Sex-Gap Arriaga Decomposition (Female - Male) in 2005, 2019, 2022, 2025
    sexgap_rows = []
    for yr in [2005, 2015, 2019, 2022, 2025]:
        d_age, d_ac = arriaga_decompose(
            lt_store[(1, yr)], lt_store[(2, yr)],
            cs_store[(1, yr)], cs_store[(2, yr)]
        )
        gap = lt_store[(2, yr)]["e0"] - lt_store[(1, yr)]["e0"]
        row = {"year": yr, "female_minus_male_e0": round(gap, 4)}
        for ci, c_name in enumerate(CAUSES):
            row[c_name] = round(float(d_ac[:, ci].sum()), 4)
        sexgap_rows.append(row)

    arr_cause_df = pd.DataFrame(arr_cause_rows)
    arr_age_df = pd.DataFrame(arr_age_rows)
    sexgap_df = pd.DataFrame(sexgap_rows)
    arr_cause_df.to_csv(OUT / "arriaga_cause_decomposition.csv", index=False)
    arr_age_df.to_csv(OUT / "arriaga_age_cause_decomposition.csv", index=False)
    sexgap_df.to_csv(OUT / "arriaga_sexgap_decomposition.csv", index=False)
    print("\n--- Arriaga Cause Decomposition (Total) ---")
    print(arr_cause_df[arr_cause_df["sex"] == "Total"].to_string(index=False))
    print("\n--- Sex Gap Decomposition (Female - Male) ---")
    print(sexgap_df.to_string(index=False))

    # -------------------------------------------------------------------------
    # DESIGN 3: Lee-Carter (1992) Forecasts (2026–2035) + Pandemic Backtest (2005–2019 -> 2020–2025)
    # -------------------------------------------------------------------------
    lc_results = {}
    for s_code, s_label in [(0, "Total"), (1, "Male"), (2, "Female")]:
        # Full 2005-2025 fit -> forecast 2026-2035
        lc_full = fit_lee_carter(mx_mats[s_code], years, list(range(2026, 2036)), ax_by_sex[s_code], n_boot=500, seed=42 + s_code)
        # Sensitivity: excluding 2022 Omicron outlier from drift estimation (2005-2021 + 2023-2025)
        keep_idx = [i for i, y in enumerate(years) if y != 2022]
        lc_no22 = fit_lee_carter(mx_mats[s_code][:, keep_idx], [years[i] for i in keep_idx], list(range(2026, 2036)), ax_by_sex[s_code], n_boot=500, seed=142 + s_code)
        # Pre-pandemic backtest: 2005-2019 -> counterfactual 2020-2025
        pre_idx = [i for i, y in enumerate(years) if y <= 2019]
        lc_pre = fit_lee_carter(mx_mats[s_code][:, pre_idx], [years[i] for i in pre_idx], list(range(2020, 2026)), ax_by_sex[s_code], n_boot=500, seed=242 + s_code)
        # Compute counterfactual excess deaths 2020-2025
        bt_rows = []
        for j, yr in enumerate(range(2020, 2026)):
            obs_e0 = lt_store[(s_code, yr)]["e0"]
            cf_e0 = lc_pre["e0_fc_mean"][j]
            # Expected deaths under counterfactual mx
            kf = lc_pre["k_fc_mean"][j]
            mx_cf = np.exp(np.array(lc_pre["a_x"]) + np.array(lc_pre["b_x"]) * kf)
            pop_a = np.array([float(pop_nat.loc[(yr, s_code, a)]) for a in range(20)])
            obs_d = float((mx_mats[s_code][:, years.index(yr)] * pop_a).sum())
            exp_d = float((mx_cf * pop_a).sum())
            bt_rows.append({
                "year": yr, "obs_e0": round(obs_e0, 3), "cf_e0": round(cf_e0, 3),
                "e0_deficit": round(obs_e0 - cf_e0, 3),
                "obs_deaths": int(round(obs_d)), "exp_deaths": int(round(exp_d)),
                "excess_deaths": int(round(obs_d - exp_d)),
            })
        lc_results[s_label] = {
            "full_2005_2025": lc_full,
            "excl_2022_sensitivity": lc_no22,
            "pre_pandemic_backtest": lc_pre,
            "pandemic_counterfactual_table": bt_rows,
        }
    print("\n--- Lee-Carter 2035 Forecasts & 2020-2025 Pandemic Counterfactual (Total) ---")
    print("Total 2035 e0 (full):", lc_results["Total"]["full_2005_2025"]["e0_fc_mean"][-1],
          "95% PI:", lc_results["Total"]["full_2005_2025"]["e0_fc_lo"][-1], "-", lc_results["Total"]["full_2005_2025"]["e0_fc_hi"][-1])
    print("Female 2035 e0 (full):", lc_results["Female"]["full_2005_2025"]["e0_fc_mean"][-1],
          "95% PI:", lc_results["Female"]["full_2005_2025"]["e0_fc_lo"][-1], "-", lc_results["Female"]["full_2005_2025"]["e0_fc_hi"][-1])
    print("Male 2035 e0 (full):", lc_results["Male"]["full_2005_2025"]["e0_fc_mean"][-1],
          "95% PI:", lc_results["Male"]["full_2005_2025"]["e0_fc_lo"][-1], "-", lc_results["Male"]["full_2005_2025"]["e0_fc_hi"][-1])
    print(pd.DataFrame(lc_results["Total"]["pandemic_counterfactual_table"]).to_string(index=False))

    # -------------------------------------------------------------------------
    # DESIGN 4: 17-Province Life Expectancy Convergence (2005–2025) + WCB
    # -------------------------------------------------------------------------
    d_prov = df[df["prov"].isin(PROV_NAMES.keys())].groupby(["year", "prov", "age_idx"]).size()
    pop_prov = pop[pop["prov"].isin(PROV_NAMES.keys()) & (pop["sex"] == 0)].set_index(["year", "prov", "age_idx"])["pop"]

    prov_rows = []
    for yr in years:
        for pcode, pname in PROV_NAMES.items():
            if pcode == 29 and yr < 2012:
                continue
            d_a = np.array([float(d_prov.get((yr, pcode, a), 0.0)) for a in range(20)])
            p_a = np.array([float(pop_prov.get((yr, pcode, a), np.nan)) for a in range(20)])
            if np.isnan(p_a).any() or p_a.sum() < 10000:
                continue
            mx = d_a / np.maximum(p_a, 1.0)
            lt = build_life_table(mx, ax=ax_by_sex[0])
            prov_rows.append({
                "year": yr, "prov": pcode, "province": pname,
                "deaths": int(d_a.sum()), "pop": float(p_a.sum()),
                "e0": round(lt["e0"], 3), "e65": round(lt["e65"], 3),
                "e_dagger": round(lt["e_dagger"], 3),
                "is_capital_region": int(pcode in [11, 23, 31]),
            })
    prov_df = pd.DataFrame(prov_rows)
    prov_df.to_csv(OUT / "provincial_life_tables_2005_2025.csv", index=False)

    # Beta-convergence across 16 consistent provinces (2005 -> 2025)
    p05 = prov_df[(prov_df["year"] == 2005) & (prov_df["prov"] != 29)].set_index("prov")
    p25 = prov_df[(prov_df["year"] == 2025) & (prov_df["prov"] != 29)].set_index("prov")
    conv = p05[["province", "e0"]].rename(columns={"e0": "e0_2005"}).join(p25[["e0"]].rename(columns={"e0": "e0_2025"}))
    conv["gain"] = conv["e0_2025"] - conv["e0_2005"]
    ols_conv = sm.OLS(conv["gain"], sm.add_constant(conv["e0_2005"])).fit()
    sd_2005 = float(conv["e0_2005"].std(ddof=1))
    sd_2025 = float(conv["e0_2025"].std(ddof=1))
    rng_2005 = float(conv["e0_2005"].max() - conv["e0_2005"].min())
    rng_2025 = float(conv["e0_2025"].max() - conv["e0_2025"].min())

    # Panel regression of provincial e0 on Capital-Region indicator + Year FE with Wild Cluster Bootstrap (17 provinces)
    yr_dummies = pd.get_dummies(prov_df["year"], prefix="yr", drop_first=True, dtype=float)
    X_prov = np.column_stack([np.ones(len(prov_df)), prov_df["is_capital_region"].values, yr_dummies.values])
    wcb_cap = wild_cluster_bootstrap_wls(
        y=prov_df["e0"].values, X=X_prov, treat_idx=1,
        clusters=prov_df["prov"].values, weights=None, B=999, seed=42
    )
    print(f"\n--- 16-Province Convergence (2005-2025) ---")
    print(f"  SD(e0): 2005={sd_2005:.3f} -> 2025={sd_2025:.3f} | Range: {rng_2005:.3f} -> {rng_2025:.3f}")
    print(f"  Beta-convergence slope={ols_conv.params['e0_2005']:.4f} (p={ols_conv.pvalues['e0_2005']:.4f}, R2={ols_conv.rsquared:.3f})")
    print(f"  Capital-Region e0 advantage: {wcb_cap}")

    # Master JSON summary
    summary = {
        "paper_id": "W2-P2-1",
        "n_raw_2001_2025": int(n_raw_all),
        "n_analytic_2005_2025": int(n_analytic),
        "n_dropped_unknown_age": int(n_dropped_age),
        "empirical_a0_0to4": {str(k): round(float(v[0]), 4) for k, v in ax_by_sex.items()},
        "headline_e0": {
            s: {
                str(y): lt_store[(sc, y)]["e0"]
                for y in [2005, 2010, 2015, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
            }
            for sc, s in [(0, "Total"), (1, "Male"), (2, "Female")]
        },
        "headline_e_dagger": {
            s: {str(y): round(lt_store[(sc, y)]["e_dagger"], 3) for y in [2005, 2019, 2022, 2025]}
            for sc, s in [(0, "Total"), (1, "Male"), (2, "Female")]
        },
        "headline_gini": {
            s: {str(y): round(lt_store[(sc, y)]["gini"], 4) for y in [2005, 2019, 2022, 2025]}
            for sc, s in [(0, "Total"), (1, "Male"), (2, "Female")]
        },
        "arriaga_causes": arr_cause_rows,
        "sexgap_decomposition": sexgap_rows,
        "lee_carter": lc_results,
        "provincial_convergence": {
            "sd_2005": round(sd_2005, 4), "sd_2025": round(sd_2025, 4),
            "range_2005": round(rng_2005, 3), "range_2025": round(rng_2025, 3),
            "beta_slope": round(float(ols_conv.params["e0_2005"]), 4),
            "beta_se": round(float(ols_conv.bse["e0_2005"]), 4),
            "beta_p": round(float(ols_conv.pvalues["e0_2005"]), 5),
            "beta_r2": round(float(ols_conv.rsquared), 4),
            "seoul_2005": round(float(conv.loc[11, "e0_2005"]), 3),
            "seoul_2025": round(float(conv.loc[11, "e0_2025"]), 3),
            "min_prov_2005": str(conv["e0_2005"].idxmin()),
            "min_e0_2005": round(float(conv["e0_2005"].min()), 3),
            "max_prov_2025": str(conv["e0_2025"].idxmax()),
            "max_e0_2025": round(float(conv["e0_2025"].max()), 3),
            "min_prov_2025": str(conv["e0_2025"].idxmin()),
            "min_e0_2025": round(float(conv["e0_2025"].min()), 3),
            "capital_region_wcb": {k: (round(float(v), 4) if isinstance(v, (int, float, np.floating)) else v) for k, v in wcb_cap.items()},
        },
    }
    with open(OUT / "master_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("\nSaved master_results.json successfully!")


if __name__ == "__main__":
    main()
