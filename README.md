# Korea longevity 2005-2025

Analysis code for a study of life expectancy in South Korea: abridged period life tables, Arriaga age-cause decomposition, Lee-Carter backtest and forecasts, provincial convergence.

Data are not included. Mortality microdata are available from Statistics Korea MDIS (https://mdis.kostat.go.kr) and population tables from KOSIS (https://kosis.kr).

    DEATH_PQ=deaths.parquet KOSIS_DIR=kosis/ python 01_analysis.py
    python 02_figures.py

Requires numpy, pandas, scipy, statsmodels, matplotlib, pyarrow.
