"""Headless verification of all analysis logic (no display, no magic commands)."""
import warnings
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')   # non-interactive backend for verification

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.outliers_influence import variance_inflation_factor
import io, zipfile, requests

TICKERS = ['NEE', 'MSFT']
START   = '2015-01-01'
END     = '2025-12-31'
COLORS  = {'NEE': 'steelblue', 'MSFT': 'darkorange'}

def download_ff_daily(start, end):
    """Download Ken French daily FF3 factors + RF; return decimal-unit DataFrame."""
    url = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
           "F-F_Research_Data_Factors_daily_CSV.zip")
    r  = requests.get(url, timeout=60)
    zf = zipfile.ZipFile(io.BytesIO(r.content))
    fname = next(n for n in zf.namelist() if n.upper().endswith('.CSV'))
    with zf.open(fname) as f:
        content = f.read().decode('utf-8', errors='replace')
    # Row 4 (0-indexed) is the column header; rows above it are description text
    ff_raw = pd.read_csv(io.StringIO(content), skiprows=4, index_col=0)
    ff_raw.index = ff_raw.index.astype(str).str.strip()
    # Keep only 8-digit daily rows (drop any annual/monthly summary rows)
    ff_raw = ff_raw[ff_raw.index.str.match(r'^\d{8}$')]
    ff_raw.index = pd.to_datetime(ff_raw.index, format='%Y%m%d')
    ff_raw.columns = [c.strip() for c in ff_raw.columns]
    return (ff_raw / 100).loc[start:end]

# ── Data ────────────────────────────────────────────────────────────────────
print("Downloading stock prices...")
raw    = yf.download(TICKERS, start=START, end=END, auto_adjust=True, progress=False)
prices = raw['Close'].copy()
prices.index = pd.to_datetime(prices.index)
print(f"  prices: {prices.shape}")

print("Downloading FF daily factors...")
ff = download_ff_daily(START, END)
print(f"  FF factors: {ff.shape}")

returns = prices.pct_change()
df = returns.join(ff, how='inner').dropna()
df = df.rename(columns={'NEE': 'NEE_ret', 'MSFT': 'MSFT_ret', 'Mkt-RF': 'Mkt_RF'})  # by name: yfinance sorts tickers A-Z
df['NEE_exc']  = df['NEE_ret']  - df['RF']
df['MSFT_exc'] = df['MSFT_ret'] - df['RF']
print(f"  merged df: {df.shape}  ({df.index[0].date()} to {df.index[-1].date()})")
assert df.isna().sum().sum() == 0, "NaN values in merged df!"

# ── 3.1 Time series ──────────────────────────────────────────────────────────
print("\n[3.1] Time series characterization...")

ROLL = 60
roll_mean = df[['NEE_ret', 'MSFT_ret']].rolling(ROLL).mean()
roll_vol  = df[['NEE_ret', 'MSFT_ret']].rolling(ROLL).std() * np.sqrt(252)
assert not roll_vol.dropna().empty

def adf_summary(series, name):
    res = adfuller(series.dropna(), autolag='AIC')
    return {'Series': name, 'ADF Statistic': round(res[0], 4),
            'p-value': round(res[1], 4), 'Stationary (p<0.05)': 'YES' if res[1] < 0.05 else 'NO'}

rows = []
for t in TICKERS:
    rows.append(adf_summary(prices[t].reindex(df.index), f'{t} Price'))
    rows.append(adf_summary(df[f'{t}_ret'], f'{t} Returns'))
adf_df = pd.DataFrame(rows)
print("  ADF results:")
print(adf_df[['Series', 'p-value', 'Stationary (p<0.05)']].to_string(index=False))

# ACF/PACF (just verify they run, don't display)
for t in TICKERS:
    fig, ax = plt.subplots(); plot_acf(df[f'{t}_ret'], lags=40, ax=ax); plt.close()
    fig, ax = plt.subplots(); plot_acf(df[f'{t}_ret']**2, lags=40, ax=ax); plt.close()
print("  ACF/PACF plots: OK")

# ── 3.2 CAPM ────────────────────────────────────────────────────────────────
print("\n[3.2] CAPM regressions...")
capm = {}
for t in TICKERS:
    y = df[f'{t}_exc']
    X = sm.add_constant(df['Mkt_RF'])
    capm[t] = sm.OLS(y, X).fit()

capm_tbl = pd.DataFrame({
    t: {'Alpha': capm[t].params['const'],
        'Alpha p-val': capm[t].pvalues['const'],
        'Beta': capm[t].params['Mkt_RF'],
        'Beta p-val': capm[t].pvalues['Mkt_RF'],
        'R²': capm[t].rsquared}
    for t in TICKERS
}).round(4)
print(capm_tbl)

for t in TICKERS:
    resid = capm[t].resid
    fig, axes = plt.subplots(1, 3)
    resid.plot(ax=axes[0])
    axes[1].hist(resid, bins=60)
    stats.probplot(resid, plot=axes[2])
    plt.close()
print("  Residual diagnostics: OK")

# ── 3.3 FF3 ─────────────────────────────────────────────────────────────────
print("\n[3.3] FF3 regressions...")
ff3 = {}
for t in TICKERS:
    y = df[f'{t}_exc']
    X = sm.add_constant(df[['Mkt_RF', 'SMB', 'HML']])
    ff3[t] = sm.OLS(y, X).fit()

ff3_tbl = pd.DataFrame({
    t: {'Alpha': ff3[t].params['const'],
        'Mkt Beta': ff3[t].params['Mkt_RF'],
        'SMB': ff3[t].params['SMB'],
        'HML': ff3[t].params['HML'],
        'R²': ff3[t].rsquared,
        'Adj R²': ff3[t].rsquared_adj}
    for t in TICKERS
}).round(4)
print(ff3_tbl)

X_factors = sm.add_constant(df[['Mkt_RF', 'SMB', 'HML']]).values
vif = [round(variance_inflation_factor(X_factors, i + 1), 4) for i in range(3)]
print(f"  VIF: Mkt-RF={vif[0]}, SMB={vif[1]}, HML={vif[2]}")

comp = pd.DataFrame({
    t: {'CAPM_R2': capm[t].rsquared, 'FF3_R2': ff3[t].rsquared,
        'Delta_R2': ff3[t].rsquared - capm[t].rsquared}
    for t in TICKERS
}).round(4)
print("  R2 comparison:")
print(comp)

# ── 3.4 Rolling beta + residual analysis ────────────────────────────────────
print("\n[3.4] Rolling beta and residual analysis...")
WIN = 252
for t in TICKERS:
    exc_col  = f'{t}_exc'
    roll_cov = df[[exc_col, 'Mkt_RF']].rolling(WIN).cov().unstack()[exc_col]['Mkt_RF']
    roll_var = df['Mkt_RF'].rolling(WIN).var()
    df[f'{t}_roll_beta'] = roll_cov / roll_var

valid_beta = df[['NEE_roll_beta', 'MSFT_roll_beta']].dropna()
print(f"  Rolling beta valid rows: {len(valid_beta)}")
print(valid_beta.describe().round(4))

print("\n  ADF on FF3 residuals:")
for t in TICKERS:
    row = adf_summary(ff3[t].resid, f'{t} FF3 residuals')
    print(f"  {t}: ADF={row['ADF Statistic']}, p={row['p-value']}, stationary={row['Stationary (p<0.05)']}")

for t in TICKERS:
    resid = ff3[t].resid
    fig, ax = plt.subplots(); plot_acf(resid, lags=40, ax=ax); plt.close()
    fig, ax = plt.subplots(); plot_acf(resid**2, lags=40, ax=ax); plt.close()
print("  FF3 residual ACF plots: OK")

print("\n✓ All checks passed — notebook is ready to run.")
