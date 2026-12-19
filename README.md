# What drives NextEra Energy and Microsoft returns?

CAPM and Fama-French three-factor analysis of daily returns for NextEra Energy (NEE, utilities) and Microsoft (MSFT, technology), January 2015 to December 2025 (2,764 trading days). Python: pandas, statsmodels, SciPy, Matplotlib.

**[Open the notebook](factor_model_analysis.ipynb)** for the full analysis and charts.

## Findings

| | NEE | MSFT |
|---|---|---|
| Cumulative return (market: 4.0x) | 4.0x | 12.2x |
| CAPM beta | 0.60 | 1.14 |
| CAPM R² | 0.20 | 0.61 |
| Three-factor R² | 0.21 | 0.69 |
| Size (SMB) loading | -0.26 | -0.44 |
| Value (HML) loading | -0.01 (not significant) | -0.46 |
| Rolling one-year beta range | -0.08 to 1.01 | 0.87 to 1.48 |

- **The market explains most of Microsoft and little of NextEra.** About 79% of NextEra's daily variation is left unexplained by all three factors.
- **Microsoft behaves like a large-cap growth stock:** negative size and value loadings, and adding them raises R² by about 9 points. For NextEra they add about 1 point.
- **Neither stock shows alpha at the 5% level in the three-factor model.**
- **NextEra's residuals show strong volatility clustering;** Microsoft's do not (Ljung-Box on squared residuals). A constant-variance model is a weak fit for NextEra.

## Also covered
Stationarity (ADF) tests, autocorrelation, multicollinearity (VIF), residual diagnostics and rolling beta.

## Run it
`uv sync`, then run the notebook. Prices come from Yahoo Finance; factors from the Ken French Data Library.

Built by Shelby L. Riggs.
