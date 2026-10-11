# Risk-factor autocorrelations

Lags 1, 5 and 20 refer to rows on the selected observation calendar, not calendar days. Pearson correlation is computed between each series and its shifted values, matching the yield notebook. Levels and first differences are reported separately. Differences are calculated before missing pairs are omitted; no filling is used.

Available history: VIX and VSTOXX each use their own original sorted source calendar; merged CDS uses the union CDS calendar from the all-country cutoff. Common aligned sample: all nine series use the same dates as the yield/CDS correlation analysis. Changes span successive retained dates, which may skip trading dates. Start/end columns describe the underlying level series. Valid-pair counts give the observations actually used for each lag.

CDS uses EUR first and USD fallback. Source-switch jumps remain in both levels and differences. VIX uses the existing VIX Last Price EUR export; VSTOXX uses VSTOXX Last Price. Sources: Data/Bloomberg/Regressors.xlsx and the existing yield-alignment rules in Code/yield_cds_analysis.py.
