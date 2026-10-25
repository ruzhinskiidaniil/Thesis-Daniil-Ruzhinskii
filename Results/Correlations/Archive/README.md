# Yield and risk-factor analysis

- Descriptive statistics pool available country-date yield observations within each maturity; they are not statistics of a daily cross-country average. Yields are in percentage points. Standard deviations use N-1 and kurtosis is excess kurtosis.
- Full-sample descriptives use the complete available yield history. The second descriptive table uses the correlation sample only.
- Countries: Finland, Germany, Ireland, Italy, Netherlands, Portugal, Spain. Greece remains excluded; Italy is retained using the original CDS sheets.
- CDS: EUR PX_LAST takes priority; USD-contract spreads fill missing observations only. Source flags retain the contract source. Values are used as exported, without additional FX conversion, rescaling, averaging or level adjustment. The USD source is labelled "Converted to EUR" in the export; this does not establish equivalence between contract quotes.
- Initial CDS rows are removed before the first date on which all seven merged sovereign series are observed: 2008-09-05.
- Calendar alignment uses exact date matches. No forward fill, backfill or interpolation. The correlation sample requires every yield series, all seven CDS, VIX and VSTOXX to be observed on the same date. Remaining internal missing dates are removed and recorded in Date_alignment_audit.csv; exclusion reasons can overlap.
- Aligned sample: 2008-09-05 to 2026-09-01; 4,492 dates and 31,444 country-date rows. Each yield is paired with its own country's CDS; VIX and VSTOXX are common across countries.
- Correlations are Pearson correlations in levels. The pooled matrix mixes cross-country and time variation. VIX and VSTOXX repeat once per country and the row count is not an independent-observation count. Country matrices are also provided. No causal or forecasting inference is made.
- VIX uses the existing "VIX Last Price EUR" export; VSTOXX uses "VSTOXX Last Price". These source definitions are retained rather than assumed to be identically denominated native index series.
- CDS_overlap_diagnostics.csv records overlap differences and source switches. The EUR/USD splice can introduce changes unrelated to credit conditions.

Sources: Data/Cleansed_outputs/Zero_coupon_sovereign_yields_clean.xlsx (Daily yields; Ticker metadata); Data/Bloomberg/Regressors.xlsx (Sovereign CDS, PX_LAST; Sovereign USD CDS; VIX; VSTOXX).
Refresh: run Code/yield_cds_analysis.py. CSV and JSON outputs are refreshed. The companion Excel workbook is a dated snapshot of these results.
