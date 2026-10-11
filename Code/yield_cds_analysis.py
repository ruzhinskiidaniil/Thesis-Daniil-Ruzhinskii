"""Pooled maturity statistics and date-aligned yield/risk-factor correlations.

Run from the project: python Code/yield_cds_analysis.py
Inputs are read-only. Outputs are CSV and JSON under Results and Data.
"""
from pathlib import Path
import argparse
import json
import hashlib
import numpy as np
import pandas as pd

COUNTRY_CODES = {
    'FINL': 'Finland', 'SPAIN': 'Spain', 'ITALY': 'Italy',
    'NETHER': 'Netherlands', 'PORTUG': 'Portugal', 'IRELND': 'Ireland',
    'GERMAN': 'Germany', 'GREECE': 'Greece',
}
USD_COUNTRIES = {
    'CDBR1U5 CBIN Curncy': 'Germany', 'CITLY1U5 CBIN Curncy': 'Italy',
    'CSPA1U5 CBIN Curncy': 'Spain', 'CPGB1U5 CBIN Curncy': 'Portugal',
    'CT425574 CBIN Curncy': 'Netherlands', 'CT777651 CBIN Curncy': 'Ireland',
    'CFIN1U5 CBIN Curncy': 'Finland',
}
NA_VALUES = ['#N/A N/A', '#N/A Requesting Data...', '#N/A Invalid Security']


def clean_dates(frame, name, allow_header_rows=False):
    frame = frame.copy()
    dates = pd.to_datetime(frame.index, errors='coerce')
    if not allow_header_rows and dates.isna().any():
        raise ValueError(f'{name}: invalid dates')
    frame.index = dates
    frame = frame.loc[frame.index.notna()].sort_index()
    frame.index = frame.index.normalize()
    frame.index.name = 'date'
    if not frame.index.is_unique or not frame.columns.is_unique:
        raise ValueError(f'{name}: duplicate dates or columns')
    frame = frame.apply(pd.to_numeric, errors='coerce')
    if np.isinf(frame.to_numpy()).any():
        raise ValueError(f'{name}: infinite values')
    return frame


def merge_cds(eur, usd):
    """EUR priority, USD fallback, with a source flag for every value."""
    dates = eur.index.union(usd.index).sort_values()
    eur, usd = eur.reindex(dates), usd.reindex(dates)
    merged = eur.combine_first(usd)
    source = pd.DataFrame('missing', index=dates, columns=merged.columns)
    source[usd.notna()] = 'USD'
    source[eur.notna()] = 'EUR'
    complete = merged.notna().all(axis=1)
    if not complete.any():
        raise ValueError('No date with all sovereign CDS available')
    cutoff = complete[complete].index[0]
    return merged, source, cutoff


def describe_maturities(yields, metadata):
    rows = []
    for months, meta in metadata.groupby('maturity_months', sort=True):
        block = yields.loc[:, meta.index]
        values = pd.Series(block.to_numpy().ravel()).dropna()
        present = block.notna().any(axis=1)
        rows.append(dict(
            maturity_months=int(months), maturity=meta.maturity_label.iloc[0],
            countries=int(block.notna().any().sum()), observations=int(values.size),
            dates=int(present.sum()), first_date=block.index[present].min().strftime('%Y-%m-%d'),
            last_date=block.index[present].max().strftime('%Y-%m-%d'),
            mean_pct=values.mean(), std_pct=values.std(ddof=1), min_pct=values.min(),
            median_pct=values.median(), max_pct=values.max(), skewness=values.skew(),
            excess_kurtosis=values.kurt(), missing=int(block.isna().sum().sum()),
        ))
    return pd.DataFrame(rows)


def risk_autocorrelations(series_map, sample):
    """Pearson correlation with lagged values; differences precede pairwise omission."""
    rows = []
    for name, series in series_map.items():
        series = series.sort_index()
        for transform, values in [('Level', series), ('First difference', series.diff())]:
            for lag in [1, 5, 20]:
                pairs = pd.concat([values.rename('current'), values.shift(lag).rename('lagged')], axis=1).dropna()
                rows.append(dict(sample=sample, series=name, transformation=transform,
                    lag_observations=lag, autocorrelation=values.autocorr(lag=lag),
                    observations=int(values.notna().sum()), valid_pairs=len(pairs),
                    first_date=series.first_valid_index().strftime('%Y-%m-%d'),
                    last_date=series.last_valid_index().strftime('%Y-%m-%d')))
    return pd.DataFrame(rows)


def run_analysis(project_root, output_root=None):
    root = Path(project_root)
    out = Path(output_root) if output_root is not None else root
    clean_file = root / 'Data/Cleansed_outputs/Zero_coupon_sovereign_yields_clean.xlsx'
    regressors = root / 'Data/Bloomberg/Regressors.xlsx'
    yields = clean_dates(pd.read_excel(clean_file, sheet_name='Daily yields', index_col=0), 'yields')
    meta = pd.read_excel(clean_file, sheet_name='Ticker metadata', index_col=0)
    assert set(meta.index) == set(yields.columns)
    assert not meta.duplicated(['country', 'maturity_months']).any()
    countries = sorted(meta.country.unique())
    assert set(countries) == set(USD_COUNTRIES.values()), 'Unexpected analysis-country set'
    assert 'Greece' not in countries
    maturities = meta[['maturity_months', 'maturity_label']].drop_duplicates().sort_values('maturity_months')
    maturity_names = maturities.maturity_label.tolist()

    raw_eur = pd.read_excel(regressors, sheet_name='Sovereign CDS', header=[0, 1], index_col=0, na_values=NA_VALUES)
    eur = clean_dates(raw_eur.xs('PX_LAST', axis=1, level=1), 'EUR CDS')
    eur = eur.rename(columns={c: COUNTRY_CODES[c.split()[0]] for c in eur.columns})
    # Read the original EUR sheet, retaining Italy even though an older notebook section excludes it.
    eur = eur.loc[:, countries]
    usd = clean_dates(pd.read_excel(regressors, sheet_name='Sovereign USD CDS', header=3,
                                   index_col=0, usecols='A:H', na_values=NA_VALUES), 'USD CDS')
    assert set(usd.columns) == set(USD_COUNTRIES)
    usd = usd.rename(columns=USD_COUNTRIES).loc[:, countries]
    vol = []
    for name in ['VIX', 'VSTOXX']:
        data = clean_dates(pd.read_excel(regressors, sheet_name=name, index_col=0, na_values=NA_VALUES), name)
        assert data.shape[1] == 1
        data.columns = [name]
        vol.append(data)
    volatility = pd.concat(vol, axis=1).sort_index()
    cds, source, cutoff = merge_cds(eur, usd)
    cds = cds.loc[:, countries]
    source = source.loc[:, countries]

    # Align to the yield calendar; keep only complete, observed rows across ALL countries and maturities.
    audit = pd.DataFrame(index=yields.index)
    audit['before_cds_cutoff'] = audit.index < cutoff
    audit['missing_yield_series'] = yields.isna().sum(axis=1)
    audit['missing_cds_countries'] = cds.reindex(yields.index).isna().sum(axis=1)
    audit['missing_VIX'] = volatility.VIX.reindex(yields.index).isna()
    audit['missing_VSTOXX'] = volatility.VSTOXX.reindex(yields.index).isna()
    audit['retained'] = (~audit.before_cds_cutoff & audit.missing_yield_series.eq(0)
                         & audit.missing_cds_countries.eq(0) & ~audit.missing_VIX & ~audit.missing_VSTOXX)
    dates = audit.index[audit.retained]
    if len(dates) < 3:
        raise ValueError('Fewer than three complete common dates')
    panel = []
    for country in countries:
        info = meta.loc[meta.country.eq(country)].sort_values('maturity_months')
        assert info.maturity_label.tolist() == maturity_names
        block = yields.loc[dates, info.index].rename(columns=info.maturity_label.to_dict())
        block['Sovereign CDS'] = cds.loc[dates, country]
        block[['VIX', 'VSTOXX']] = volatility.loc[dates]
        block.insert(0, 'country', country)
        panel.append(block.reset_index())
    panel = pd.concat(panel, ignore_index=True)
    variables = maturity_names + ['Sovereign CDS', 'VIX', 'VSTOXX']
    assert not panel[variables].isna().any().any()
    assert not panel.duplicated(['date', 'country']).any()
    assert panel.groupby('country').size().eq(len(dates)).all()
    assert not panel[variables].std().eq(0).any()
    pooled = panel[variables].corr(method='pearson')
    correlations = []
    country_matrices = {}
    for country, block in panel.groupby('country', sort=True):
        matrix = block[variables].corr()
        country_matrices[country] = matrix
        for maturity in maturity_names:
            correlations.append({'country': country, 'maturity': maturity, 'observations': len(block),
                                 **matrix.loc[maturity, ['Sovereign CDS', 'VIX', 'VSTOXX']].to_dict()})
    country_corr = pd.DataFrame(correlations)
    pooled_summary = pooled.loc[maturity_names, ['Sovereign CDS', 'VIX', 'VSTOXX']].copy()
    pooled_summary.index.name = 'maturity'
    pooled_summary.insert(0, 'country_date_observations', len(panel))
    pooled_summary.insert(0, 'unique_dates', len(dates))
    full_stats = describe_maturities(yields, meta)
    aligned_stats = describe_maturities(yields.loc[dates], meta)

    overlap_rows = []
    for country in countries:
        paired = pd.concat([eur[country].rename('EUR'), usd[country].rename('USD')], axis=1).dropna()
        flags = source.loc[dates, country]
        overlap_rows.append(dict(country=country, EUR_overlap_n=len(paired),
            EUR_USD_overlap_corr=paired.EUR.corr(paired.USD),
            mean_EUR_minus_USD_bps=(paired.EUR-paired.USD).mean(),
            median_EUR_minus_USD_bps=(paired.EUR-paired.USD).median(),
            aligned_EUR_n=int(flags.eq('EUR').sum()), aligned_USD_n=int(flags.eq('USD').sum()),
            source_switches=int(flags.ne(flags.shift()).iloc[1:].sum())))
    overlap = pd.DataFrame(overlap_rows)
    coverage = pd.DataFrame({
        'country': countries,
        'EUR_first_valid': [eur[c].first_valid_index() for c in countries],
        'USD_first_valid': [usd[c].first_valid_index() for c in countries],
        'merged_first_valid': [cds[c].first_valid_index() for c in countries],
        'merged_last_valid': [cds[c].last_valid_index() for c in countries],
    })
    desc_dir = out / 'Results/Descriptives'
    corr_dir = out / 'Results/Correlations'
    data_dir = out / 'Data/Cleansed_outputs/Yield_CDS_aligned'
    for folder in [desc_dir, corr_dir, data_dir]: folder.mkdir(parents=True, exist_ok=True)
    full_stats.to_csv(desc_dir / 'Zero_coupon_maturity_descriptives.csv', index=False)
    aligned_stats.to_csv(desc_dir / 'Zero_coupon_maturity_descriptives_aligned.csv', index=False)
    pooled_summary.to_csv(corr_dir / 'Yield_risk_correlations_by_maturity.csv')
    pooled.to_csv(corr_dir / 'Pooled_correlation_matrix.csv', index_label='variable')
    country_corr.to_csv(corr_dir / 'Yield_risk_correlations_by_country_maturity.csv', index=False)
    for country, matrix in country_matrices.items():
        matrix.to_csv(corr_dir / f'Correlation_matrix_{country}.csv', index_label='variable')
    cds.loc[cutoff:].to_csv(data_dir / 'Sovereign_CDS_merged.csv', index_label='date')
    source.loc[cutoff:].to_csv(data_dir / 'Sovereign_CDS_source.csv', index_label='date')
    panel.to_csv(data_dir / 'Yield_CDS_VIX_VSTOXX_aligned.csv', index=False)
    audit.to_csv(data_dir / 'Date_alignment_audit.csv', index_label='date')
    coverage.to_csv(data_dir / 'CDS_coverage.csv', index=False)
    overlap.to_csv(data_dir / 'CDS_overlap_diagnostics.csv', index=False)

    acf_dir = out / 'Results/autocorrelation'
    acf_dir.mkdir(parents=True, exist_ok=True)
    available_series = {name: frame[name] for name, frame in zip(['VIX', 'VSTOXX'], vol)}
    available_series.update({f'CDS {c}': cds.loc[cutoff:, c] for c in countries})
    aligned_series = {name: series.reindex(dates) for name, series in available_series.items()}
    risk_acf_available = risk_autocorrelations(available_series, 'Available history')
    risk_acf_aligned = risk_autocorrelations(aligned_series, 'Common aligned sample')
    risk_acf_available.to_csv(acf_dir / 'Risk_factor_autocorrelation_available.csv', index=False)
    risk_acf_aligned.to_csv(acf_dir / 'Risk_factor_autocorrelation_aligned.csv', index=False)
    (acf_dir / 'Risk_factor_autocorrelation_README.md').write_text(
        '# Risk-factor autocorrelations\n\n'
        'Lags 1, 5 and 20 refer to rows on the selected observation calendar, not calendar days. '
        'Pearson correlation is computed between each series and its shifted values, matching the yield notebook. '
        'Levels and first differences are reported separately. Differences are calculated before missing pairs are omitted; no filling is used.\n\n'
        'Available history: VIX and VSTOXX each use their own original sorted source calendar; merged CDS uses the union CDS calendar from the all-country cutoff. '
        'Common aligned sample: all nine series use the same dates as the yield/CDS correlation analysis. Changes span successive retained dates, which may skip trading dates. '
        'Start/end columns describe the underlying level series. Valid-pair counts give the observations actually used for each lag.\n\n'
        'CDS uses EUR first and USD fallback. Source-switch jumps remain in both levels and differences. '
        'VIX uses the existing VIX Last Price EUR export; VSTOXX uses VSTOXX Last Price. '
        'Sources: Data/Bloomberg/Regressors.xlsx and the existing yield-alignment rules in Code/yield_cds_analysis.py.\n'
    )

    summary = dict(cds_priority='EUR; USD fallback', countries=countries,
        cds_common_cutoff=cutoff.strftime('%Y-%m-%d'),
        aligned_start=dates.min().strftime('%Y-%m-%d'), aligned_end=dates.max().strftime('%Y-%m-%d'),
        aligned_dates=len(dates), country_date_observations=len(panel),
        full_yield_dates=len(yields), full_yield_observations=int(yields.notna().sum().sum()),
        removed_before_cds_cutoff=int(audit.before_cds_cutoff.sum()),
        removed_after_cutoff=int((~audit.before_cds_cutoff & ~audit.retained).sum()),
        source_sha256={str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in [clean_file, regressors]})
    (corr_dir / 'Analysis_summary.json').write_text(json.dumps(summary, indent=2))
    notes = f'''# Yield and risk-factor analysis

- Descriptive statistics pool available country-date yield observations within each maturity; they are not statistics of a daily cross-country average. Yields are in percentage points. Standard deviations use N-1 and kurtosis is excess kurtosis.
- Full-sample descriptives use the complete available yield history. The second descriptive table uses the correlation sample only.
- Countries: {', '.join(countries)}. Greece remains excluded; Italy is retained using the original CDS sheets.
- CDS: EUR PX_LAST takes priority; USD-contract spreads fill missing observations only. Source flags retain the contract source. Values are used as exported, without additional FX conversion, rescaling, averaging or level adjustment. The USD source is labelled "Converted to EUR" in the export; this does not establish equivalence between contract quotes.
- Initial CDS rows are removed before the first date on which all seven merged sovereign series are observed: {summary['cds_common_cutoff']}.
- Calendar alignment uses exact date matches. No forward fill, backfill or interpolation. The correlation sample requires every yield series, all seven CDS, VIX and VSTOXX to be observed on the same date. Remaining internal missing dates are removed and recorded in Date_alignment_audit.csv; exclusion reasons can overlap.
- Aligned sample: {summary['aligned_start']} to {summary['aligned_end']}; {len(dates):,} dates and {len(panel):,} country-date rows. Each yield is paired with its own country's CDS; VIX and VSTOXX are common across countries.
- Correlations are Pearson correlations in levels. The pooled matrix mixes cross-country and time variation. VIX and VSTOXX repeat once per country and the row count is not an independent-observation count. Country matrices are also provided. No causal or forecasting inference is made.
- VIX uses the existing "VIX Last Price EUR" export; VSTOXX uses "VSTOXX Last Price". These source definitions are retained rather than assumed to be identically denominated native index series.
- CDS_overlap_diagnostics.csv records overlap differences and source switches. The EUR/USD splice can introduce changes unrelated to credit conditions.

Sources: Data/Cleansed_outputs/Zero_coupon_sovereign_yields_clean.xlsx (Daily yields; Ticker metadata); Data/Bloomberg/Regressors.xlsx (Sovereign CDS, PX_LAST; Sovereign USD CDS; VIX; VSTOXX).
Refresh: run Code/yield_cds_analysis.py. CSV and JSON outputs are refreshed. The companion Excel workbook is a dated snapshot of these results.
'''
    (corr_dir / 'README.md').write_text(notes)
    # Compact JSON payload for a formatted workbook snapshot, not a second calculation engine.
    def records(frame): return json.loads(frame.to_json(orient='split', date_format='iso'))
    payload = dict(summary=summary, tables={
        'Maturity descriptives': records(full_stats),
        'Aligned descriptives': records(aligned_stats),
        'Pooled correlations': records(pooled_summary.reset_index()),
        'Country correlations': records(country_corr),
        'CDS overlap': records(overlap),
    })
    (corr_dir / 'Workbook_data.json').write_text(json.dumps(payload, indent=2))
    # Independent numerical checks for representative descriptive and correlation values.
    first_tickers = meta.index[meta.maturity_label.eq(maturity_names[0])]
    assert np.isclose(full_stats.iloc[0].mean_pct, np.nanmean(yields[first_tickers].to_numpy()))
    independent = np.corrcoef(panel[maturity_names[0]], panel['Sovereign CDS'])[0,1]
    assert np.isclose(independent, pooled.loc[maturity_names[0], 'Sovereign CDS'])
    assert np.allclose(pooled, pooled.T) and np.allclose(np.diag(pooled), 1)
    assert np.allclose(cds.loc[dates].where(eur.reindex(dates).notna()), eur.reindex(dates), equal_nan=True)
    return dict(risk_acf_available=risk_acf_available, risk_acf_aligned=risk_acf_aligned, summary=summary, maturity_descriptives=full_stats, correlations=pooled_summary,
                country_correlations=country_corr, cds_overlap=overlap,
                aligned_panel=panel, merged_cds=cds.loc[cutoff:], cds_source=source.loc[cutoff:])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output-root', type=Path)
    args = parser.parse_args()
    result = run_analysis(args.project_root, args.output_root)
    print(json.dumps(result['summary'], indent=2))
