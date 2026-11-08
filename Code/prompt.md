# Affine Term-Structure Model — Technical Implementation Architecture

## 1. Project objective

Implement the two-stage estimation and forecasting procedure of the Gaussian affine term-structure model, following Ang and Piazzesi (2003), extended with observable financial-risk factors. Initial implementation for example country - Italy. Plan to make the code pipeline automatic for the rest of the countries. 

The model consists of:

- **Observable block:** Sovereign CDS and VSTOXX, modelled using a VAR(\(p\)) process, initially VAR(6).
- **Latent block:** Three unobserved yield-curve factors following restricted VAR(1) dynamics.
- **Short-rate equation:** An affine function of observable and latent state variables.
- **Bond pricing:** Exponential-affine pricing under the risk-neutral measure \(Q\).
- **Estimation:** First-stage VAR and OLS, followed by second-stage maximum likelihood with exact yield inversion.
- **Forecasting:** State forecasts under the physical measure \(P\), mapped into yields using risk-neutral affine pricing coefficients.

The implementation must preserve the mathematical restrictions derived in the thesis, rather than rely on unrestricted econometric or state-space estimators.

## 2. Development philosophy

The implementation will initially use manually executed Jupyter notebooks, allowing each estimation step to be inspected, tested, and validated independently.

The architecture should nevertheless be designed for eventual migration toward a reusable and reproducible pipeline.

**Core principles:**

1. Keep exploratory analysis in Jupyter notebooks.
2. Move reusable mathematical operations into Python functions and subsequently into `.py` modules.
3. Separate model configuration from estimation code.
4. Store estimated parameters in structured numerical formats.
5. Preserve variable ordering, matrix dimensions, and parameter restrictions across estimation steps.
6. Implement mathematical validation tests before numerical maximum-likelihood estimation.
7. Avoid duplicating transformations, equations, or parameter definitions across notebooks.
8. Clearly distinguish fixed first-stage estimates from parameters updated during second-stage optimization.

## 3. Initial project structure

```text
thesis_estimation/
│
├── config.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_data_cleaning.ipynb
│   ├── 02_observable_VAR_single.ipynb
│   ├── 02b_observable_VAR_comparison.ipynb
│   ├── 03_short_rate_OLS.ipynb
│   └── 04_full_estimation.ipynb
│
├── src/
│   ├── data_processing.py
│   ├── observable_var.py
│   ├── short_rate.py
│   ├── companion.py
│   ├── affine_pricing.py
│   ├── yield_inversion.py
│   ├── likelihood.py
│   └── forecasting.py
│
├── results/
│   ├── first_stage/
│   │   ├── var_parameters.npz
│   │   └── short_rate_parameters.npz
│   └── second_stage/
│       └── model_estimates.npz
│
└── tests/
    ├── test_companion.py
    ├── test_affine_pricing.py
    ├── test_yield_inversion.py
    └── test_likelihood.py
```

The `.py` modules can be introduced incrementally. There is no requirement to refactor all existing notebooks before proceeding with estimation.

## 4. Estimation pipeline and execution order

### Stage 0 — Data preparation

**Notebook:** `01_data_cleaning.ipynb`

**Purpose:** Construct an aligned estimation dataset containing sovereign zero-coupon yields, the observed short rate, sovereign CDS, and VSTOXX.

Main operations:

- Import and clean raw Bloomberg observations.
- Align financial factors to the sovereign yield-curve date index.
- Preserve flags identifying missing and forward-filled observations.
- Prepare alternative factor specifications in levels and first differences.
- Construct the merged EONIA/€STR short-rate proxy.
- Account for benchmark publication availability and the selected valuation cutoff.
- Convert the short rate into one-model-period units.
- Convert sovereign zero-coupon yields into annualized continuously compounded rates.
- Define the estimation and forecasting samples.

**Output:** Validated datasets and data-convention metadata.

### Stage 1 — Estimate observable financial-factor dynamics

**Notebook:** `02_observable_VAR_single.ipynb`

Estimate

\[
f_t^o=c_o+\sum_{j=1}^{p}\Phi_j^o f_{t-j}^o+\Omega u_t^o.
\]

**Estimated outputs:**

\[
\widehat c_o,\quad
\widehat\Phi_1^o,\ldots,\widehat\Phi_p^o,\quad
\widehat C_o.
\]

Here,

\[
\widehat C_o=\widehat\Omega\widehat\Omega'
\]

is the estimated observable-factor innovation covariance matrix.

Main operations:

- Estimate the VAR.
- Conduct stability and residual diagnostics.
- Save the coefficient matrices as NumPy arrays.
- Save the estimated innovation covariance matrix.
- Construct the Cholesky factor required by the theoretical innovation specification.
- Export estimates and associated metadata.

**Output:** `var_parameters.npz`

The separate VAR comparison notebook remains available for exploring alternative lag orders, factor transformations, and specifications.

### Stage 2 — Estimate observable short-rate coefficients

**Notebook:** `03_short_rate_OLS.ipynb`

Estimate

\[
r_t=\delta_0+\delta_{11}'X_t^o+e_t.
\]

**Estimated outputs:**

\[
\widehat\delta_0,\qquad\widehat\delta_{11}.
\]

Main operations:

- Load the aligned short-rate and observable-factor dataset.
- Estimate the short-rate regression by OLS.
- Examine regression diagnostics.
- Compute HAC-robust standard errors for inference.
- Save the estimated coefficients and metadata.

**Output:** `short_rate_parameters.npz`

**Important:** HAC standard errors alter inference, not the OLS point estimates. The validity of treating the latent short-rate contribution as an orthogonal regression disturbance must be established separately.

### Stage 3 — Construct the complete state-space transition system

**Module:** `companion.py`

This step combines the first-stage observable dynamics with candidate latent dynamics.

Construct the observable VAR companion representation:

\[
X_t^o=\mu_o+\Phi_oX_{t-1}^o+\Sigma_ou_t^o.
\]

For VAR(5) with two observable variables:

\[
X_t^o\in\mathbb R^{10}.
\]

Combine the observable companion state with the three latent factors:

\[
X_t=
\begin{pmatrix}
X_t^o\\X_t^u
\end{pmatrix}
\in\mathbb R^{13}.
\]

The complete transition system is

\[
X_t=\mu+\Phi X_{t-1}+\Sigma\varepsilon_t.
\]

**Important:** The observable companion matrices can be constructed immediately after Stage 1. The complete 13-dimensional matrices are constructed using candidate latent parameters during second-stage estimation.

### Stage 4 — Construct risk-neutral dynamics and affine pricing coefficients

**Module:** `affine_pricing.py`

For each candidate second-stage parameter vector

\[
\theta_2=\{\rho,\delta_{12},\lambda_0,\lambda_1\},
\]

construct the complete physical-measure dynamics and apply the specified \(P\)-to-\(Q\) transformation.

Use the resulting risk-neutral dynamics and complete short-rate coefficients to calculate

\[
\bar A_n,\qquad\bar B_n
\]

for each required maturity.

Convert log bond-price coefficients into annualized yield coefficients using the configured model-period convention:

\[
A_n=-\frac{D}{n}\bar A_n,
\qquad
B_n=-\frac{D}{n}\bar B_n.
\]

**Output:** Candidate affine pricing and yield coefficients.

### Stage 5 — Recover latent states and evaluate the likelihood

**Modules:** `yield_inversion.py`, `likelihood.py`

For each candidate parameter vector:

1. Select the observed yield maturities used for exact inversion.
2. Recover the three latent states from the selected yields.
3. Construct model-implied yields for the remaining maturities.
4. Calculate the measurement errors.
5. Calculate latent-state innovations under the physical measure.
6. Evaluate the complete model-specific log-likelihood, including the relevant Jacobian contribution.
7. Update the candidate parameter vector through numerical optimization.

Repeat until the maximum-likelihood estimation procedure satisfies the convergence criteria.

**Output:** Final second-stage parameter estimates, recovered latent states, fitted yields, and estimation diagnostics.

### Stage 6 — Yield-curve fitting and forecasting

**Module:** `forecasting.py`

Using the estimated physical-measure dynamics, construct future state forecasts:

\[
E_t^P[X_{t+h}].
\]

Map the forecast states into annualized zero-coupon yields:

\[
\widehat Y_{t+h|t}
=
\widehat A+
\widehat B E_t^P[X_{t+h}].
\]

Evaluate in-sample yield fitting and out-of-sample forecasting performance.

**Output:** Fitted and forecast sovereign yield curves, forecast errors, and model-comparison statistics.

## 5. Parameter storage and reproducibility

Each estimation stage should export its results independently.

Use NumPy `.npz` files to preserve matrix shapes and numerical precision.

Maintain human-readable metadata containing:

- Model specification and lag order.
- State-variable names and ordering.
- Data transformations and measurement units.
- Sample dates.
- Short-rate convention and model periods per year.
- Fixed estimation assumptions.
- Selected exact-inversion maturities.
- Parameter restrictions and optimizer configuration.
- Estimation timestamp and code/configuration version.

The second-stage estimation must load first-stage parameters from these saved objects rather than manually copy numerical estimates between notebooks.

Each run should be reproducible from its underlying dataset, configuration, and estimated parameter objects.