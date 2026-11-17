# ============================================================
# Imports
# ============================================================

import numpy as np
import pandas as pd


# ============================================================
# Candidate validation helpers
# ============================================================

class InvalidCandidateError(ValueError):
    """A parameter set cannot produce a usable model evaluation."""
    pass


def require_finite(name, values):
    """Reject missing or infinite numerical values."""
    if not np.isfinite(np.asarray(values)).all():
        raise InvalidCandidateError(
            f"{name} contains non-finite values."
        )


# ============================================================
# Unpack the second-stage parameter vector
#
# Parameter order:
#   0:6    — six lower-triangular rho entries
#   6:9    — three latent short-rate loadings
#   9:14   — five constant market prices of risk
#   14:18  — observable 2 × 2 risk-price block, row by row
#   18:27  — latent 3 × 3 risk-price block, row by row
#
# Fixed restrictions:
#   - rho is lower triangular.
#   - lambda1 has zero observable–latent cross-blocks.
#   - lagged observable states have zero risk-price loadings.
# ============================================================

def unpack_theta2(theta, n_observable_states):
    """Convert 27 free parameters into restricted model objects."""
    theta = np.asarray(theta, dtype=float)

    if theta.shape != (27,):
        raise ValueError(
            "Expected a parameter vector with 27 entries."
        )

    if (
        not isinstance(n_observable_states, (int, np.integer))
        or n_observable_states < 2
        or n_observable_states % 2 != 0
    ):
        raise ValueError(
            "n_observable_states must be a positive multiple of two."
        )

    require_finite("Candidate parameter vector", theta)

    # Latent transition matrix.
    rho = np.zeros((3, 3))
    rho[np.tril_indices(3)] = theta[0:6]

    # Latent short-rate loadings and constant risk prices.
    delta12 = theta[6:9].copy()
    lambda0 = theta[9:14].copy()

    # Free contemporaneous risk-price blocks.
    lambda_oo = theta[14:18].reshape(2, 2).copy()
    lambda_uu = theta[18:27].reshape(3, 3).copy()

    # Full state ordering:
    # current observables, lagged observables, latent factors.
    lambda1 = np.zeros((5, n_observable_states + 3))
    lambda1[:2, :2] = lambda_oo
    lambda1[2:, n_observable_states:] = lambda_uu

    return {
        "rho": rho,
        "delta12": delta12,
        "lambda0": lambda0,
        "lambda_oo": lambda_oo,
        "lambda_uu": lambda_uu,
        "lambda1": lambda1,
    }




# ============================================================
# Construct the full physical state system
#
# State ordering:
#   observable companion states, then three latent factors.
#
# Fixed restrictions:
#   - Zero physical latent intercept.
#   - No observable–latent cross-dynamics.
#   - Identity latent innovation covariance.
#   - Independent observable and latent innovations.
#
# For an observable VAR(6) with two factors:
#   mu:    (15,)
#   Phi:   (15, 15)
#   Sigma: (15, 5)
# ============================================================

def build_physical_system(rho, mu_o, Phi_o, Sigma_o):
    """Combine observable dynamics with a latent transition matrix."""
    rho = np.asarray(rho, dtype=float)
    mu_o = np.asarray(mu_o, dtype=float)
    Phi_o = np.asarray(Phi_o, dtype=float)
    Sigma_o = np.asarray(Sigma_o, dtype=float)

    # Validate dimensions.
    if rho.shape != (3, 3):
        raise ValueError("rho must have shape (3, 3).")

    if mu_o.ndim != 1:
        raise ValueError("mu_o must be a one-dimensional vector.")

    n_o = mu_o.size

    if n_o < 2 or n_o % 2 != 0:
        raise ValueError(
            "The observable-state dimension must be a multiple of two."
        )

    if Phi_o.shape != (n_o, n_o):
        raise ValueError("Phi_o has an incompatible shape.")

    if Sigma_o.shape != (n_o, 2):
        raise ValueError("Sigma_o must have shape (n_observable_states, 2).")

    for name, values in [
        ("rho", rho),
        ("mu_o", mu_o),
        ("Phi_o", Phi_o),
        ("Sigma_o", Sigma_o),
    ]:
        require_finite(name, values)

    if np.any(rho[np.triu_indices(3, k=1)] != 0):
        raise ValueError("rho must be lower triangular.")

    n_states = n_o + 3

    # Physical intercept: latent entries remain zero.
    mu = np.zeros(n_states)
    mu[:n_o] = mu_o

    # Physical transition: cross-block entries remain zero.
    Phi = np.zeros((n_states, n_states))
    Phi[:n_o, :n_o] = Phi_o
    Phi[n_o:, n_o:] = rho

    # Five independent standard-normal shocks:
    # two observable shocks and three latent shocks.
    Sigma = np.zeros((n_states, 5))
    Sigma[:n_o, :2] = Sigma_o
    Sigma[n_o:, 2:] = np.eye(3)

    return mu, Phi, Sigma




# ============================================================
# Compute bond-price and annualized yield coefficients
#
# Inputs:
#   mu_q, Phi_q — risk-neutral transition intercept and matrix
#   Sigma       — state innovation loadings
#   delta0      — decimal short-rate intercept per model period
#   delta1      — full short-rate loading vector
#   maturity_periods — positive integer maturities in model periods
#   periods_per_year — annualization convention, currently 260
#
# Outputs, ordered by the supplied maturities:
#   Abar — log-price intercepts, shape (number_of_maturities,)
#   Bbar — log-price loadings, shape (number_of_maturities, n_states)
#   A   — annualized decimal yield intercepts
#   B   — annualized decimal yield loadings
#
# Each row of Bbar stores the transpose of the theoretical
# column vector Bbar_n.
#
# Coefficients depend on the parameter set and maturity, not date.
# No latent-state observations are needed for this calculation.
# ============================================================



def compute_yield_coefficients(
    mu_q,
    Phi_q,
    Sigma,
    delta0,
    delta1,
    maturity_periods,
    periods_per_year,
):
    """Compute log-price and annualized decimal yield coefficients."""
    mu_q = np.asarray(mu_q, dtype=float)
    Phi_q = np.asarray(Phi_q, dtype=float)
    Sigma = np.asarray(Sigma, dtype=float)
    delta1 = np.asarray(delta1, dtype=float)
    delta0 = float(delta0)

    n_states = delta1.size

    # Shape errors indicate inconsistent model construction.
    if delta1.shape != (n_states,) or mu_q.shape != (n_states,):
        raise ValueError("mu_q and delta1 must be matching vectors.")
    if Phi_q.shape != (n_states, n_states):
        raise ValueError("Phi_q has an incompatible shape.")
    if Sigma.ndim != 2 or Sigma.shape[0] != n_states:
        raise ValueError("Sigma has an incompatible shape.")

    periods = np.asarray(maturity_periods, dtype=float)
    if (
        periods.ndim != 1
        or periods.size == 0
        or not np.isfinite(periods).all()
        or np.any(periods < 1)
        or np.any(periods != np.floor(periods))
    ):
        raise ValueError("Maturities must be positive integer model periods.")

    if not np.isfinite(periods_per_year) or periods_per_year <= 0:
        raise ValueError("periods_per_year must be finite and positive.")

    periods = periods.astype(int)

    for name, values in [
        ("mu_q", mu_q),
        ("Phi_q", Phi_q),
        ("Sigma", Sigma),
        ("delta0", delta0),
        ("delta1", delta1),
    ]:
        require_finite(name, values)

    # Row n stores the coefficients for an n-period bond.
    max_period = int(periods.max())
    Abar_path = np.zeros(max_period + 1)
    Bbar_path = np.zeros((max_period + 1, n_states))

    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for n in range(max_period):
                b_previous = Bbar_path[n]

                # b' Sigma Sigma' b = (Sigma' b)' (Sigma' b).
                shock_exposure = Sigma.T @ b_previous

                Abar_path[n + 1] = (
                    Abar_path[n]
                    + b_previous @ mu_q
                    + 0.5 * (shock_exposure @ shock_exposure)
                    - delta0
                )

                Bbar_path[n + 1] = (
                    Phi_q.T @ b_previous - delta1
                )

            # Select the requested maturities in the supplied order.
            Abar = Abar_path[periods].copy()
            Bbar = Bbar_path[periods].copy()

            annualization = periods_per_year / periods
            A = -annualization * Abar
            B = -annualization[:, None] * Bbar

    except FloatingPointError as error:
        raise InvalidCandidateError(
            "Numerical overflow or invalid arithmetic in pricing recursion."
        ) from error

    for name, values in [
        ("Log-price intercepts", Abar_path),
        ("Log-price loadings", Bbar_path),
        ("Yield intercepts", A),
        ("Yield loadings", B),
    ]:
        require_finite(name, values)

    # Confirm the one-period initialization implied by the recursion.
    assert np.allclose(Abar_path[1], -delta0)
    assert np.allclose(Bbar_path[1], -delta1)

    return {
        "Abar": Abar,
        "Bbar": Bbar,
        "A": A,
        "B": B,
    }




# ============================================================
# Recover latent states from three exact-inversion yields
#
# Inputs:
#   selected_yields     — annualized decimal yields, dates as rows
#   observed_states     — observable companion states, dates as rows
#   A_selected          — three selected yield intercepts
#   B_observed_selected — observable loadings for those maturities
#   B_latent_selected   — 3 × 3 latent loading block
#
# Required ordering:
#   Yield columns and coefficient rows must refer to the same
#   three maturities in the same order.
#   Observable-state columns must match the loading columns.
#   Yield and observable-state rows must refer to identical dates.
#
# Outputs:
#   X_u              — recovered latent states, shape (n_dates, 3)
#   condition_number — condition number of the inversion block
#
# Solves the linear system without explicitly forming an inverse.
# Rejects singular or excessively ill-conditioned inversion blocks.
# Date labels must be checked in the notebook before conversion
# to NumPy arrays; this function checks dimensions only.
# ============================================================


def recover_latent_states(
    selected_yields,
    observed_states,
    A_selected,
    B_observed_selected,
    B_latent_selected,
    max_condition_number=1e10,
):
    """
    Inputs use dates as rows.
    Returns latent states with shape (number_of_dates, 3).
    """
    Y = np.asarray(selected_yields, dtype=float)
    X_o = np.asarray(observed_states, dtype=float)
    A = np.asarray(A_selected, dtype=float)
    B_o = np.asarray(B_observed_selected, dtype=float)
    B_u = np.asarray(B_latent_selected, dtype=float)

    # Shape problems indicate implementation errors, not bad candidates.
    if Y.ndim != 2 or Y.shape[1] != 3:
        raise ValueError("Selected yields must have three columns.")
    if X_o.ndim != 2 or X_o.shape[0] != Y.shape[0]:
        raise ValueError("Yield and observable-state rows must align.")
    if A.shape != (3,) or B_o.shape != (3, X_o.shape[1]):
        raise ValueError("Unexpected selected-yield coefficient shapes.")
    if B_u.shape != (3, 3):
        raise ValueError("The latent inversion block must be 3 × 3.")

    for name, values in [
        ("Selected yields", Y),
        ("Observable states", X_o),
        ("A", A),
        ("B_observed", B_o),
        ("B_latent", B_u),
    ]:
        require_finite(name, values)

    try:
        condition_number = np.linalg.cond(B_u)

        if (
            not np.isfinite(condition_number)
            or condition_number > max_condition_number
        ):
            raise InvalidCandidateError(
                "Latent inversion matrix is singular or poorly conditioned."
            )

        rhs = Y - A - X_o @ B_o.T
        X_u = np.linalg.solve(B_u, rhs.T).T

    except np.linalg.LinAlgError as error:
        raise InvalidCandidateError("Latent inversion failed.") from error

    require_finite("Recovered latent states", X_u)

    return X_u, condition_number






# ============================================================
# Construct the observable state at a forecast origin
#
# Ordering:
#   CDS_diff_t, VSTOXX_t,
#   CDS_diff_t-1, VSTOXX_t-1,
#   ...
#   CDS_diff_t-5, VSTOXX_t-5.
#
# Uses actual observations only, through the selected origin.
# ============================================================

def construct_observed_state(
    factor_panel,
    origin_date,
    factor_columns,
    lag_order,
):
    """Return the observable companion state at one origin."""
    if len(factor_columns) != 2:
        raise ValueError("Exactly two ordered factor columns are required.")

    if not isinstance(lag_order, (int, np.integer)) or lag_order < 1:
        raise ValueError("lag_order must be a positive integer.")

    if (
        not factor_panel.index.is_unique
        or not factor_panel.index.is_monotonic_increasing
    ):
        raise ValueError("Factor dates must be unique and increasing.")

    origin_date = pd.Timestamp(origin_date)

    if origin_date not in factor_panel.index:
        raise ValueError("The forecast origin is missing from the factor panel.")

    # Select only observations available through the origin.
    history = factor_panel.loc[:origin_date, factor_columns].tail(
        lag_order
    )

    if len(history) != lag_order:
        raise ValueError("Insufficient factor history at the forecast origin.")

    # Reverse dates: current observation first, then preceding lags.
    observed_state = (
        history.iloc[::-1]
        .to_numpy(dtype=float)
        .reshape(-1)
    )

    require_finite("Current observable state", observed_state)

    return observed_state





# ============================================================
# Produce a one-step forecast from one observation date
#
# Inputs:
#   factor_history — actual factors through the origin
#   origin_yields  — one row of inversion yields, annual decimals
#   origin_date    — date at which the forecast is produced
#   factor_columns — ordered CDS and VSTOXX column names
#   fixed_model    — fixed transition and pricing objects
#
# No target-date observations are supplied.
# ============================================================

def forecast_one_origin(
    factor_history,
    origin_yields,
    fixed_model,
    *,
    origin_date,
    factor_columns,
):
    """Recover the current state and forecast next-period yields."""
    origin_date = pd.Timestamp(origin_date)

    # Reject future rows rather than silently allowing them as inputs.
    if factor_history.empty:
        raise ValueError("Factor history is empty.")

    if (factor_history.index > origin_date).any():
        raise ValueError("Factor history contains observations after the origin.")

    if (
        origin_yields.shape != (1, 3)
        or origin_yields.index[0] != origin_date
    ):
        raise ValueError(
            "origin_yields must contain exactly one row for the origin."
        )

    if not origin_yields.columns.is_unique:
        raise ValueError("Inversion-yield columns must be unique.")

    n_observable = fixed_model["n_observable_states"]
    state_names = list(fixed_model["state_names"])

    # Verify that the requested factor order matches the estimated state.
    expected_observable_names = [
        f"{column}_lag{lag}"
        for lag in range(fixed_model["var_lag_order"])
        for column in factor_columns
    ]

    if expected_observable_names != state_names[:n_observable]:
        raise ValueError("Factor order does not match the estimated state.")

    # 1. Assemble the actual current observable state.
    observed_state = construct_observed_state(
        factor_panel=factor_history,
        origin_date=origin_date,
        factor_columns=factor_columns,
        lag_order=fixed_model["var_lag_order"],
    )

    # 2. Recover the current latent state from actual origin yields.
    latent_rows, condition_number = recover_latent_states(
        selected_yields=origin_yields.to_numpy(dtype=float),
        observed_states=observed_state.reshape(1, -1),
        A_selected=fixed_model["A_selected"],
        B_observed_selected=fixed_model["B_observed_selected"],
        B_latent_selected=fixed_model["B_latent_selected"],
        max_condition_number=fixed_model["max_condition_number"],
    )

    latent_state = latent_rows[0].copy()

    # 3. Assemble the full current state.
    current_state = np.concatenate([
        observed_state,
        latent_state,
    ])

    if current_state.shape != (len(state_names),):
        raise ValueError("Current state has an incompatible dimension.")

    # 4. Forecast the full state using physical dynamics.
    # 5. Convert the predicted state into annualized decimal yields.
    with np.errstate(over="raise", invalid="raise"):
        predicted_state = (
            fixed_model["mu"]
            + fixed_model["Phi"] @ current_state
        )

        predicted_yields = (
            fixed_model["A"]
            + fixed_model["B"] @ predicted_state
        )

    require_finite("Predicted state", predicted_state)
    require_finite("Predicted yields", predicted_yields)

    if predicted_yields.shape != (len(fixed_model["maturity_labels"]),):
        raise ValueError("Predicted yields have an incompatible dimension.")

    return {
        "origin_date": origin_date,
        "latent_state": latent_state,
        "current_state": current_state,
        "predicted_state": predicted_state,
        "predicted_latent_state": predicted_state[n_observable:].copy(),
        "predicted_yields": predicted_yields,
        "condition_number": condition_number,
    }