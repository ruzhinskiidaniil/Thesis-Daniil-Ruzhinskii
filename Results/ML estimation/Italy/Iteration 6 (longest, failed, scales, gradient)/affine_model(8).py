# ============================================================
# Imports
# ============================================================

import numpy as np
import pandas as pd


from collections import Counter
from time import perf_counter

from scipy.optimize import minimize
from scipy.stats import norm
from statsmodels.tools.numdiff import approx_hess
from statsmodels.tools.numdiff import approx_fprime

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
# AUGMENTED ATSM — RESTRICTED PARAMETER RECONSTRUCTION
# ============================================================
#
# FREE PARAMETER VECTOR: K = 25
#
#   theta[0:6]   : rho, lower-triangular entries       (6)
#   theta[6:9]   : latent short-rate loadings          (3)
#   theta[9:12]  : latent constant risk prices         (3)
#   theta[12:16] : observable lambda_oo, row-major     (4)
#   theta[16:25] : latent lambda_uu, row-major         (9)
#
# STRUCTURAL RESTRICTIONS:
#
#   lambda0[0:2] = 0 exactly (CDS and VSTOXX).
#   rho is lower triangular.
#   lambda1 contains only the observable 2x2 block
#   and the latent 3x3 block.
#   All observable/latent cross-blocks and lagged
#   observable risk-price loadings remain zero.
#
# These restrictions are enforced BEFORE pricing or
# likelihood evaluation for every parameter candidate.
# ============================================================

def unpack_theta2(theta, n_observable_states):
    """Reconstruct the restricted augmented ATSM from 25 free values."""

    theta = np.asarray(theta, dtype=float)

    # 1. Validate the optimizer-supplied parameter vector.
    if theta.shape != (25,):
        raise ValueError(
            "Expected exactly 25 free second-stage parameters."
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

    # 2. Reconstruct the physical latent transition matrix.
    rho = np.zeros((3, 3), dtype=float)
    rho[np.tril_indices(3)] = theta[0:6]

    # 3. Recover the freely estimated short-rate loadings.
    delta12 = theta[6:9].copy()

    # 4. Reconstruct lambda0.
    #
    # Only its three latent components are free.
    # The two observable constant risk prices are fixed at zero.
    lambda0 = np.zeros(5, dtype=float)
    lambda0[2:5] = theta[9:12]

    # 5. Reconstruct state-dependent risk-price blocks.
    lambda_oo = theta[12:16].reshape(2, 2).copy()
    lambda_uu = theta[16:25].reshape(3, 3).copy()

    # 6. Insert permitted blocks into the complete matrix.
    lambda1 = np.zeros(
        (5, n_observable_states + 3),
        dtype=float,
    )

    lambda1[:2, :2] = lambda_oo
    lambda1[2:, n_observable_states:] = lambda_uu

    # 7. Verify exact structural restrictions.
    assert np.array_equal(lambda0[:2], np.zeros(2))
    assert np.all(rho[np.triu_indices(3, k=1)] == 0)
    assert np.all(lambda1[:, 2:n_observable_states] == 0)
    assert np.all(lambda1[:2, n_observable_states:] == 0)
    assert np.all(lambda1[2:, :2] == 0)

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
# AUGMENTED ATSM — NEGATIVE LOG-LIKELIHOOD FACTORY
# ============================================================
#
# PURPOSE
# -------
# Construct the conditional, profiled negative log-likelihood
# for the augmented Gaussian affine term structure model.
#
# The factory operates at TWO levels:
#
#   A. FACTORY INITIALIZATION — executed ONCE
#      Receive, copy, and validate the fixed estimation inputs.
#
#   B. LIKELIHOOD EVALUATION — executed for EVERY candidate theta
#      Reconstruct model parameters, price bonds, recover latent
#      states, calculate likelihood contributions, and return NLL.
#
# MODEL STRUCTURE
# ---------------
# Observable block:
#   Xo_t — observable VAR companion states (e.g., 12 states).
#
# Latent block:
#   Xu_t — three unobserved yield-curve factors.
#
# Full state:
#   X_t = [Xo_t, Xu_t].
#
# For a two-variable VAR(6), the model contains:
#   - 12 observable companion states
#   -  3 latent states
#   -  5 primitive stochastic innovations
#   - 27 freely estimated second-stage parameters
#
# CONDITIONAL LOG-LIKELIHOOD
# --------------------------
# For observations t = 2, ..., T:
#
#   log L(theta) = sum_t [
#       observable log-likelihood (fixed)
#       + latent transition log-likelihood
#       + measurement-error log-likelihood
#       + exact-inversion Jacobian
#   ]
#
# The function RETURNS the negative of this sum because
# scipy.optimize.minimize() performs MINIMIZATION.
# ============================================================


def make_augmented_negative_log_likelihood(
    *,
    mu_o,
    Phi_o,
    Sigma_o,
    delta0_hat,
    delta11_hat,
    maturity_periods,
    model_periods_per_year,
    objective_Y,
    objective_Xo,
    inversion_positions,
    measurement_positions,
    observable_loglik_fixed,
):
    """
    Bind the fixed model inputs and return the likelihood objective.

    Parameters
    ----------
    mu_o : array, shape (n_observable_states,)
        Fixed physical transition intercept of the observable VAR
        companion system, estimated in the first stage.

    Phi_o : array, shape (n_observable_states, n_observable_states)
        Fixed physical transition matrix of the observable VAR.

    Sigma_o : array, shape (n_observable_states, 2)
        Fixed loading matrix for the two observable VAR innovations.
        Companion lag-shift rows have no independent stochastic shocks.

    delta0_hat : float
        Fixed short-rate intercept, expressed in decimal units per
        model period, obtained from the first-stage short-rate OLS.

    delta11_hat : array, shape (n_observable_states,)
        Fixed short-rate loadings on the observable companion states.

    maturity_periods : array, shape (M,)
        Zero-coupon bond maturities expressed as integer numbers
        of model periods, ordered to match the yield-data columns.

    model_periods_per_year : float
        Number of model periods per year, used to annualize
        fitted yields (e.g., 260 business-day periods).

    objective_Y : array, shape (T, M)
        Observed zero-coupon yields, in annualized decimal units.
        Rows correspond to dates; columns correspond to maturities.

    objective_Xo : array, shape (T, n_observable_states)
        Aligned observable companion-state observations.
        Must contain the same dates and ordering as objective_Y.

    inversion_positions : array, shape (3,)
        Column positions of the three yields assumed to be
        observed without measurement error and used to recover
        the three latent factors exactly.

    measurement_positions : array, shape (M - 3,)
        Column positions of all remaining maturities, which
        are assigned independent Gaussian measurement errors.

    observable_loglik_fixed : array, shape (T - 1,)
        Fixed per-date observable VAR Gaussian log-likelihood.
        Uses the two primitive observable innovations.
        The first observation is excluded consistently with
        the conditional likelihood.

    Returns
    -------
    negative_log_likelihood : callable
        Function accepting:

            theta : array, shape (27,)
                Candidate second-stage structural parameters.

            raise_on_invalid : bool, default False
                If False, reject invalid candidates with np.inf.
                If True, raise the underlying numerical rejection
                error for diagnostic inspection.

        Returns one scalar: negative conditional log-likelihood.
    """

    # ========================================================
    # STAGE 0 — BIND THE FIXED ESTIMATION INPUTS
    # ========================================================
    #
    # This stage executes ONCE, when the notebook calls:
    #
    # negative_log_likelihood = (
    #     make_augmented_negative_log_likelihood(...)
    # )
    #
    # The fixed first-stage estimates and training observations
    # are copied into local arrays.
    #
    # These arrays are subsequently retained by the nested
    # negative_log_likelihood() function through a closure.
    #
    # Consequently, the optimizer only needs to supply theta,
    # not the complete training dataset on every evaluation.
    # ========================================================

    mu_o = np.asarray(mu_o, dtype=float).copy()
    Phi_o = np.asarray(Phi_o, dtype=float).copy()
    Sigma_o = np.asarray(Sigma_o, dtype=float).copy()

    delta0_hat = float(delta0_hat)
    delta11_hat = np.asarray(delta11_hat, dtype=float).copy()

    maturity_periods = np.asarray(maturity_periods).copy()

    objective_Y = np.asarray(objective_Y, dtype=float).copy()
    objective_Xo = np.asarray(objective_Xo, dtype=float).copy()

    inversion_positions = np.asarray(
        inversion_positions, dtype=int
    ).copy()

    measurement_positions = np.asarray(
        measurement_positions, dtype=int
    ).copy()

    observable_loglik_fixed = np.asarray(
        observable_loglik_fixed, dtype=float
    ).copy()

    # --------------------------------------------------------
    # 0.1 Validate the dimensions of the estimation panel.
    # --------------------------------------------------------
    #
    # T = number of training dates.
    # M = number of observed yield maturities.
    #
    # Both observation matrices must have T aligned rows.
    #
    # At least two observations are required because the
    # conditional transition likelihood uses Xu_t and Xu_{t-1}.

    if objective_Y.ndim != 2 or objective_Y.shape[0] < 2:
        raise ValueError(
            "Training yields must be a 2D array with at least two dates."
        )

    if objective_Xo.ndim != 2:
        raise ValueError(
            "Observable states must be a 2D array."
        )

    T, M = objective_Y.shape
    n_observable_states = objective_Xo.shape[1]

    if objective_Xo.shape[0] != T:
        raise ValueError(
            "Observable states and yields must have the same number of dates."
        )

    # --------------------------------------------------------
    # 0.2 Validate fixed first-stage model dimensions.
    # --------------------------------------------------------
    #
    # The observable VAR parameters must agree with the number
    # and ordering of columns in objective_Xo.
    #
    # Sigma_o has exactly two columns because the observable
    # VAR contains two primitive stochastic innovations.
    #
    # The remaining companion states represent deterministic
    # lag shifts, rather than additional independent shocks.

    if (
        mu_o.shape != (n_observable_states,)
        or Phi_o.shape != (
            n_observable_states,
            n_observable_states,
        )
        or Sigma_o.shape != (n_observable_states, 2)
        or delta11_hat.shape != (n_observable_states,)
    ):
        raise ValueError(
            "Incompatible observable-system dimensions."
        )

    # The likelihood is conditional on the first observation:
    #
    #   T observed dates -> T - 1 transition contributions.

    if observable_loglik_fixed.shape != (T - 1,):
        raise ValueError(
            "Observable likelihood has incorrect length."
        )

    # Each maturity must have one corresponding yield column.

    if len(maturity_periods) != M:
        raise ValueError(
            "Maturity and yield dimensions differ."
        )

    # --------------------------------------------------------
    # 0.3 Validate the exact-inversion specification.
    # --------------------------------------------------------
    #
    # Three distinct maturities are used for exact inversion.
    #
    # The remaining M - 3 maturities are used to construct
    # the measurement-error likelihood.
    #
    # Both groups must contain valid, nonoverlapping positions.
    # Together they must cover all M observed maturities.

    if (
        inversion_positions.shape != (3,)
        or np.unique(inversion_positions).size != 3
        or measurement_positions.size != M - 3
        or np.unique(measurement_positions).size != M - 3
        or np.any(inversion_positions < 0)
        or np.any(measurement_positions < 0)
        or np.any(inversion_positions >= M)
        or np.any(measurement_positions >= M)
        or set(inversion_positions) & set(measurement_positions)
    ):
        raise ValueError(
            "Invalid inversion/measurement maturity positions."
        )

    # --------------------------------------------------------
    # 0.4 Validate fixed numerical inputs.
    # --------------------------------------------------------
    #
    # Fixed inputs should be valid BEFORE beginning optimization.
    # Candidate-specific errors are handled separately below.

    for name, values in [
        ("Observable intercept", mu_o),
        ("Observable transition", Phi_o),
        ("Observable shocks", Sigma_o),
        ("Short-rate intercept", delta0_hat),
        ("Short-rate loadings", delta11_hat),
        ("Training yields", objective_Y),
        ("Observable states", objective_Xo),
        ("Fixed observable likelihood", observable_loglik_fixed),
    ]:
        require_finite(name, values)

    # ========================================================
    # STAGES 1–9 — CANDIDATE-SPECIFIC LIKELIHOOD
    # ========================================================
    #
    # This nested function is returned to the notebook.
    #
    # Powell calls it repeatedly with candidate parameter
    # vectors theta of dimension 27.
    #
    # The fixed inputs above do NOT need to be passed again.
    #
    # For each candidate:
    #   1. Reconstruct structural parameters and P dynamics
    #   2. Construct Q dynamics and short-rate loadings
    #   3. Compute no-arbitrage yield coefficients
    #   4. Recover latent factors through exact inversion
    #   5. Evaluate latent transition likelihood
    #   6. Calculate yield measurement errors
    #   7. Profile variances and evaluate measurement likelihood
    #   8. Calculate the exact-inversion Jacobian
    #   9. Combine contributions and return negative loglik
    # ========================================================

    def negative_log_likelihood(
        theta,
        *,
        raise_on_invalid=False,
    ):
        """
        Evaluate the candidate-specific conditional profile likelihood.

        The objective is recalculated from the supplied theta.
        No previously recovered latent states, pricing coefficients,
        or profiled measurement-error variances are reused.
        """

        try:
            # Reject numerical overflows, invalid operations,
            # and division-by-zero as FloatingPointError.
            #
            # This allows invalid candidates to be rejected by
            # the optimizer without silently propagating NaN/inf.

            with np.errstate(
                over="raise",
                invalid="raise",
                divide="raise",
            ):

                # ============================================
                # STEP 1 — RECONSTRUCT PARAMETERS AND
                #          PHYSICAL (P) DYNAMICS
                # ============================================
                #
                # The free parameter vector contains:
                #
                #   theta = (
                #       rho:        6 parameters
                #       delta12:    3 parameters
                #       lambda0:    5 parameters
                #       lambda_oo:  4 parameters
                #       lambda_uu:  9 parameters
                #   )
                #
                # unpack_theta2() restores the restricted
                # rho and lambda1 matrices.
                #
                # The full physical state transition is:
                #
                #   X_{t+1} = mu + Phi X_t + Sigma eps_{t+1}
                #
                # where:
                #   - observable VAR dynamics remain fixed;
                #   - latent intercepts are zero;
                #   - latent transition is governed by rho;
                #   - latent innovation covariance is I_3;
                #   - observable and latent innovations
                #     are independent in this specification.

                parameters = unpack_theta2(
                    theta,
                    n_observable_states,
                )

                mu, Phi, Sigma = build_physical_system(
                    rho=parameters["rho"],
                    mu_o=mu_o,
                    Phi_o=Phi_o,
                    Sigma_o=Sigma_o,
                )

                # ============================================
                # STEP 2 — CONSTRUCT RISK-NEUTRAL (Q)
                #          DYNAMICS AND SHORT RATE
                # ============================================
                #
                # Market prices of risk transform the
                # physical dynamics into risk-neutral dynamics:
                #
                #   mu^Q  = mu^P  - Sigma lambda0
                #   Phi^Q = Phi^P - Sigma lambda1
                #
                # Both lambda0 and lambda1 depend on theta.
                #
                # The one-period short rate is:
                #
                #   r_t = delta0 + delta1' X_t
                #
                # The short-rate intercept and observable
                # loadings are fixed from first-stage OLS.
                #
                # The three latent loadings delta12 are
                # estimated jointly with the other ML parameters.

                mu_q = mu - Sigma @ parameters["lambda0"]

                Phi_q = Phi - Sigma @ parameters["lambda1"]

                delta1 = np.concatenate([
                    delta11_hat,
                    parameters["delta12"],
                ])

                # ============================================
                # STEP 3 — CALCULATE NO-ARBITRAGE
                #          ZERO-COUPON YIELD COEFFICIENTS
                # ============================================
                #
                # Affine bond prices satisfy:
                #
                #   log P_t^(n) = Abar_n + Bbar_n' X_t
                #
                # The pricing recursion produces Abar_n and
                # Bbar_n for the requested maturities under Q.
                #
                # The coefficients are then converted into
                # annualized continuously compounded yields:
                #
                #   Y_t^(n) = A_n + B_n X_t
                #
                # A and B depend on theta through:
                #   mu_q, Phi_q, and the short-rate loadings.
                #
                # Thus, bond-pricing coefficients MUST be
                # recalculated for every candidate theta.

                pricing = compute_yield_coefficients(
                    mu_q=mu_q,
                    Phi_q=Phi_q,
                    Sigma=Sigma,
                    delta0=delta0_hat,
                    delta1=delta1,
                    maturity_periods=maturity_periods,
                    periods_per_year=model_periods_per_year,
                )

                A = pricing["A"]
                B = pricing["B"]

                # Partition the full yield-loading matrix:
                #
                #   Y_t = A + B_o Xo_t + B_u Xu_t
                #
                # B_o loads on observable companion states.
                # B_u loads on the three latent factors.

                B_o = B[:, :n_observable_states]
                B_u = B[:, n_observable_states:]

                # ============================================
                # STEP 4 — RECOVER THE THREE LATENT FACTORS
                #          USING EXACT YIELD INVERSION
                # ============================================
                #
                # The three selected yields have zero
                # measurement error by model assumption.
                #
                # For those yields:
                #
                #   Y_t* = A* + B_o* Xo_t + B_u* Xu_t
                #
                # Therefore:
                #
                #   Xu_t = (B_u*)^(-1)
                #          [Y_t* - A* - B_o* Xo_t]
                #
                # recover_latent_states() solves this linear
                # system without explicitly inverting B_u*.
                #
                # It also rejects singular or excessively
                # ill-conditioned latent loading matrices.

                B_u_selected = B_u[inversion_positions]

                Xu, _ = recover_latent_states(
                    selected_yields=objective_Y[
                        :, inversion_positions
                    ],
                    observed_states=objective_Xo,
                    A_selected=A[inversion_positions],
                    B_observed_selected=B_o[
                        inversion_positions
                    ],
                    B_latent_selected=B_u_selected,
                )

                # Verify the identifying condition:
                #
                # Recovered factors must reconstruct the
                # three selected observed yields exactly,
                # up to numerical tolerance.
                #
                # This check prevents an invalid candidate
                # from entering the likelihood calculation.

                reconstructed = (
                    A[inversion_positions]
                    + objective_Xo
                    @ B_o[inversion_positions].T
                    + Xu @ B_u_selected.T
                )

                if not np.allclose(
                    reconstructed,
                    objective_Y[:, inversion_positions],
                    rtol=1e-8,
                    atol=1e-10,
                ):
                    raise InvalidCandidateError(
                        "Latent states fail exact yield reconstruction."
                    )

                # ============================================
                # STEP 5 — EVALUATE THE LATENT TRANSITION
                #          GAUSSIAN LOG-LIKELIHOOD
                # ============================================
                #
                # Under P, latent factors follow:
                #
                #   Xu_t = rho Xu_{t-1} + u_t
                #
                # where:
                #
                #   u_t ~ N(0, I_3)
                #
                # Having recovered Xu_t from observed yields,
                # compute the implied latent innovations:
                #
                #   u_t(theta) = Xu_t - rho Xu_{t-1}
                #
                # The conditional Gaussian log-density is:
                #
                #   log f(u_t) =
                #       -(3/2) log(2pi) - (1/2) u_t'u_t
                #
                # The first date is excluded because this
                # is a conditional transition likelihood.
                #
                # Hence latent_loglik has T - 1 entries.

                latent_errors = (
                    Xu[1:]
                    - Xu[:-1] @ parameters["rho"].T
                )

                require_finite(
                    "Latent innovations",
                    latent_errors,
                )

                latent_loglik = (
                    -0.5 * 3 * np.log(2 * np.pi)
                    -0.5 * np.sum(
                        latent_errors**2,
                        axis=1,
                    )
                )

                # ============================================
                # STEP 6 — CALCULATE FITTED YIELDS AND
                #          MEASUREMENT ERRORS
                # ============================================
                #
                # Given the recovered factors, all maturities
                # can be fitted using:
                #
                #   Yhat_t = A + B_o Xo_t + B_u Xu_t
                #
                # Only the non-inversion maturities contribute
                # to the measurement-error likelihood.
                #
                # Their measurement residuals are:
                #
                #   e_t,j = Y_t,j - Yhat_t,j
                #
                # Residuals are evaluated on dates t=2,...,T,
                # consistently with the transition likelihood.

                fitted_yields = (
                    A
                    + objective_Xo @ B_o.T
                    + Xu @ B_u.T
                )

                measurement_errors = (
                    objective_Y[1:, measurement_positions]
                    - fitted_yields[
                        1:, measurement_positions
                    ]
                )

                require_finite(
                    "Fitted yields",
                    fitted_yields,
                )

                require_finite(
                    "Measurement errors",
                    measurement_errors,
                )

                # ============================================
                # STEP 7 — PROFILE MEASUREMENT-ERROR
                #          VARIANCES AND EVALUATE LIKELIHOOD
                # ============================================
                #
                # For each non-inversion maturity j:
                #
                #   e_t,j ~ N(0, sigma_j^2)
                #
                # Measurement errors are assumed independent
                # across maturities in this specification.
                #
                # Rather than adding sigma_j^2 to theta,
                # estimate each variance analytically for
                # the CURRENT candidate:
                #
                #   sigmahat_j^2(theta)
                #       = (1 / (T-1)) sum_{t=2}^T e_t,j^2
                #
                # This is a profile-likelihood approach:
                #
                #   - theta determines fitted yields;
                #   - fitted yields determine residuals;
                #   - residuals determine profiled variances;
                #   - profiled variances enter the likelihood.
                #
                # Variances must be finite and strictly
                # positive for valid Gaussian log-densities.

                measurement_variances = np.mean(
                    measurement_errors**2,
                    axis=0,
                )

                require_finite(
                    "Measurement-error variances",
                    measurement_variances,
                )

                if np.any(measurement_variances <= 0):
                    raise InvalidCandidateError(
                        "Measurement-error variances must be positive."
                    )

                # Sum independent Gaussian measurement
                # log-densities across maturities:
                #
                #   log f(e_t) =
                #       -(J/2) log(2pi)
                #       -(1/2) sum_j log(sigmahat_j^2)
                #       -(1/2) sum_j e_t,j^2/sigmahat_j^2
                #
                # where J = M - 3 measurement-error yields.
                #
                # measurement_loglik has T - 1 entries.

                measurement_loglik = (
                    -0.5 * len(measurement_positions)
                    * np.log(2 * np.pi)
                    -0.5 * np.log(
                        measurement_variances
                    ).sum()
                    -0.5 * np.sum(
                        measurement_errors**2
                        / measurement_variances,
                        axis=1,
                    )
                )

                # ============================================
                # STEP 8 — CALCULATE THE EXACT-INVERSION
                #          JACOBIAN CONTRIBUTION
                # ============================================
                #
                # The latent factors are not observed directly:
                # they are recovered from three observed yields.
                #
                # Consequently, when evaluating the density
                # of the observed inversion yields, the change
                # of variables contributes the Jacobian:
                #
                #   log |det(dXu_t / dY_t*)|
                #       = -log |det(B_u*)|
                #
                # This correction is essential because
                # B_u* depends on theta.
                #
                # np.linalg.slogdet computes the log absolute
                # determinant without explicitly computing
                # the potentially unstable determinant itself.
                #
                # The loading matrix is constant across dates,
                # so the same Jacobian contribution is added
                # once per conditional likelihood date.

                sign, log_abs_det = np.linalg.slogdet(
                    B_u_selected
                )

                if sign == 0 or not np.isfinite(log_abs_det):
                    raise InvalidCandidateError(
                        "Invalid latent inversion determinant."
                    )

                # ============================================
                # STEP 9 — COMBINE THE CONDITIONAL
                #          LOG-LIKELIHOOD CONTRIBUTIONS
                # ============================================
                #
                # For every conditional date t:
                #
                #   ell_t(theta) =
                #       ell_t^observable
                #       + ell_t^latent(theta)
                #       + ell_t^measurement(theta)
                #       - log|det(B_u*(theta))|
                #
                # The observable contribution was calculated
                # ONCE using fixed first-stage VAR estimates.
                #
                # The other contributions are candidate-specific.
                #
                # Every component must refer to the SAME
                # T - 1 conditional dates.

                per_date_loglik = (
                    observable_loglik_fixed
                    + latent_loglik
                    + measurement_loglik
                    - log_abs_det
                )

                require_finite(
                    "Per-date log-likelihood",
                    per_date_loglik,
                )

                # Sum contributions across the training sample:
                #
                #   ell(theta) = sum_{t=2}^T ell_t(theta)
                #
                # Return the NEGATIVE log-likelihood:
                #
                #   NLL(theta) = -ell(theta)
                #
                # Powell minimizes this quantity.
                # A smaller NLL corresponds to a larger
                # log-likelihood.

                loglik = float(np.sum(per_date_loglik))

                require_finite(
                    "Total log-likelihood",
                    loglik,
                )

                return -loglik

        # ================================================
        # STEP 10 — REJECT NUMERICALLY INVALID CANDIDATES
        # ================================================
        #
        # If an invalid candidate causes a recognized
        # numerical failure:
        #
        #   raise_on_invalid=False:
        #       Return np.inf, allowing Powell to reject
        #       the candidate and continue its search.
        #
        #   raise_on_invalid=True:
        #       Re-raise the exception so the optimizer
        #       wrapper or diagnostic code can record it.
        #
        # Unexpected programming errors are deliberately
        # not swallowed by this exception handler.

        except (InvalidCandidateError, FloatingPointError):
            if raise_on_invalid:
                raise

            return np.inf

    # ========================================================
    # FINAL STEP — RETURN THE CONFIGURED LIKELIHOOD
    # ========================================================
    #
    # This does NOT evaluate the likelihood immediately.
    #
    # It returns the nested function, which retains access
    # to all previously validated fixed inputs.
    #
    # The notebook can then evaluate:
    #
    #   negative_log_likelihood(theta)
    #
    # or pass the function into:
    #
    #   run_ml_optimizer(
    #       ...,
    #       objective=negative_log_likelihood,
    #   )
    #
    # The factory is executed once per estimation setup;
    # the returned function is executed repeatedly for
    # different candidate parameter vectors.
    # ========================================================

    return negative_log_likelihood





# ============================================================
# GENERIC MAXIMUM-LIKELIHOOD OPTIMIZER — SCALED POWELL
# ============================================================
#
# PURPOSE
# -------
# Numerically minimize a supplied negative log-likelihood
# function and retain diagnostics for every objective evaluation.
#
# The optimizer is MODEL-INDEPENDENT:
#   - Augmented ATSM: 27 free parameters
#   - Yields-only ATSM: potentially 21 free parameters
#
# The mathematical model is defined by the supplied objective.
# This optimizer only determines which theta minimizes it.
#
# PIPELINE
# --------
# 0. Validate inputs and construct optimization settings.
# 1. Initialize evaluation history and best-candidate tracking.
# 2. Define the scaled, tracked objective evaluated by Powell.
# 3. Validate the initial parameter vector.
# 4. Run Powell minimization in scaled coordinates.
# 5. Convert the optimizer endpoint to structural parameters.
# 6. Assemble evaluation and rejection diagnostics.
# 7. Return the optimizer result and best valid candidate.
#
# REQUIRED MODULE IMPORTS
# -----------------------
# from collections import Counter
# from time import perf_counter
# import numpy as np
# import pandas as pd
# from scipy.optimize import minimize
#
# Also requires InvalidCandidateError from affine_model.py.
# ============================================================


def run_ml_optimizer(
    theta_start,
    parameter_scales,
    *,
    objective,
    options=None,
    progress_every=100,
):
    """
    Minimize a supplied negative log-likelihood using Powell.

    Parameters
    ----------
    theta_start : array, shape (K,)
        Initial structural parameter vector for this optimization
        stage, expressed in the original model parameter units.

        In the augmented ATSM, K = 27.

    parameter_scales : array, shape (K,)
        Strictly positive scale factors for each parameter.

        Powell works with scaled coordinates z:

            theta = theta_start + D @ z

        where D = diag(parameter_scales).

        A unit change in z_i corresponds to a change of
        parameter_scales[i] in the structural coefficient theta_i.

        Scales improve numerical search behavior; they are
        NOT parameter bounds or mathematical restrictions.

    objective : callable
        Candidate negative log-likelihood function.

        Required interface:

            objective(theta, raise_on_invalid=True)

        The function must:
          - Accept theta in original structural parameter units.
          - Return one scalar negative log-likelihood.
          - Raise InvalidCandidateError or FloatingPointError
            for expected numerical candidate failures.

        For the augmented ATSM, supply the callable produced
        by make_augmented_negative_log_likelihood().

    options : dict or None
        Optional SciPy Powell settings overriding the defaults:

            maxiter = 200
            maxfev  = 10000
            xtol    = 1e-5
            ftol    = 1e-7
            disp    = False

        maxiter: maximum optimizer iterations.
        maxfev:  maximum objective-function evaluations.
        xtol:    relative parameter convergence tolerance.
        ftol:    relative objective convergence tolerance.

    progress_every : int
        Print progress after every specified number of
        tracked evaluations. Set to 0 to disable printing.

    Returns
    -------
    dict containing:
        optimizer_result   : raw scipy.optimize.OptimizeResult
        endpoint_theta     : final Powell endpoint, original units
        best_theta         : best finite candidate found, original units
        summary            : optimization and convergence diagnostics
        rejection_summary  : counts of numerical rejection reasons
        evaluation_history : record of all tracked evaluations
        parameter_scales   : scale factors used in optimization

    Notes
    -----
    The optimizer tracks the best finite likelihood, which
    can differ from Powell's final reported endpoint.

    It does not calculate Hessians, parameter standard errors,
    or statistical significance. Those belong to the separate
    post-estimation inference function.
    """

    # ========================================================
    # STEP 0 — VALIDATE AND PREPARE OPTIMIZATION INPUTS
    # ========================================================
    #
    # Convert initial parameters and scales to independent
    # floating-point arrays.
    #
    # theta_start is the starting candidate in original units.
    # scales determines the optimizer's numerical coordinates.

    theta_start = np.asarray(
        theta_start, dtype=float
    ).copy()

    scales = np.asarray(
        parameter_scales, dtype=float
    ).copy()

    # The optimizer is dimension-independent.
    #
    # K = 27 for the augmented ATSM.
    # K may equal 21 for the yields-only model.

    if theta_start.ndim != 1 or theta_start.size == 0:
        raise ValueError(
            "Expected a nonempty parameter vector."
        )

    n_parameters = theta_start.size

    # There must be exactly one scale factor per parameter.

    if scales.shape != (n_parameters,):
        raise ValueError(
            "Parameter scales have incorrect dimensions."
        )

    # The likelihood must be a callable function supplied
    # by the notebook, rather than a notebook-global variable.

    if not callable(objective):
        raise TypeError("objective must be callable.")

    # Reject invalid starting inputs BEFORE Powell runs.

    if not np.isfinite(theta_start).all():
        raise ValueError(
            "Starting parameters must be finite."
        )

    if not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError(
            "Parameter scales must be finite and positive."
        )

    # --------------------------------------------------------
    # 0.1 Construct Powell convergence settings.
    # --------------------------------------------------------
    #
    # Powell is a derivative-free optimization algorithm.
    # It searches along directions in parameter space.
    #
    # The current objective may be nonlinear, nonconvex,
    # and invalid in some regions of parameter space.
    #
    # Options affect the numerical search and termination,
    # not the underlying likelihood function.

    settings = {
        "maxiter": 200,
        "maxfev": 10000,
        "xtol": 1e-5,
        "ftol": 1e-7,
        "disp": False,
    }

    # User-supplied values override the defaults.
    # This allows different continuation-stage budgets.

    if options is not None:
        settings.update(options)

    # ========================================================
    # STEP 1 — INITIALIZE EVALUATION TRACKING
    # ========================================================
    #
    # Rejection counts:
    #   Number of candidate failures by error description.
    #
    # Evaluation history:
    #   Stores information from every tracked objective call.
    #
    # Best candidate:
    #   Retains the lowest FINITE negative log-likelihood
    #   encountered during this optimization stage.
    #
    # This protects against an invalid or inferior final
    # endpoint replacing a better candidate found earlier.

    rejection_counts = Counter()
    evaluation_history = []

    best_theta = None
    best_nll = np.inf

    start_time = perf_counter()

    # ========================================================
    # STEP 2 — DEFINE THE SCALED AND TRACKED OBJECTIVE
    # ========================================================
    #
    # Powell operates on numerical coordinates z.
    #
    # The original model coefficients are recovered through:
    #
    #   theta_i = theta_start_i + scales_i * z_i
    #
    # or, in matrix notation:
    #
    #   theta = theta_start + D z
    #
    # D is diagonal and contains the parameter scales.
    #
    # This is only a change of optimization coordinates.
    # The likelihood is always evaluated using theta,
    # not the scaled vector z.

    def tracked_objective(z):
        nonlocal best_theta, best_nll

        # Default rejection reason: empty for valid candidates.

        reason = ""
        theta = None

        try:
            # --------------------------------------------
            # 2.1 Convert scaled coordinates into theta.
            # --------------------------------------------
            #
            # Reject numerical overflow during the
            # transformation from z to original units.

            with np.errstate(
                over="raise",
                invalid="raise",
            ):
                theta = (
                    theta_start
                    + scales * np.asarray(z, dtype=float)
                )

            # --------------------------------------------
            # 2.2 Evaluate the supplied likelihood.
            # --------------------------------------------
            #
            # For the augmented ATSM, the objective handles:
            #
            #   - Restricted parameter unpacking
            #   - Physical and risk-neutral dynamics
            #   - Affine bond pricing
            #   - Three-yield latent inversion
            #   - Latent Gaussian transition density
            #   - Profiled measurement-error variances
            #   - Exact-inversion Jacobian
            #   - Total negative log-likelihood
            #
            # The optimizer does not reproduce that logic.
            # It merely requests an evaluation of theta.
            #
            # raise_on_invalid=True makes the likelihood
            # expose numerical rejection reasons for tracking.

            value = float(objective(
                theta,
                raise_on_invalid=True,
            ))

            # Explicitly reject any non-finite result.
            #
            # A mathematically or numerically invalid
            # likelihood must not be accepted as a candidate.

            if not np.isfinite(value):
                raise InvalidCandidateError(
                    "Objective returned a non-finite value."
                )

        except (
            InvalidCandidateError,
            FloatingPointError,
        ) as error:

            # --------------------------------------------
            # 2.3 Reject an invalid candidate.
            # --------------------------------------------
            #
            # Expected numerical failures do not terminate
            # optimization.
            #
            # Instead, register the error and return np.inf.
            # This makes the candidate unattractive to the
            # minimization algorithm.
            #
            # Unexpected programming errors remain visible.

            reason = (
                f"{type(error).__name__}: {error}"
            )

            rejection_counts[reason] += 1

            value = np.inf

        # --------------------------------------------
        # 2.4 Determine whether the candidate is valid.
        # --------------------------------------------
        #
        # Here, accepted means only:
        #
        #   the likelihood evaluation returned a finite NLL.
        #
        # It does NOT mean:
        #   - Powell has converged;
        #   - the candidate is a local optimum;
        #   - the Hessian is positive definite;
        #   - the structural parameters are significant.

        accepted = np.isfinite(value)

        # --------------------------------------------
        # 2.5 Update the best candidate.
        # --------------------------------------------
        #
        # Since the objective is a NEGATIVE log-likelihood,
        # a lower value indicates a better fit.
        #
        # Save the candidate whenever it improves the
        # best valid NLL observed in the current stage.

        if accepted and value < best_nll:
            best_nll = value
            best_theta = theta.copy()

        # --------------------------------------------
        # 2.6 Save evaluation-level diagnostics.
        # --------------------------------------------
        #
        # Each record contains:
        #   - Evaluation number
        #   - Numerical acceptance status
        #   - Candidate negative log-likelihood
        #   - Best negative log-likelihood so far
        #   - Reason for rejection, when applicable
        #   - Elapsed computational time

        evaluation_history.append({
            "evaluation": len(evaluation_history) + 1,
            "accepted": accepted,
            "negative_loglik": value,
            "best_negative_loglik": best_nll,
            "rejection_reason": reason,
            "elapsed_seconds": (
                perf_counter() - start_time
            ),
        })

        # --------------------------------------------
        # 2.7 Optionally report optimizer progress.
        # --------------------------------------------

        count = len(evaluation_history)

        if progress_every and count % progress_every == 0:
            print(
                f"Evaluations: {count} | "
                f"Rejected: {sum(rejection_counts.values())} | "
                f"Best NLL: {best_nll:.6f}"
            )

        # Powell receives a scalar objective value.
        # Invalid candidates are represented by infinity.

        return value

    # ========================================================
    # STEP 3 — VALIDATE THE INITIAL CANDIDATE
    # ========================================================
    #
    # At the start of each optimization stage:
    #
    #   z0 = 0
    #
    # Therefore:
    #
    #   theta(z0) = theta_start
    #
    # Evaluate the starting likelihood BEFORE invoking Powell.
    #
    # A numerically invalid starting candidate causes an
    # explicit error rather than an uncontrolled optimizer run.

    z0 = np.zeros(n_parameters)

    starting_nll = tracked_objective(z0)

    if not np.isfinite(starting_nll):
        raise ValueError(
            "The starting candidate is invalid: "
            + evaluation_history[-1]["rejection_reason"]
        )

    # ========================================================
    # STEP 4 — RUN SCIPY POWELL OPTIMIZATION
    # ========================================================
    #
    # scipy.optimize.minimize() now searches over z.
    #
    # For every trial z:
    #
    #   1. Convert z into the structural coefficients theta.
    #   2. Evaluate negative_log_likelihood(theta).
    #   3. Reject invalid candidates using np.inf.
    #   4. Track the best finite likelihood.
    #   5. Return the objective value to Powell.
    #
    # Powell adjusts z to reduce the negative log-likelihood.
    #
    # The optimizer does NOT calculate or use:
    #   - Analytic derivatives
    #   - Numerical gradients
    #   - Hessian matrices
    #   - Parameter standard errors

    result = minimize(
        tracked_objective,
        x0=z0,
        method="Powell",
        options=settings,
    )

    # ========================================================
    # STEP 5 — RECOVER THE FINAL OPTIMIZER ENDPOINT
    # ========================================================
    #
    # result.x contains the FINAL SCALED coordinates.
    #
    # Convert them back into original structural units:
    #
    #   theta_endpoint = theta_start + D result.x
    #
    # IMPORTANT:
    #
    # endpoint_theta is the endpoint reported by Powell.
    #
    # best_theta is the best finite candidate encountered
    # across all tracked evaluations.
    #
    # These do not necessarily have identical objective values.
    #
    # The surrounding notebook can retain the best candidate
    # across multiple Powell continuation stages.

    endpoint_theta = (
        theta_start + scales * result.x
    )

    # ========================================================
    # STEP 6 — ASSEMBLE ESTIMATION DIAGNOSTICS
    # ========================================================

    # --------------------------------------------
    # 6.1 Full evaluation history.
    # --------------------------------------------

    history = pd.DataFrame(evaluation_history)

    # --------------------------------------------
    # 6.2 Aggregate candidate rejection reasons.
    # --------------------------------------------
    #
    # Rejection reasons originate from:
    #   - Invalid scaled parameter transformations
    #   - Invalid likelihood values
    #   - Numerical failures inside the supplied objective
    #
    # For the augmented ATSM, examples include:
    #   - Pricing recursion overflow
    #   - Ill-conditioned latent yield inversion
    #   - Invalid profiled measurement variances
    #   - Non-finite Gaussian likelihood contributions

    rejection_summary = pd.DataFrame(
        [
            {"reason": reason, "count": count}
            for reason, count in rejection_counts.items()
        ],
        columns=["reason", "count"],
    ).sort_values(
        "count",
        ascending=False,
        ignore_index=True,
    )

    # --------------------------------------------
    # 6.3 Summarize optimization outcome.
    # --------------------------------------------
    #
    # result.success reflects SciPy's termination criteria.
    #
    # It does NOT establish:
    #   - The global ML optimum
    #   - A positive-definite observed information matrix
    #   - Statistical identification
    #
    # The initial objective evaluation performed in STEP 3
    # is tracked separately from SciPy's own evaluations.

    summary = {
        "optimizer_success": bool(result.success),

        "termination_message": str(result.message),

        "iterations": result.nit,

        "optimizer_evaluations": result.nfev,

        "tracked_evaluations": len(history),

        "accepted_evaluations": int(
            history["accepted"].sum()
        ),

        "rejected_evaluations": int(
            (~history["accepted"]).sum()
        ),

        "starting_negative_loglik": starting_nll,

        "endpoint_negative_loglik": float(result.fun),

        "best_negative_loglik": best_nll,

        "elapsed_seconds": (
            perf_counter() - start_time
        ),
    }

    # ========================================================
    # STEP 7 — RETURN ALL RESULTS TO THE NOTEBOOK
    # ========================================================
    #
    # The notebook receives the optimizer output as a dict.
    #
    # Subsequent notebook operations:
    #
    #   - Select the best candidate across stages
    #   - Unpack the structural estimates
    #   - Evaluate the Hessian at the selected estimate
    #   - Calculate covariance, standard errors and p-values
    #   - Export parameters and optimization diagnostics
    #
    # Keeping these downstream operations outside the
    # optimizer maintains separation of responsibilities.

    return {
        "optimizer_result": result,
        "endpoint_theta": endpoint_theta,
        "best_theta": best_theta,
        "summary": summary,
        "rejection_summary": rejection_summary,
        "evaluation_history": history,
        "parameter_scales": scales,
    }




# ============================================================
# ML STATISTICAL INFERENCE — OBSERVED INFORMATION
# ============================================================

class InferenceRejectedError(RuntimeError):
    """Hessian-based statistical inference is numerically unreliable."""
    pass


def compute_ml_inference(
    *,
    objective,
    theta_hat,
    parameter_scales,
    parameter_names,
    parameter_blocks,
    hessian_step=1e-3,
    max_hessian_condition=1e10,
):
    """Calculate observed-information ML inference after optimization."""

    theta_hat = np.asarray(theta_hat, dtype=float).copy()
    scales = np.asarray(parameter_scales, dtype=float).copy()

    if theta_hat.ndim != 1 or theta_hat.size == 0:
        raise ValueError("Invalid estimated parameter vector.")

    n_parameters = theta_hat.size

    if scales.shape != (n_parameters,):
        raise ValueError("Parameter scales have incorrect dimensions.")

    if not callable(objective):
        raise TypeError("objective must be callable.")

    if not np.isfinite(theta_hat).all():
        raise ValueError("Estimated parameters must be finite.")

    if not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError("Parameter scales must be finite and positive.")

    if (
        len(parameter_names) != n_parameters
        or len(parameter_blocks) != n_parameters
    ):
        raise ValueError("Parameter metadata dimensions do not match.")

    if not np.isfinite(hessian_step) or hessian_step <= 0:
        raise ValueError("Invalid Hessian step size.")

    if (
        not np.isfinite(max_hessian_condition)
        or max_hessian_condition <= 1
    ):
        raise ValueError("Invalid Hessian condition threshold.")

    # Initialize inference outputs.
    table = pd.DataFrame({
        "block": list(parameter_blocks),
        "parameter": list(parameter_names),
        "estimate": theta_hat,
    })

    for column in [
        "std_error",
        "z_statistic",
        "p_value",
        "ci_lower_95",
        "ci_upper_95",
    ]:
        table[column] = np.nan

    table["significant_5pct"] = pd.array(
        [pd.NA] * n_parameters, dtype="boolean"
    )

    H_scaled = np.full((n_parameters, n_parameters), np.nan)
    cov_theta = np.full((n_parameters, n_parameters), np.nan)
    eigenvalues = np.full(n_parameters, np.nan)
    condition_number = np.nan

    inference_status = "rejected"
    inference_failure_reason = ""

    # Differentiate in scaled coordinates centered on theta_hat.
    def inference_objective(z):
        with np.errstate(over="raise", invalid="raise"):
            theta = theta_hat + scales * np.asarray(z, dtype=float)

        value = float(objective(
            theta,
            raise_on_invalid=True,
        ))

        if not np.isfinite(value):
            raise InferenceRejectedError(
                "Non-finite likelihood during differentiation."
            )

        return value

    try:
        H_scaled = approx_hess(
            np.zeros(n_parameters),
            inference_objective,
            epsilon=hessian_step,
        )

        if not np.isfinite(H_scaled).all():
            raise InferenceRejectedError(
                "The Hessian contains non-finite values."
            )

        H_scaled = 0.5 * (H_scaled + H_scaled.T)

        eigenvalues = np.linalg.eigvalsh(H_scaled)
        condition_number = np.linalg.cond(H_scaled)

        if np.min(eigenvalues) <= 0:
            raise InferenceRejectedError(
                "Observed information is not positive definite."
            )

        if (
            not np.isfinite(condition_number)
            or condition_number > max_hessian_condition
        ):
            raise InferenceRejectedError(
                "Observed information is poorly conditioned."
            )

        # Covariance matrix in scaled coordinates.
        cov_scaled = np.linalg.solve(
            H_scaled,
            np.eye(n_parameters),
        )

        # Covariance matrix in original parameter units.
        cov_theta = (
            scales[:, None]
            * cov_scaled
            * scales[None, :]
        )

        cov_theta = 0.5 * (cov_theta + cov_theta.T)

        variances = np.diag(cov_theta)

        if (
            not np.isfinite(variances).all()
            or np.any(variances <= 0)
        ):
            raise InferenceRejectedError(
                "Invalid parameter variance estimates."
            )

        standard_errors = np.sqrt(variances)

        z_statistics = theta_hat / standard_errors
        p_values = 2 * norm.sf(np.abs(z_statistics))

        critical_value = norm.ppf(0.975)

        ci_lower = theta_hat - critical_value * standard_errors
        ci_upper = theta_hat + critical_value * standard_errors

        for name, values in [
            ("Standard errors", standard_errors),
            ("Wald statistics", z_statistics),
            ("P-values", p_values),
            ("Confidence intervals", np.column_stack(
                [ci_lower, ci_upper]
            )),
        ]:
            require_finite(name, values)

        table["std_error"] = standard_errors
        table["z_statistic"] = z_statistics
        table["p_value"] = p_values
        table["ci_lower_95"] = ci_lower
        table["ci_upper_95"] = ci_upper
        table["significant_5pct"] = pd.array(
            p_values < 0.05, dtype="boolean"
        )

        inference_status = "valid"

    except (
        InferenceRejectedError,
        InvalidCandidateError,
        FloatingPointError,
        np.linalg.LinAlgError,
    ) as error:
        inference_status = "rejected"
        inference_failure_reason = (
            f"{type(error).__name__}: {error}"
        )

    return {
        "table": table,
        "status": inference_status,
        "failure_reason": inference_failure_reason,
        "H_scaled": H_scaled,
        "cov_theta": cov_theta,
        "eigenvalues": eigenvalues,
        "condition_number": condition_number,
        "hessian_step": hessian_step,
        "parameter_scales": scales,
    }



# ============================================================
# ML FIRST-ORDER CONDITION — GRADIENT DIAGNOSTIC
# ============================================================

def compute_ml_gradient(
    *,
    objective,
    theta_hat,
    parameter_scales,
    epsilon=1e-3,
):
    """Evaluate the numerical NLL gradient in scaled coordinates."""

    theta_hat = np.asarray(theta_hat, dtype=float)
    scales = np.asarray(parameter_scales, dtype=float)

    if theta_hat.ndim != 1 or scales.shape != theta_hat.shape:
        raise ValueError("Incompatible parameter dimensions.")

    if not np.isfinite(theta_hat).all():
        raise ValueError("Estimated parameters must be finite.")

    if not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError("Parameter scales must be positive and finite.")

    if not callable(objective):
        raise TypeError("objective must be callable.")

    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive.")

    def scaled_nll(z):
        with np.errstate(over="raise", invalid="raise"):
            theta = theta_hat + scales * np.asarray(z, dtype=float)

        value = float(objective(theta, raise_on_invalid=True))

        if not np.isfinite(value):
            raise InvalidCandidateError("Non-finite likelihood.")

        return value

    gradient = np.full(theta_hat.size, np.nan)
    status = "unavailable"
    failure_reason = ""

    try:
        gradient = approx_fprime(
            np.zeros(theta_hat.size),
            scaled_nll,
            epsilon=epsilon,
            centered=True,
        )

        require_finite("Scaled NLL gradient", gradient)
        status = "valid"

    except (
        InvalidCandidateError,
        FloatingPointError,
        np.linalg.LinAlgError,
    ) as error:
        failure_reason = f"{type(error).__name__}: {error}"

    gradient_inf_norm = (
        float(np.max(np.abs(gradient)))
        if status == "valid"
        else np.nan
    )

    return {
        "gradient_scaled": gradient,
        "gradient_inf_norm": gradient_inf_norm,
        "status": status,
        "failure_reason": failure_reason,
        "epsilon": epsilon,
    }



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