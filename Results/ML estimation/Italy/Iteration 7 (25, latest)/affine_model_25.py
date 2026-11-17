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
    *,
    objective,
    options=None,
    progress_every=1000,
):
    """
    Minimize the Ang-Piazzesi negative log-likelihood using Powell.

    Powell operates directly on the structural parameters theta.
    Its built-in stopping criteria determine optimizer convergence.

    Parameters
    ----------
    theta_start : array, shape (K,)
        Initial structural parameter vector (K=25 for the ATSM).

    objective : callable
        Negative log-likelihood accepting:
            objective(theta, raise_on_invalid=True)

    options : dict, optional
        SciPy Powell optimization settings.

    progress_every : int
        Number of evaluations between progress reports.
        Set to 0 to disable reporting.

    Returns
    -------
    dict
        optimizer_result   : SciPy OptimizeResult
        endpoint_theta     : Final Powell parameter vector
        best_theta         : Best finite parameter vector
        summary            : Optimizer convergence summary
        rejection_summary  : Rejection reasons and counts
        evaluation_history : Tracked likelihood evaluations
    """

    # ========================================================
    # STEP 1 — PREPARE OPTIMIZATION INPUTS
    # ========================================================

    theta_start = np.asarray(
        theta_start, dtype=float
    ).copy()

    if theta_start.ndim != 1 or theta_start.size == 0:
        raise ValueError("Expected a nonempty parameter vector.")

    if not np.isfinite(theta_start).all():
        raise ValueError("Initial parameters must be finite.")

    if not callable(objective):
        raise TypeError("objective must be callable.")

    # Powell controls optimization and termination.
    settings = {
        "maxiter": 2000,
        "maxfev": 200000,
        "xtol": 1e-5,
        "ftol": 1e-8,
        "disp": False,
    }

    if options is not None:
        settings.update(options)

    # ========================================================
    # STEP 2 — INITIALIZE OPTIMIZATION TRACKING
    # ========================================================

    rejection_counts = Counter()
    evaluation_history = []

    best_theta = None
    best_nll = np.inf

    start_time = perf_counter()

    # ========================================================
    # STEP 3 — DEFINE THE TRACKED NEGATIVE LIKELIHOOD
    # ========================================================
    #
    # Powell supplies theta directly in original model units.
    #
    # The AP objective evaluates the likelihood and raises
    # recognized numerical errors for invalid candidates.
    #
    # Rejected candidates receive an infinite NLL.
    # ========================================================

    def tracked_objective(theta):
        nonlocal best_theta, best_nll

        theta = np.asarray(theta, dtype=float)

        reason = ""

        try:
            value = float(
                objective(theta, raise_on_invalid=True)
            )

            if not np.isfinite(value):
                raise InvalidCandidateError(
                    "Objective returned a non-finite value."
                )

        except (InvalidCandidateError, FloatingPointError) as error:

            reason = f"{type(error).__name__}: {error}"
            rejection_counts[reason] += 1

            value = np.inf

        # A candidate is accepted if its NLL is finite.
        accepted = np.isfinite(value)

        # Preserve the best finite candidate encountered.
        if accepted and value < best_nll:
            best_nll = value
            best_theta = theta.copy()

        # Record the current likelihood evaluation.
        evaluation_history.append({
            "evaluation": len(evaluation_history) + 1,
            "accepted": bool(accepted),
            "negative_loglik": value,
            "best_negative_loglik": best_nll,
            "rejection_reason": reason,
            "elapsed_seconds": perf_counter() - start_time,
        })

        # Optional progress report.
        count = len(evaluation_history)

        if progress_every and count % progress_every == 0:
            print(
                f"Evaluations: {count:,} | "
                f"Rejected: {sum(rejection_counts.values()):,} | "
                f"Best NLL: {best_nll:.6f}"
            )

        return value

    # ========================================================
    # STEP 4 — VALIDATE THE INITIAL LIKELIHOOD
    # ========================================================

    starting_nll = tracked_objective(theta_start)

    if not np.isfinite(starting_nll):
        raise ValueError(
            "Initial parameter vector produces an invalid "
            "negative log-likelihood: "
            + evaluation_history[-1]["rejection_reason"]
        )

    # ========================================================
    # STEP 5 — RUN POWELL MAXIMUM-LIKELIHOOD OPTIMIZATION
    # ========================================================
    #
    # Powell minimizes the AP negative log-likelihood.
    #
    # No parameter scaling.
    # No gradient calculations.
    # No Hessian calculations.
    # No additional convergence criteria.
    #
    # result.success reports SciPy's convergence outcome.
    # ========================================================

    result = minimize(
        fun=tracked_objective,
        x0=theta_start,
        method="Powell",
        options=settings,
    )

    # ========================================================
    # STEP 6 — SUMMARIZE REJECTED CANDIDATES
    # ========================================================

    history = pd.DataFrame(evaluation_history)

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

    # ========================================================
    # STEP 7 — SUMMARIZE OPTIMIZATION RESULTS
    # ========================================================

    elapsed_seconds = perf_counter() - start_time

    accepted_count = int(history["accepted"].sum())
    rejected_count = len(history) - accepted_count

    summary = {
        "optimizer_success": bool(result.success),
        "termination_message": str(result.message),
        "iterations": int(result.nit),
        "optimizer_evaluations": int(result.nfev),
        "tracked_evaluations": len(history),
        "accepted_evaluations": accepted_count,
        "rejected_evaluations": rejected_count,
        "starting_negative_loglik": float(starting_nll),
        "endpoint_negative_loglik": float(result.fun),
        "best_negative_loglik": float(best_nll),
        "elapsed_seconds": elapsed_seconds,
    }

    # Display the optimizer's final summary.
    print("\n" + "=" * 55)
    print("POWELL MAXIMUM-LIKELIHOOD OPTIMIZATION")
    print("=" * 55)

    print(f"Converged:          {result.success}")
    print(f"Termination:        {result.message}")
    print(f"Iterations:         {result.nit:,}")
    print(f"Evaluations:        {result.nfev:,}")
    print(f"Accepted:           {accepted_count:,}")
    print(f"Rejected:           {rejected_count:,}")
    print(f"Starting NLL:       {starting_nll:.6f}")
    print(f"Final NLL:          {result.fun:.6f}")
    print(f"Best NLL:           {best_nll:.6f}")
    print(f"Elapsed time:       {elapsed_seconds / 60:.2f} min")

    print("\nREJECTION SUMMARY")
    if rejection_summary.empty:
        print("No rejected candidates.")
    else:
        print(rejection_summary.to_string(index=False))

    # ========================================================
    # STEP 8 — RETURN OPTIMIZATION RESULTS
    # ========================================================
    #
    # Statistical inference is handled separately using
    # Statsmodels approx_hess().
    # ========================================================

    return {
        "optimizer_result": result,
        "endpoint_theta": result.x.copy(),
        "best_theta": best_theta,
        "summary": summary,
        "rejection_summary": rejection_summary,
        "evaluation_history": history,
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