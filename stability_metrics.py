"""Low‑order proxy functions to assess engine stability margins.

These functions are intentionally simple and are meant only to
illustrate how one might include surge, rotordynamic and
thermoacoustic checks in an automated design study.  They do not
replace detailed component maps or structural dynamics models.
"""

import math
from typing import Dict

def surge_margin(
    pi_total: float,
    mdot_air: float,
    T_amb: float,
    P_amb: float,
    pi_baseline: float = 3.35 * 4.65,
    mdot_baseline: float = 186.0,
) -> float:
    """Compute a notional surge margin for the overall compressor.

    This proxy assumes the surge line lies a fixed fraction above the
    operating line defined by the current total pressure ratio.  The
    margin is reduced when either the pressure ratio or corrected mass
    flow exceed their baseline values.  The returned value is a
    fraction; positive margins indicate stable operation while
    negative values signal a likely surge.

    Parameters
    ----------
    pi_total : float
        Total compressor pressure ratio (:math:`\pi_{c,LP}\,\pi_{c,HP}`).
    mdot_air : float
        Air mass flow rate [kg/s].
    T_amb : float
        Ambient static temperature [K].
    P_amb : float
        Ambient static pressure [Pa].
    pi_baseline : float, optional
        Baseline pressure ratio used for scaling the margin.
    mdot_baseline : float, optional
        Baseline mass flow rate used for scaling the margin.

    Returns
    -------
    float
        Dimensionless surge margin.  A nominal target is 0.15 (15%).
    """
    # Corrected mass flow (proportional to mdot * sqrt(T)/P)
    m_corr = mdot_air * math.sqrt(T_amb) / P_amb
    m_corr_base = mdot_baseline * math.sqrt(288.16) / 101325.0
    # Start from a nominal surge margin of 15%
    margin = 0.15
    # Penalise if pressure ratio increases above baseline
    if pi_total > pi_baseline:
        margin -= 0.02 * ((pi_total - pi_baseline) / pi_baseline)
    # Penalise if corrected mass flow increases above baseline
    if m_corr > m_corr_base:
        margin -= 0.02 * ((m_corr - m_corr_base) / m_corr_base)
    return margin


def rotordynamic_margins(
    W_HPC: float,
    W_LPC: float,
    W_HPC_baseline: float,
    W_LPC_baseline: float,
    zeta_min: float = 0.03,
    cs_margin_min: float = 0.15,
) -> Dict[str, float]:
    """Return simple rotor dynamic margins for the HP and LP spools.

    This proxy treats spool power as proportional to rotational speed.
    A larger required power implies a higher operating speed and thus
    reduces the separation from the first critical speed.  The
    baseline powers are used to calibrate the constant of
    proportionality such that the baseline margin equals
    ``cs_margin_min``.  Damping ratios are held constant at
    ``zeta_min`` for this low‑order model.

    Parameters
    ----------
    W_HPC : float
        Power required by the high pressure compressor [W].
    W_LPC : float
        Power required by the low pressure compressor [W].
    W_HPC_baseline : float
        Baseline high pressure compressor power [W].
    W_LPC_baseline : float
        Baseline low pressure compressor power [W].
    zeta_min : float, optional
        Minimum structural damping ratio assumed for both spools.
    cs_margin_min : float, optional
        Critical speed margin at the baseline condition.

    Returns
    -------
    Dict[str, float]
        A dictionary with fields ``HP_CS_margin``, ``LP_CS_margin``,
        ``HP_zeta`` and ``LP_zeta``.
    """
    # Compute relative increase in required power
    rel_HPC = (W_HPC - W_HPC_baseline) / max(W_HPC_baseline, 1e-6)
    rel_LPC = (W_LPC - W_LPC_baseline) / max(W_LPC_baseline, 1e-6)
    # Assume margin degrades linearly with relative power increase
    hp_margin = cs_margin_min - 0.5 * rel_HPC
    lp_margin = cs_margin_min - 0.5 * rel_LPC
    # Do not allow margins to exceed baseline; bound lower limit
    hp_margin = max(hp_margin, -1.0)
    lp_margin = max(lp_margin, -1.0)
    return {
        "HP_CS_margin": hp_margin,
        "LP_CS_margin": lp_margin,
        "HP_zeta": zeta_min,
        "LP_zeta": zeta_min,
    }


def thermoacoustic_gain(
    mdot_air: float,
    mdot_f: float,
    Tt4: float,
    L_eff: float = 1.0,
    gamma: float = 1.4,
    R: float = 287.0,
    n_coef: float = 0.05,
    tau: float = 2.0e-3,
) -> float:
    """Estimate a crude thermoacoustic gain for the combustor.

    The gain is proportional to a feedback coefficient ``n_coef`` and
    ignores detailed acoustics.  Higher inlet temperatures or large
    fuel fractions increase the gain.  When the gain exceeds unity
    the combustor is considered unstable.

    Parameters
    ----------
    mdot_air : float
        Air mass flow rate [kg/s].
    mdot_f : float
        Fuel mass flow rate [kg/s].
    Tt4 : float
        Turbine inlet total temperature [K].
    L_eff : float, optional
        Effective combustor length [m].
    gamma : float, optional
        Specific heat ratio.
    R : float, optional
        Specific gas constant [J/(kg·K)].
    n_coef : float, optional
        Proportional gain factor (proxy for Rayleigh index).
    tau : float, optional
        Time delay in the n–τ model [s].  Not used in this simple proxy.

    Returns
    -------
    float
        Dimensionless gain.  Values greater than one are considered
        unstable.
    """
    # Simple relation: gain proportional to fuel–air ratio and inversely
    # proportional to acoustic travel time.  Use a canonical sound speed
    # based on inlet temperature.
    a = math.sqrt(gamma * R * Tt4)
    # Avoid division by zero
    if a <= 0.0:
        a = 1e-3
    tau_acoustic = L_eff / a
    f_ar = mdot_f / max(mdot_air, 1e-6)
    gain = n_coef * f_ar * (1.0 / tau_acoustic)
    return gain


def check_stability(
    pi_total: float,
    mdot_air: float,
    T_amb: float,
    P_amb: float,
    W_HPC: float,
    W_LPC: float,
    mdot_f: float,
    Tt4: float,
    W_HPC_baseline: float,
    W_LPC_baseline: float,
) -> Dict[str, float]:
    """Aggregate stability metrics into a single dictionary.

    This wrapper calls the individual proxy functions for surge
    margin, rotordynamics and thermoacoustics.  It also computes a
    boolean flag ``stable`` indicating whether all metrics meet
    minimum thresholds.  See the individual functions for details on
    parameter definitions.

    Parameters
    ----------
    pi_total : float
        Total compressor pressure ratio.
    mdot_air : float
        Air mass flow rate [kg/s].
    T_amb : float
        Ambient static temperature [K].
    P_amb : float
        Ambient static pressure [Pa].
    W_HPC : float
        Power required by HP compressor [W].
    W_LPC : float
        Power required by LP compressor [W].
    mdot_f : float
        Fuel mass flow rate [kg/s].
    Tt4 : float
        Turbine inlet temperature [K].
    W_HPC_baseline : float
        Baseline HP compressor power [W].
    W_LPC_baseline : float
        Baseline LP compressor power [W].

    Returns
    -------
    Dict[str, float]
        A dictionary containing ``surge_margin``, ``HP_CS_margin``,
        ``LP_CS_margin``, ``HP_zeta``, ``LP_zeta``, ``thermo_gain`` and
        ``stable`` (1.0 for stable, 0.0 for unstable).
    """
    sm = surge_margin(pi_total, mdot_air, T_amb, P_amb)
    rot = rotordynamic_margins(W_HPC, W_LPC, W_HPC_baseline, W_LPC_baseline)
    tg = thermoacoustic_gain(mdot_air, mdot_f, Tt4)
    stable = 1.0
    # Determine stability based on simple thresholds
    if sm < 0.12:
        stable = 0.0
    if rot["HP_CS_margin"] < 0.15 or rot["LP_CS_margin"] < 0.15:
        stable = 0.0
    if tg >= 1.0:
        stable = 0.0
    return {
        "surge_margin": sm,
        **rot,
        "thermo_gain": tg,
        "stable": stable,
    }




