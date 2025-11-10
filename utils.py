"""Utility functions for the turbojet cycle solver.

This module contains a handful of helper functions for gas
properties, isentropic relations and unit conversions.  Breaking
common code into this module keeps the core solver easier to read.
"""

from typing import Tuple
import math

def stagnation_temperature(T: float, M: float, gamma: float) -> float:
    """Return the stagnation (total) temperature Tt given static T and Mach.

    Parameters
    ----------
    T : float
        Static temperature [K].
    M : float
        Mach number.
    gamma : float
        Ratio of specific heats (usually 1.4 for air).

    Returns
    -------
    float
        Stagnation temperature [K].
    """
    return T * (1.0 + 0.5 * (gamma - 1.0) * M * M)


def stagnation_pressure_ratio(M: float, gamma: float) -> float:
    """Return the ideal stagnation pressure ratio Pt/P for a given Mach.

    For an isentropic flow, the ratio of total (stagnation) pressure to
    static pressure is a function of Mach number and gamma:

    .. math::

       \frac{P_t}{P} = \left(1 + \frac{\gamma-1}{2} M^2\right)^{\gamma/(\gamma-1)}

    Parameters
    ----------
    M : float
        Mach number.
    gamma : float
        Ratio of specific heats.

    Returns
    -------
    float
        Pressure ratio P_t/P.
    """
    return (1.0 + 0.5 * (gamma - 1.0) * M * M) ** (gamma / (gamma - 1.0))


def diffuser_pressure(P0: float, M: float, eta_d: float, gamma: float) -> float:
    """Approximate diffuser stagnation pressure.

    This function uses a simple efficiency definition to estimate the
    actual stagnation pressure at the diffuser exit.  The ideal
    stagnation pressure recovery for an isentropic deceleration from
    Mach M is given by :func:`stagnation_pressure_ratio`.  The diffuser
    efficiency multiplies the pressure rise above ambient:

    .. math::

       P_{t,2} = P_0 + \eta_d\,\bigl(P_{t,2,s} - P_0\bigr),

    where ``P_{t,2,s} = P_0 * stagnation_pressure_ratio(M, gamma)``.

    Parameters
    ----------
    P0 : float
        Ambient static pressure [Pa].
    M : float
        Free stream Mach number.
    eta_d : float
        Diffuser (intake) pressure recovery efficiency.
    gamma : float
        Ratio of specific heats.

    Returns
    -------
    float
        Diffuser exit stagnation pressure [Pa].
    """
    pt2s = P0 * stagnation_pressure_ratio(M, gamma)
    return P0 + eta_d * (pt2s - P0)


def compressor_exit_temp(Tt_in: float, pi_c: float, eta_c: float, gamma: float) -> float:
    """Compute the total temperature after an adiabatic compressor.

    The ideal (isentropic) exit temperature ratio is

    .. math::

       \tau_{c,s} = \pi_c^{(\gamma-1)/\gamma},

    and the actual temperature rise is scaled by the compressor
    isentropic efficiency :math:`\eta_c`:

    .. math::

       T_{t,out} = T_{t,in}\,\left[1 + \frac{\tau_{c,s}-1}{\eta_c}\right].

    Parameters
    ----------
    Tt_in : float
        Inlet total temperature [K].
    pi_c : float
        Compressor pressure ratio (:math:`P_{t,out}/P_{t,in}`).
    eta_c : float
        Isentropic efficiency (0 < eta_c <= 1).
    gamma : float
        Specific heat ratio.

    Returns
    -------
    float
        Exit total temperature [K].
    """
    tau_s = pi_c ** ((gamma - 1.0) / gamma)
    return Tt_in * (1.0 + (tau_s - 1.0) / eta_c)


def compressor_exit_pressure(Pt_in: float, Tt_in: float, Tt_out: float, gamma: float) -> float:
    """Compute the compressor exit total pressure for an adiabatic compressor.

    For an isentropic compressor, the pressure ratio is related to the
    temperature ratio by :math:`\pi_c = (T_{t,out,s}/T_{t,in})^{\gamma/(\gamma-1)}`.
    In this simplified model we assume that the pressure ratio is
    unaffected by efficiency because the power requirement is tied to
    the temperature rise.  Therefore, the exit pressure is simply
    ``Pt_in * pi_c``.  This helper is included for completeness and
    symmetry but is not used in the core solver since the pressure
    ratio is supplied directly.

    Parameters
    ----------
    Pt_in : float
        Inlet total pressure [Pa].
    Tt_in : float
        Inlet total temperature [K].
    Tt_out : float
        Outlet total temperature [K].
    gamma : float
        Specific heat ratio.

    Returns
    -------
    float
        Exit total pressure [Pa].
    """
    # Ideal temperature ratio corresponding to Pt_out/Pt_in
    tau_s = (Tt_out / Tt_in) ** (gamma / (gamma - 1.0))
    return Pt_in * tau_s


def turbine_exit_temps(
    Tt_in: float,
    W_req: float,
    mdot_total: float,
    cp: float,
    eta_t: float,
) -> Tuple[float, float]:
    """Solve the turbine exit temperatures for a required shaft power.

    Given a turbine inlet total temperature ``Tt_in`` and a shaft power
    requirement ``W_req`` (in Watts), this function computes the
    actual exit total temperature ``Tt_out`` and the corresponding
    isentropic exit total temperature ``Tt_out_s``.  The power per
    unit mass extracted by the turbine is

    .. math::

       w_{\text{req}} = \frac{W_{\text{req}}}{\dot m_{\text{total}}},

    and the actual temperature drop is

    .. math::

       \Delta T_{\text{act}} = \frac{w_{\text{req}}}{c_p}.

    The isentropic efficiency relation for the turbine is

    .. math::

       \eta_t = \frac{Tt_{in} - Tt_{out}}{Tt_{in} - Tt_{out,s}},

    which can be rearranged to

    .. math::

       Tt_{out,s} = Tt_{in} - \frac{Tt_{in} - Tt_{out}}{\eta_t}.

    Parameters
    ----------
    Tt_in : float
        Turbine inlet total temperature [K].
    W_req : float
        Required power [W].
    mdot_total : float
        Total mass flow through the turbine [kg/s].
    cp : float
        Specific heat at constant pressure [J/(kg·K)].
    eta_t : float
        Isentropic efficiency of the turbine.

    Returns
    -------
    Tuple[float, float]
        A pair ``(Tt_out, Tt_out_s)`` consisting of the actual
        exit total temperature and the corresponding isentropic
        exit temperature.
    """
    # Temperature drop needed to supply the required power per unit mass
    deltaT_act = W_req / (mdot_total * cp)
    Tt_out = Tt_in - deltaT_act
    # Guard against negative or zero temperatures
    if Tt_out <= 0:
        Tt_out = 1e-3
    # Isentropic exit temperature from efficiency relation
    if eta_t <= 0.0:
        raise ValueError("Turbine efficiency must be positive")
    Tt_out_s = Tt_in - (Tt_in - Tt_out) / eta_t
    return Tt_out, Tt_out_s


def nozzle_exit(
    Tt_in: float,
    Pt_in: float,
    P_amb: float,
    gamma: float,
    R: float,
    eta_n: float,
) -> Tuple[float, float, float, bool]:
    """Compute the exit Mach number, velocity and static temperature of a nozzle.

    This helper calculates the ideal exit state for a converging nozzle
    and then applies the nozzle efficiency as a reduction on velocity.

    Parameters
    ----------
    Tt_in : float
        Inlet total temperature [K].
    Pt_in : float
        Inlet total pressure [Pa].
    P_amb : float
        Ambient static pressure [Pa].
    gamma : float
        Specific heat ratio.
    R : float
        Specific gas constant [J/(kg·K)].
    eta_n : float
        Nozzle (propelling nozzle) isentropic efficiency.

    Returns
    -------
    Tuple[float, float, float, bool]
        A tuple ``(M_exit, V_exit, T_exit, choked)`` containing the
        ideal exit Mach number, exit velocity [m/s], static
        temperature [K] and a boolean indicating whether the nozzle is
        choked.  The exit velocity already accounts for the nozzle
        efficiency.
    """
    # Critical pressure ratio for choked flow
    pressure_ratio_crit = (2.0 / (gamma + 1.0)) ** (gamma / (gamma - 1.0))
    P_crit = Pt_in * pressure_ratio_crit
    # Decide if nozzle is choked or unchoked
    choked = P_amb <= P_crit
    if choked:
        # Exit Mach number is 1 for a choked convergent nozzle
        M_e = 1.0
        T_e = Tt_in * (2.0 / (gamma + 1.0))
        # Ideal exit velocity
        V_ideal = M_e * math.sqrt(gamma * R * T_e)
        V_e = math.sqrt(max(eta_n, 0.0)) * V_ideal
        return M_e, V_e, T_e, True
    else:
        # Solve for exit Mach from isentropic relation Pt/P
        pressure_ratio = Pt_in / P_amb
        # The exponent (gamma-1)/gamma
        exponent = (gamma - 1.0) / gamma
        # Compute M_e from Pt/P = (1 + (gamma-1)/2 M^2)^{gamma/(gamma-1)}
        # Rearranged: (Pt/P)^{exponent} = 1 + (gamma-1)/2 M^2
        term = pressure_ratio ** exponent - 1.0
        if term < 0:
            term = 0.0
        M_e = math.sqrt(2.0 * term / (gamma - 1.0))
        # Static exit temperature
        T_e = Tt_in / (1.0 + 0.5 * (gamma - 1.0) * M_e * M_e)
        V_ideal = M_e * math.sqrt(gamma * R * T_e)
        V_e = math.sqrt(max(eta_n, 0.0)) * V_ideal
        return M_e, V_e, T_e, False
