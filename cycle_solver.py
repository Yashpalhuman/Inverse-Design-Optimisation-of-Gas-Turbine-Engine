"""Two‑spool turbojet cycle solver.

This module implements a parametric cycle solver for a two‑spool
turbojet engine using the thermodynamic relationships outlined in
Dr. Chetan S. Mistry's Advanced Gas Turbine Theory lectures.  The
solver computes the state of each major station (intake, LP
compressor, HP compressor, combustor, HP turbine, LP turbine,
nozzle) and derives key performance metrics such as thrust, thrust
specific fuel consumption (TSFC) and various efficiencies.  A set of
simple stability checks are also provided to flag designs that are
likely to be aerodynamically or mechanically unstable.

The core entry point is :func:`run_cycle`, which accepts dictionaries
describing the design variables, fixed component properties and
operating conditions.  It returns a dictionary summarising the
performance and state information as well as a feasibility flag.

Notes
-----

- The solver assumes constant specific heats (``cp`` and ``gamma``) to
  simplify the thermodynamic relations.  While this approximation is
  crude at high temperatures, it is consistent with the lecture
  example and adequate for preliminary design studies.
- The compressor and turbine efficiency definitions follow the
  isentropic conventions used in the lectures.  For turbines the
  actual temperature drop is computed from the required shaft power
  and then the isentropic temperature drop is inferred from the
  efficiency definition.
- The nozzle model performs a critical pressure check to determine
  whether the nozzle is choked.  The exit velocity is reduced by the
  square root of the nozzle efficiency to account for losses.
- Pressure thrust is computed using the mass flow continuity relation
  to estimate the exit area.  This term is necessary when the exit
  static pressure differs from ambient, which occurs for choked
  nozzles.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

from . import utils
from . import stability_metrics

# -----------------------------------------------------------------------------
# Baseline constants for stability proxies
#
# We compute the baseline high‑pressure and low‑pressure compressor powers
# using the example values from the lecture (LP PR = 3.35, HP PR = 4.65,
# mdot_air = 186 kg/s, etc.).  These values calibrate the simple stability
# proxies in :mod:`stability_metrics`.  Users may override these by
# supplying different values when calling :func:`run_cycle`.

def _compute_baseline_powers(
    mdot_air: float,
    pi_c_lp: float,
    pi_c_hp: float,
    eta_c: float,
    gamma: float,
    cp: float,
    T_amb: float,
    M: float,
    eta_intake: float,
) -> Dict[str, float]:
    """Compute baseline compressor powers for the given example settings."""
    # Inlet stagnation temperature and pressure at baseline (M may be zero)
    Tt2 = utils.stagnation_temperature(T_amb, M, gamma)
    # In the baseline example the diffuser pressure recovery is not used for
    # temperature, so Tt2 remains equal to the stagnation temperature.
    Tt3 = utils.compressor_exit_temp(Tt2, pi_c_lp, eta_c, gamma)
    Tt4c = utils.compressor_exit_temp(Tt3, pi_c_hp, eta_c, gamma)
    W_LPC = mdot_air * cp * (Tt3 - Tt2)
    W_HPC = mdot_air * cp * (Tt4c - Tt3)
    return {"W_HPC_baseline": W_HPC, "W_LPC_baseline": W_LPC}


# Default baseline values taken directly from the lecture slides.  These
# constants are used if no baseline power dictionary is passed to
# :func:`run_cycle`.
_BASELINE_DEFAULTS = {
    "mdot_air": 186.0,
    "pi_c_lp": 3.35,
    "pi_c_hp": 4.65,
    "eta_c": 0.88,
    "gamma": 1.4,
    "cp": 1005.0,
    "T_amb": 288.16,
    "M": 0.0,
    "eta_intake": 0.9,
}
_baseline_powers = _compute_baseline_powers(**_BASELINE_DEFAULTS)


def run_cycle(
    design: Dict[str, float],
    fixed: Dict[str, float],
    flight: Dict[str, float],
    baseline_powers: Optional[Dict[str, float]] = None,
    compute_stability: bool = True,
) -> Dict[str, object]:
    """Evaluate the two‑spool turbojet cycle for a given design.

    Parameters
    ----------
    design : Dict[str, float]
        Dictionary of design variables.  The following keys are
        expected:

        - ``mdot_air`` : Air mass flow rate [kg/s].
        - ``pi_c_lp`` : Low pressure compressor pressure ratio.
        - ``pi_c_hp`` : High pressure compressor pressure ratio.
        - ``Tt4`` : Turbine inlet total temperature [K].
        - ``lam1`` : Fraction of HP turbine power delivered to the HP spool
          (0 < lam1 <= 1).  Defaults to 0.8 if absent.
        - ``lam2`` : Fraction of LP turbine power delivered to the LP spool
          (0 < lam2 <= 1).  Defaults to 0.8 if absent.
        - ``ab_on`` : Boolean flag indicating whether the afterburner is
          operative.  Currently unused but included for future extension.
        - ``Tt7`` : Afterburner exit total temperature [K].  Currently
          unused.

    fixed : Dict[str, float]
        Dictionary of fixed component properties and losses.  Keys
        include ``eta_intake``, ``eta_c``, ``eta_t``, ``comb_eta``,
        ``comb_dp_frac``, ``ab_dp_frac``, ``eta_noz``, ``LHV``,
        ``gamma``, ``cp`` and ``R``.

    flight : Dict[str, float]
        Operating conditions.  Keys ``T_amb`` (static temperature [K]),
        ``P_amb`` (static pressure [Pa]) and ``Mach`` are used.

    baseline_powers : Optional[Dict[str, float]]
        Pre‑computed baseline compressor powers for stability proxies.
        If ``None`` then the module level defaults are used.

    compute_stability : bool, optional
        If ``True`` (default) the function will call the stability
        proxies and include their results in the returned ``states``
        dictionary.  If ``False`` the stability proxies are skipped.

    Returns
    -------
    Dict[str, object]
        A dictionary with three top‑level keys:

        ``performance``
            A sub‑dictionary containing thrust [N], TSFC [kg/(N·s)],
            specific thrust [N/(kg/s)] and efficiencies ``eta_p``,
            ``eta_th`` and ``eta_o``.

        ``states``
            A sub‑dictionary summarising intermediate temperatures and
            pressures as well as stability metrics when requested.

        ``feasible``
            A boolean flag indicating whether the cycle converged to a
            physically meaningful solution and passed stability checks.
    """
    # Use default baseline powers if none provided
    if baseline_powers is None:
        baseline_powers = _baseline_powers

    # Unpack design variables with sensible defaults for lambda factors and
    # afterburner flags
    mdot_air: float = float(design.get("mdot_air", 0.0))
    pi_c_lp: float = float(design.get("pi_c_lp", 1.0))
    pi_c_hp: float = float(design.get("pi_c_hp", 1.0))
    Tt4_des: float = float(design.get("Tt4", 1200.0))
    lam1: float = float(design.get("lam1", 0.8))
    lam2: float = float(design.get("lam2", 0.8))
    ab_on: bool = bool(design.get("ab_on", False))
    Tt7: Optional[float] = design.get("Tt7")

    # Unpack fixed parameters
    eta_intake: float = float(fixed.get("eta_intake", 1.0))
    eta_c: float = float(fixed.get("eta_c", 1.0))
    eta_t: float = float(fixed.get("eta_t", 1.0))
    comb_eta: float = float(fixed.get("comb_eta", 1.0))
    comb_dp_frac: float = float(fixed.get("comb_dp_frac", 0.0))
    ab_dp_frac: float = float(fixed.get("ab_dp_frac", 0.0))
    eta_noz: float = float(fixed.get("eta_noz", 1.0))
    LHV: float = float(fixed.get("LHV", 0.0)) * 1000.0  # kJ/kg -> J/kg
    gamma: float = float(fixed.get("gamma", 1.4))
    cp: float = float(fixed.get("cp", 1005.0))
    R: float = float(fixed.get("R", cp * (1.0 - 1.0 / gamma)))

    # Unpack flight conditions
    T_amb: float = float(flight.get("T_amb", 288.15))
    P_amb: float = float(flight.get("P_amb", 101325.0))
    M0: float = float(flight.get("Mach", 0.0))

    # Pre‑compute free stream velocity
    V0 = M0 * math.sqrt(gamma * R * T_amb)

    # ---------------------------------------------------------------------
    # 1. Intake/Diffuser
    Tt2 = utils.stagnation_temperature(T_amb, M0, gamma)
    Pt2 = utils.diffuser_pressure(P_amb, M0, eta_intake, gamma)

    # ---------------------------------------------------------------------
    # 2. Low pressure compressor
    Tt3 = utils.compressor_exit_temp(Tt2, pi_c_lp, eta_c, gamma)
    Pt3 = Pt2 * pi_c_lp

    # ---------------------------------------------------------------------
    # 3. High pressure compressor
    Tt4c = utils.compressor_exit_temp(Tt3, pi_c_hp, eta_c, gamma)
    Pt4c = Pt3 * pi_c_hp

    # ---------------------------------------------------------------------
    # 4. Combustor
    # Apply combustion chamber pressure drop
    Pt4 = Pt4c * (1.0 - comb_dp_frac)
    # Total temperature at turbine inlet is prescribed by design
    Tt4 = Tt4_des
    # Compute fuel mass flow from energy balance
    # mdot_air*cp*(Tt4 - Tt4c) = mdot_f*comb_eta*LHV
    # Rearranged: mdot_f = mdot_air*cp*(Tt4 - Tt4c)/(comb_eta*LHV)
    mdot_f = 0.0
    delta_T_comb = Tt4 - Tt4c
    if comb_eta > 0.0 and LHV > 0.0:
        mdot_f = mdot_air * cp * delta_T_comb / (comb_eta * LHV)
    # Guard against negative or zero mass flow
    if mdot_f < 0.0:
        mdot_f = 0.0
    mdot_total = mdot_air + mdot_f

    # ---------------------------------------------------------------------
    # 5. High pressure turbine (drives HP spool)
    # Required HP compressor power
    W_HPC = mdot_air * cp * (Tt4c - Tt3)
    # Required HP turbine power including mechanical factor lam1
    W_req_HPT = 0.0
    if lam1 > 0.0:
        W_req_HPT = W_HPC / lam1
    # Compute turbine exit temperatures
    Tt45, Tt45_s = utils.turbine_exit_temps(Tt4, W_req_HPT, mdot_total, cp, eta_t)
    # Compute exit total pressure using ideal temperature drop
    Pt45 = Pt4 * (Tt45_s / Tt4) ** (gamma / (gamma - 1.0))

    # ---------------------------------------------------------------------
    # 6. Low pressure turbine (drives LP spool)
    W_LPC = mdot_air * cp * (Tt3 - Tt2)
    W_req_LPT = 0.0
    if lam2 > 0.0:
        W_req_LPT = W_LPC / lam2
    Tt5, Tt5_s = utils.turbine_exit_temps(Tt45, W_req_LPT, mdot_total, cp, eta_t)
    Pt5 = Pt45 * (Tt5_s / Tt45) ** (gamma / (gamma - 1.0))

    # ---------------------------------------------------------------------
    # 7. Tailpipe / afterburner (simplified)
    Pt6 = Pt5 * (1.0 - ab_dp_frac)
    Tt6 = Tt5

    # ---------------------------------------------------------------------
    # 8. Nozzle
    M_exit, V_exit, T_exit, choked = utils.nozzle_exit(Tt6, Pt6, P_amb, gamma, R, eta_noz)
    # Compute static pressure at nozzle exit
    if choked:
        P_exit = Pt6 * (2.0 / (gamma + 1.0)) ** (gamma / (gamma - 1.0))
    else:
        P_exit = P_amb
    # Mass continuity to infer exit area
    rho_exit = P_exit / (R * T_exit) if (R * T_exit) > 0.0 else 1e-6
    A_exit = mdot_total / max(rho_exit * V_exit, 1e-6)
    pressure_thrust = (P_exit - P_amb) * A_exit
    thrust = mdot_total * (V_exit - V0) + pressure_thrust

    # ---------------------------------------------------------------------
    # Performance metrics
    tsfc = mdot_f / max(thrust, 1e-6)
    specific_thrust = thrust / max(mdot_air, 1e-6)
    # Propulsive efficiency: ratio of useful thrust power to jet kinetic power
    if V_exit + V0 > 1e-8:
        eta_p = 2.0 * V0 / (V_exit + V0) if V0 > 0.0 else 0.0
    else:
        eta_p = 0.0
    # Thermal efficiency: ratio of propulsive power to fuel energy
    jet_power = thrust * V0 + 0.5 * mdot_total * (V_exit**2 - V0**2)
    eta_th = 0.0
    if mdot_f * LHV > 1e-6:
        eta_th = jet_power / (mdot_f * LHV)
    eta_o = eta_p * eta_th

    performance = {
        "thrust_N": thrust,
        "TSFC": tsfc,
        "specific_thrust": specific_thrust,
        "eta_p": eta_p,
        "eta_th": eta_th,
        "eta_o": eta_o,
        "mdot_fuel": mdot_f,
    }

    # ---------------------------------------------------------------------
    # Stability checks
    stability = {}
    if compute_stability:
        stability = stability_metrics.check_stability(
            pi_total=pi_c_lp * pi_c_hp,
            mdot_air=mdot_air,
            T_amb=T_amb,
            P_amb=P_amb,
            W_HPC=W_HPC,
            W_LPC=W_LPC,
            mdot_f=mdot_f,
            Tt4=Tt4,
            W_HPC_baseline=baseline_powers.get("W_HPC_baseline", 1.0),
            W_LPC_baseline=baseline_powers.get("W_LPC_baseline", 1.0),
        )

    # ---------------------------------------------------------------------
    # Determine feasibility
    feasible = True
    # Basic physics checks: thrust and TSFC must be positive
    if thrust <= 0 or tsfc <= 0 or math.isnan(thrust) or math.isnan(tsfc):
        feasible = False
    # Stability check
    if compute_stability and stability.get("stable", 1.0) < 0.5:
        feasible = False

    # ---------------------------------------------------------------------
    # Collect state information
    states = {
        # Freestream / flight
        "V0": V0,
        "T_amb": T_amb,
        "P_amb": P_amb,

        # Station 2: diffuser / intake
        "Tt2": Tt2,
        "Pt2": Pt2,

        # Station 3: LP compressor exit
        "Tt3": Tt3,
        "Pt3": Pt3,

        # Station 4c: HP compressor exit (before burner)
        "Tt4c": Tt4c,
        "Pt4c": Pt4c,

        # Station 4: after burner / combustor (pressure loss applied)
        "Tt4": Tt4,
        "Pt4": Pt4,

        # Station 4.5: HP turbine exit
        "Tt45": Tt45,
        "Pt45": Pt45,

        # Station 5: LP turbine exit
        "Tt5": Tt5,
        "Pt5": Pt5,

        # Station 6: tailpipe / afterburner exit
        "Tt6": Tt6,
        "Pt6": Pt6,

        # Nozzle / exit plane
        "nozzle_choked": choked,
        "M_exit": M_exit,
        "V_exit": V_exit,
        "T_exit": T_exit,
        "P_exit": P_exit,
        "A_exit": A_exit,

        # Useful aggregates
        "pi_c_total": pi_c_lp * pi_c_hp,
        "mdot_air": mdot_air,
        "mdot_fuel": mdot_f,
        "mdot_total": mdot_total,
    }

    # Append stability metrics if requested
    if compute_stability:
        states.update(stability)

    return {
        "performance": performance,
        "states": states,
        "feasible": feasible,
    }
