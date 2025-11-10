# engine_ai/test_feasibility.py
"""
Quick feasibility tester for two-spool turbojet designs.

This version is robust to missing fields in the result returned by
run_cycle (e.g. older/newer solver signatures that don't include
'notes' or certain stability keys).
"""

from __future__ import annotations

import sys
from typing import Dict, Any

# Try a few import styles so this script can be executed both as a module
# (python -m engine_ai.test_feasibility) and as a script inside the package
# (python test_feasibility.py).
try:
    # preferred when executed as a package module
    from .cycle_solver import run_cycle  # type: ignore
except Exception:
    try:
        # preferred when running from parent with package import available
        from engine_ai.cycle_solver import run_cycle  # type: ignore
    except Exception:
        # last resort: local (script) import when running inside engine_ai dir
        from cycle_solver import run_cycle  # type: ignore


fixed: Dict[str, float] = {
    "eta_intake": 0.9,
    "eta_c": 0.88,
    "eta_t": 0.94,
    "comb_eta": 0.95,
    "comb_dp_frac": 0.03,
    "ab_dp_frac": 0.05,
    "eta_noz": 0.96,
    "LHV": 45_000,  # kJ/kg
    "gamma": 1.4,
    "cp": 1005.0,
    "R": 287.0,
}
flight: Dict[str, float] = {"T_amb": 288.16, "P_amb": 101325.0, "Mach": 0.0}


def _safe_get(d: Dict[str, Any], key: str, default: Any = "N/A"):
    return d.get(key, default) if isinstance(d, dict) else default


def _fmt_float(val: Any, fmt: str = ".3f"):
    try:
        return format(float(val), fmt)
    except Exception:
        return "N/A"


def check_feasibility(design: Dict[str, Any]) -> bool:
    """Run one design and print pass/fail summary. Returns True if feasible."""
    try:
        res = run_cycle(design, fixed, flight)
    except Exception as exc:
        print(f"\n🧮  Design: {design}")
        print(f"   ERROR running run_cycle: {exc!r}")
        return False

    perf = res.get("performance", {})
    states = res.get("states", {})
    feasible = bool(res.get("feasible", False))
    notes = res.get("notes", []) or []

    # print performance (use safe formatting)
    thrust = perf.get("thrust_N")
    tsfc = perf.get("TSFC")
    eta_th = perf.get("eta_th")

    print(f"\n🧮  Design: {design}")
    print(f"   Thrust: { _fmt_float(thrust, '.1f') } N   TSFC: { _fmt_float(tsfc, '.3e') }")
    print(f"   η_th = { _fmt_float(eta_th, '.3f') }")

    # stability fields may not exist in older/newer solver versions; guard access
    surge = states.get("surge_margin", None)
    hp_cs = states.get("HP_CS_margin", states.get("HP_CS_margin", None))
    thermo = states.get("thermo_gain", states.get("thermoacoustic_gain", None))

    print(f"   Surge margin = { _fmt_float(surge, '.3f') }")
    print(f"   HP Rotor margin = { _fmt_float(hp_cs, '.3f') }")
    print(f"   Thermo gain = { _fmt_float(thermo, '.3f') }")

    if feasible:
        print("✅  FEASIBLE")
    else:
        if notes:
            # notes might be a list or string; join if list
            if isinstance(notes, (list, tuple)):
                note_str = ", ".join(str(n) for n in notes)
            else:
                note_str = str(notes)
        else:
            note_str = "No additional notes provided."
        print("❌  NOT FEASIBLE:", note_str)

    return feasible


def sweep():
    """Run a few variants around baseline to see feasibility region."""
    baseline = {"mdot_air": 186, "pi_c_lp": 3.35, "pi_c_hp": 4.65, "Tt4": 1200}
    cases = []
    for dT in (-50, 0, +50):
        for scale in (0.9, 1.0, 1.1):
            case = baseline.copy()
            case["Tt4"] = baseline["Tt4"] + dT
            case["pi_c_lp"] = baseline["pi_c_lp"] * scale
            case["pi_c_hp"] = baseline["pi_c_hp"] * scale
            cases.append(case)

    print("Running feasibility sweep...")
    feasible_count = 0
    for c in cases:
        try:
            if check_feasibility(c):
                feasible_count += 1
        except Exception as exc:
            # defensive catch: ensure one bad case doesn't abort whole sweep
            print(f"Error while testing case {c}: {exc!r}")

    print(f"\nSummary: {feasible_count}/{len(cases)} feasible designs.")


if __name__ == "__main__":
    sweep()
