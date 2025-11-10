from .cycle_solver import run_cycle

design = {
    "mdot_air": 186.0,
    "pi_c_lp": 3.35,
    "pi_c_hp": 4.65,
    "Tt4": 1200.0,
}

fixed = {
    "eta_intake": 0.90,
    "eta_c": 0.88,
    "eta_t": 0.94,
    "comb_eta": 0.95,
    "comb_dp_frac": 0.03,
    "ab_dp_frac": 0.05,
    "eta_noz": 0.96,
    "LHV": 45_000,
    "gamma": 1.4,
    "cp": 1005.0,
    "R": 287.0,
}

flight = {
    "T_amb": 288.16,
    "P_amb": 101325.0,
    "Mach": 0.0,
}

res = run_cycle(design, fixed, flight, compute_stability=True)
print("Available keys in states:", res["states"].keys())
print("\nStability metrics:", res["states"].get("stability", {}))