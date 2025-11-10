from .cycle_solver import run_cycle

design = {
    "mdot_air": 186.0,   # kg/s
    "pi_c_lp": 3.35,
    "pi_c_hp": 4.65,
    "Tt4": 1200.0,       # K
    "ab_on": False
}
fixed = {
    "eta_intake": 0.90, "eta_c": 0.88, "eta_t": 0.94,
    "comb_eta": 0.95, "comb_dp_frac": 0.03,
    "ab_dp_frac": 0.05, "eta_noz": 0.96,
    "LHV": 45_000,  # kJ/kg (the solver multiplies by 1e3 -> J/kg)
    "gamma": 1.4, "cp": 1005.0, "R": 287.0
}
flight = { "T_amb": 288.16, "P_amb": 101325.0, "Mach": 0.0 }

res = run_cycle(design, fixed, flight)
print("Performance:", res["performance"])
print("States:", res["states"])
print("Feasible:", res["feasible"])