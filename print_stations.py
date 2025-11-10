# engine_ai/print_stations.py

from .cycle_solver import run_cycle  # or from engine_ai.cycle_solver import run_cycle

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

res = run_cycle(design, fixed, flight)
states = res["states"]

# define the stations we want to print (name, Tt key, Pt key)
rows = [
    ("2  (Diffuser)",  "Tt2",  "Pt2"),
    ("3  (LP comp)",   "Tt3",  "Pt3"),
    ("4c (HP comp)",   "Tt4c", "Pt4c"),
    ("4  (Comb out)",  "Tt4",  "Pt4"),
    ("4.5 (HPT out)",  "Tt45", "Pt45"),
    ("5  (LPT out)",   "Tt5",  "Pt5"),
    ("6  (Tailpipe)",  "Tt6",  "Pt6"),
    ("9  (Nozzle exit)", "T_exit", "P_exit"),
]

print(f"{'Station':<16} {'Tt / T [K]':>15} {'Pt / P [Pa]':>15}")
print("-" * 48)
for label, Tkey, Pkey in rows:
    Tval = states.get(Tkey, None)
    Pval = states.get(Pkey, None)
    Tstr = f"{Tval:,.2f}" if Tval is not None else "-"
    Pstr = f"{Pval:,.2f}" if Pval is not None else "-"
    print(f"{label:<16} {Tstr:>15} {Pstr:>15}")

# also print performance
print("\nPerformance:", res["performance"])