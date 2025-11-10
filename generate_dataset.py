
import csv
import random
import math
from .cycle_solver import run_cycle


# ------------------------------------------------------
# 1. Fixed parameters (from PDF)
# ------------------------------------------------------
fixed = {
    "eta_intake": 0.90,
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


# ------------------------------------------------------
# 2. ISA model for atmosphere
# ------------------------------------------------------
def isa_conditions(alt_m: float):
    """
    Compute standard atmosphere T, P at altitude (m).
    Troposphere up to 11 km; isothermal stratosphere after.
    """
    if alt_m < 11000:
        T = 288.15 - 0.0065 * alt_m
        P = 101325 * (T / 288.15) ** 5.2559
    else:
        T = 216.65
        P = 22632 * math.exp(-9.80665 * (alt_m - 11000) / (287.0 * T))
    return T, P


# ------------------------------------------------------
# 3. Sampling ranges
# ------------------------------------------------------
MDOT_MIN, MDOT_MAX = 140.0, 240.0        # kg/s
PILP_MIN, PILP_MAX = 2.8, 3.8            # LP PR
PIHP_MIN, PIHP_MAX = 4.0, 5.5            # HP PR
TIT_MIN, TIT_MAX   = 1100.0, 1350.0      # K

ALT_MIN, ALT_MAX   = 0.0, 15000.0        # m (0–15 km)
MACH_MIN, MACH_MAX = 0.0, 2.0            # flight Mach number

N_SAMPLES = 6000                          # total samples
OUT_CSV = "engine_dataset_env.csv"


# ------------------------------------------------------
# 4. Dataset generation
# ------------------------------------------------------
with open(OUT_CSV, "w", newline="") as f:
    writer = csv.writer(f)

    writer.writerow([
        # Environmental
        "altitude_m", "Mach", "T_amb", "P_amb",
        # Engine inputs
        "mdot_air", "pi_c_lp", "pi_c_hp", "Tt4",
        # Performance
        "net_thrust", "TSFC", "fuel_flow",
        "eta_p", "eta_th", "eta_o",
        # Stability metrics
        "surge_margin", "HP_CS_margin", "LP_CS_margin", "thermo_gain", "stable_flag",
        # Feasibility and validity
        "feasible_flag", "valid",
    ])

    for i in range(N_SAMPLES):
        # Randomize environment
        altitude = random.uniform(ALT_MIN, ALT_MAX)
        Mach     = random.uniform(MACH_MIN, MACH_MAX)
        T_amb, P_amb = isa_conditions(altitude)

        # Randomize design
        mdot_air = random.uniform(MDOT_MIN, MDOT_MAX)
        pi_c_lp  = random.uniform(PILP_MIN, PILP_MAX)
        pi_c_hp  = random.uniform(PIHP_MIN, PIHP_MAX)
        Tt4      = random.uniform(TIT_MIN, TIT_MAX)

        design = {
            "mdot_air": mdot_air,
            "pi_c_lp": pi_c_lp,
            "pi_c_hp": pi_c_hp,
            "Tt4": Tt4,
        }

        flight = {
            "T_amb": T_amb,
            "P_amb": P_amb,
            "Mach": Mach,
        }

        try:
            result = run_cycle(design, fixed, flight, compute_stability=True)

            perf = result["performance"]
            states = result["states"]
            feasible = bool(result.get("feasible", True))

            # Extract stability
            surge_margin = states.get("surge_margin")
            hp_cs_margin = states.get("HP_CS_margin")
            lp_cs_margin = states.get("LP_CS_margin")
            thermo_gain  = states.get("thermo_gain")
            stable_flag  = states.get("stable", 1.0)

            valid = 1 if (feasible and stable_flag >= 0.5) else 0

            if i < 3:
                print(f"Sample {i}: Alt={altitude:.0f}m Mach={Mach:.2f} "
                      f"Stable={stable_flag} Feasible={feasible}")

            writer.writerow([
                altitude, Mach, T_amb, P_amb,
                mdot_air, pi_c_lp, pi_c_hp, Tt4,
                perf.get("thrust_N"),
                perf.get("TSFC"),
                perf.get("mdot_fuel"),
                perf.get("eta_p"),
                perf.get("eta_th"),
                perf.get("eta_o"),
                surge_margin,
                hp_cs_margin,
                lp_cs_margin,
                thermo_gain,
                stable_flag,
                1 if feasible else 0,
                valid,
            ])

        except Exception:
            # mark invalid if solver fails
            writer.writerow([
                altitude, Mach, T_amb, P_amb,
                mdot_air, pi_c_lp, pi_c_hp, Tt4,
                None, None, None, None, None, None,
                None, None, None, None,
                0, 0, 0,
            ])

print(f"\n✅ Dataset generated with environmental variation!")
print(f"Saved as: {OUT_CSV}")
print("Tip: Filter valid==1 before ML training.")