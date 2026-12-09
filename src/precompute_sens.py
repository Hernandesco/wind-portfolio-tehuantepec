"""Level 2 sensitivity cases for the viable sites: python precompute_sens.py <case>"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import farm
from wake_model import ct_curve, CT, K_WAKE
VIABLE = ["T01","T02","T03","T04","T05","T08","T09","T12","T13","T18"]
CASES = {  # name: (area, delta, ct, k)
    "ctu": (36.0, 0.005, ct_curve, K_WAKE),
    "k04": (36.0, 0.005, CT, 0.04),
    "k10": (36.0, 0.005, CT, 0.10),
    "d0": (36.0, 0.0, CT, K_WAKE),
    "d2": (36.0, 0.02, CT, K_WAKE),
    "a25": (25.0, 0.005, CT, K_WAKE),
    "a50": (50.0, 0.005, CT, K_WAKE),
}
if __name__ == "__main__":
    name = sys.argv[1]; area, delta, ct, k = CASES[name]
    for s in VIABLE:
        for n in farm.SIZES:
            farm.solve_site(s, n, area, delta, ct, k, tag=name)
        print(name, s, flush=True)
