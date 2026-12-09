"""Pre-compute Level 2 results (all sites, all array sizes) for the base case and the sensitivity cases."""
import sys, os, time
sys.path.insert(0, os.path.dirname(__file__))
import farm
from wake_model import ct_curve

SITES = ["T%02d" % i for i in range(1, 21)]
if __name__ == "__main__":
    t0 = time.time()
    for s in SITES:
        for n in farm.SIZES:
            farm.solve_site(s, n)
        print(s, round(time.time() - t0), "s", flush=True)
