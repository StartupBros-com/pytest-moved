"""What 2 of the 3 pingouin repairs did to a Wilcoxon test on small samples of ratings. About 20 seconds.

    uv run --no-project --python 3.12 --with numpy --with scipy==1.18.1 python wilcoxon_repair.py

pingouin hands a paired Wilcoxon test to SciPy. For small samples with ties or zeros, SciPy counts every sign flip, which gives the exact
p-value, both with the old and the new libraries. 2 of the agents set the method themselves, "so that results do not change". This puts
their rule and the exact answer side by side on made-up ratings from 1 to 5, and counts how often they fall on different sides of 0.05.
"""
import warnings

import numpy as np
import scipy.stats as st

warnings.simplefilter("ignore")


def exact(d):
    """Every way to flip the signs, counted from the ranks."""
    d = d[d != 0]
    r = np.rint(2 * st.rankdata(abs(d))).astype(int)
    ways = np.zeros(r.sum() + 1)
    ways[0] = 1
    for x in r:
        ways[x:] += ways[:-x].copy()
    middle, at = r.sum() / 2, np.arange(len(ways))
    return ways[abs(at - middle) >= abs(r[d > 0].sum() - middle) - 1e-9].sum() / ways.sum()


def repaired(d):
    return st.wilcoxon(d, correction=True, method="asymptotic" if (d == 0).any() or len(d) > 50 else "exact").pvalue


rng = np.random.default_rng(0)
print("people  difference  samples  p moved by over 0.1%  only the repair says p < 0.05  only the exact one does")
for n in (8, 10, 13):
    for shift in (0, 0.7):
        moved = only_repair = only_exact = used = 0
        for _ in range(4000):
            d = np.clip(np.rint(rng.normal(3 + shift, 1, n)), 1, 5) - np.clip(np.rint(rng.normal(3, 1, n)), 1, 5)
            if np.count_nonzero(d) < 2:
                continue
            p, q = exact(d), repaired(d)
            used, moved, only_repair, only_exact = used + 1, moved + (abs(p - q) > .001 * p), only_repair + (q < .05 <= p), only_exact + (p < .05 <= q)
        print(f"{n:6}  {shift:10}  {used:7}  {moved / used:20.0%}  {only_repair / used:29.1%}  {only_exact / used:23.1%}")
