"""How often does a fitted error bar collapse? pastas, one model on made-up daily data, 300 fits from starting values 1% apart."""
import logging

import numpy as np
import pandas as pd
import pastas as ps

logging.disable(50)
rng = np.random.default_rng(0)
days = pd.date_range("2000-01-01", "2012-12-31", freq="D")
rain = pd.Series(rng.gamma(0.3, 8.0, len(days)), index=days, name="rain")
true = ps.Exponential().block([5.0, 150.0], cutoff=0.999)
noise = pd.Series(rng.normal(0, 0.3, len(days))).ewm(alpha=0.1).mean().to_numpy()
head = pd.Series(np.convolve(rain, true)[: len(days)] + noise, index=days, name="head")["2005":].iloc[::14]

ml = ps.Model(head)
ml.add_stressmodel(ps.StressModel(rain, ps.Exponential(), name="rain", settings="prec"))
ml.solve(report=False)
best = ml.parameters["optimal"].astype(float)

rows = []
for i in range(300):
    m = ml.copy()
    for name, value in best.items():
        m.set_parameter(name, optimal=value * (1 + rng.uniform(-0.01, 0.01)))
    m.solve(report=False, initial=False)  # start from the values just set
    p = m.parameters.loc["rain_a"]
    rows.append((float(p["optimal"]), float(p["stderr"]), ps.Exponential().get_tmax(m.parameters.loc[["rain_A", "rain_a"], "optimal"].astype(float).to_numpy(), 0.999)))
a, err, tmax = np.array(rows).T
usual = np.median(err)
print(f"pastas {ps.__version__}, pandas {pd.__version__}, numpy {np.__version__}")
print(f"rain_a: usually {np.median(a):.4f} with stderr {usual:.4f}")
bad = err < usual / 2
print(f"stderr less than half the usual one in {bad.sum()} of {len(err)} fits, from {err[bad].min():.6f} to {err[bad].max():.6f}" if bad.any() else "no bad fits")
for x, e, t in list(zip(a[bad], err[bad], tmax[bad]))[:5]:
    print(f"  rain_a {x:.6f}  stderr {e:.6f}  response length {t:.7f} days")
