"""What do update bots change in the trial packages? Pull requests merged since 2025-12-24. Needs the GitHub CLI, signed in."""
import re
import subprocess
import sys
import time

sys.path.insert(0, ".")
from trial import PACKAGES  # noqa: E402

LIBRARY = re.compile(r"\b(numpy|scipy|pandas|numba|scikit-learn|astropy|xarray|statsmodels|jax|jaxlib|torch|tensorflow|pint|dask|h5py|matplotlib|iminuit|scikit-image|pyproj|netcdf4|cftime|"
                     r"bottleneck|sympy|cython|pot|resampy|samplerate|uproot|ephem|emcee|coredeps)\b", re.I)
everything = touching = 0
for name, _, repo, *_ in PACKAGES:
    found = []
    for bot in ("dependabot", "renovate", "pre-commit-ci"):
        r = subprocess.run(["gh", "api", "-X", "GET", "search/issues", "-f", f"q=repo:{repo} is:pr is:merged merged:>=2025-12-24 author:app/{bot}", "-f", "per_page=100", "--jq",
                            '.items[]|"#\\(.number) \\(.title)"'], capture_output=True, text=True, check=True)
        found += [ln for ln in r.stdout.splitlines() if ln]
        time.sleep(2.2)
    hits = [ln for ln in found if LIBRARY.search(ln) and "traitlets" not in ln]
    everything, touching = everything + len(found), touching + len(hits)
    print(f"{name:16} merged {len(found):4}  a numerical library {len(hits):3}")
    for ln in hits:
        print("    " + ln)
print(f"all: {everything} merged, {touching} change a numerical library")
