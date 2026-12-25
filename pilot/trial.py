"""Do numbers move when only the dependencies change? One row per research package.

    python trial.py WORKDIR [--only a,b] [--jobs 6]

Fixed before the first run: the package list below; the package version (its last release before OLD); Python 3.12;
pytest 8.4.1 and pytest-timeout in every environment. Each package's own tests run four times: twice with dependencies as they were on OLD,
twice with the newest versions pip would choose today (the second runs find random numbers). The package itself never changes.

Changed after a first pass on 2026-12-24 showed faults in this harness, not in the packages: missing test requirements, a wrong tests folder
for dynesty, collection errors stopping a whole suite, seeds, and the reading of sets, quoted text and complex numbers.
Changed after a reviewer read the code the same day: a comparison made through a helper library is filed under the test's own line,
because a line number inside the helper moves when the helper is updated. Each of the four runs also got its own copy of the
source, because lmfit's tests write files where they run. All 24 were recorded again after that.
A second reviewer and `control.py` then found that the plugin itself could break a test that uses units, and that some moves
went unreported (a change from zero, to infinity, or in a very small number). It was fixed and all 24 were recorded a last time.
"""
import argparse
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
OLD = "2025-09-01"
# name, field, git repository, tests inside it (None: tests ship in the installed package), extra test requirements
PACKAGES = [
    ("emcee", "Bayesian sampling", "dfm/emcee", None, ["h5py", "scipy"]),
    ("lmfit", "curve fitting", "lmfit/lmfit-py", "tests", ["pandas", "flaky"]),
    ("SALib", "sensitivity analysis", "SALib/SALib", "tests", []),
    ("pingouin", "statistics", "raphaelvallat/pingouin", "tests", ["openpyxl"]),
    ("lifelines", "survival analysis", "CamDavidsonPilon/lifelines", "lifelines/tests", ["dill", "flaky", "jinja2", "psutil", "statsmodels", "scikit-learn"]),
    ("pvlib", "solar energy", "pvlib/pvlib-python", "tests", ["pytest-mock", "requests-mock", "pytest-rerunfailures", "cython", "numba", "statsmodels", "ephem", "nrel-pysam", "solarfactors", "cftime"]),
    ("scikit-posthocs", "statistics", "maximtrp/scikit-posthocs", "tests", []),
    ("networkx", "network science", "networkx/networkx", None, ["numpy", "scipy", "pandas"]),
    ("MetPy", "meteorology", "Unidata/MetPy", "tests/calc", ["netCDF4", "pytest-mpl"]),
    ("photutils", "astronomy", "astropy/photutils", None, ["scipy", "matplotlib", "scikit-image", "shapely", "pytest-astropy", "regions", "tqdm"]),
    ("librosa", "audio analysis", "librosa/librosa", "tests", ["matplotlib", "resampy", "samplerate", "pytest-mpl", "presets"]),
    ("umap-learn", "dimension reduction", "lmcinnes/umap", "umap/tests", ["pandas"]),
    ("pyhf", "particle physics", "scikit-hep/pyhf", "tests", ["pyhf[backends]", "iminuit", "pytest-mock", "requests-mock", "uproot", "matplotlib"]),
    ("pastas", "hydrology", "pastas/pastas", "tests", ["requests", "tqdm"]),
    ("dynesty", "Bayesian sampling", "joshspeagle/dynesty", "tests", ["h5py", "scipy", "matplotlib"]),
    ("pygam", "statistics", "dswah/pyGAM", "pygam/tests", ["matplotlib", "pandas"]),
    ("scikit-bio", "bioinformatics", "scikit-bio/scikit-bio", None, ["matplotlib"]),
    ("statsmodels", "statistics", "statsmodels/statsmodels", None, []),
    ("tslearn", "time series", "tslearn-team/tslearn", "tslearn/tests", ["h5py"]),
    ("ruptures", "change points", "deepcharles/ruptures", "tests", ["matplotlib"]),
    ("hyperspy", "electron microscopy", "hyperspy/hyperspy", None, ["pytest-mpl", "scikit-learn", "exspy"]),
    ("specutils", "spectroscopy", "astropy/specutils", None, ["pytest-astropy", "matplotlib"]),
    ("arviz", "Bayesian statistics", "arviz-devs/arviz", "arviz/tests/base_tests", ["numba", "statsmodels", "emcee", "cloudpickle"]),
    ("xclim", "climate indicators", "Ouranosinc/xclim", "tests", ["pytest-xdist", "pytest-socket", "pooch", "netCDF4", "h5netcdf", "platformdirs"]),
]
ENV = {**{k: os.environ[k] for k in ("PATH", "HOME") if k in os.environ}, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
       "VECLIB_MAXIMUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1", "MPLBACKEND": "agg", "LC_ALL": "en_US.UTF-8"}


def sh(cmd, log, timeout, cwd=None, env=None):
    with open(log, "a") as fh:
        fh.write(f"\n$ {' '.join(map(str, cmd))}\n")
        fh.flush()
        try:
            return subprocess.run(list(map(str, cmd)), stdout=fh, stderr=subprocess.STDOUT, timeout=timeout, cwd=cwd, env=env or ENV, stdin=subprocess.DEVNULL).returncode
        except subprocess.TimeoutExpired:
            return "timeout"


def last_release(name):
    data = json.load(urllib.request.urlopen(f"https://pypi.org/pypi/{name}/json", timeout=60))
    best = None
    for v, files in data["releases"].items():
        if not files or re.search(r"[a-z]", v) and not re.fullmatch(r"[\d.]+\.?post\d+", v):
            continue
        day = min(f["upload_time"] for f in files)
        if day < OLD and not all(f["yanked"] for f in files) and (best is None or day > best[0]):
            best = (day, v)
    return best


def one(pkg, work, limit):
    name, field, repo, tests, extra = pkg
    d = work / name
    d.mkdir(parents=True, exist_ok=True)
    done, log = d / "row.json", d / "log.txt"
    if done.exists():
        return json.loads(done.read_text())
    row = {"package": name, "field": field}
    day, version = last_release(name)
    row.update(version=version, released=day[:10])
    src = d / "src"
    if tests and not src.exists():
        short = version.split(".post")[0]
        for tag in (f"v{version}", version, f"V{version}", f"{name}-{version}", f"release-{version}", f"release-{short}", short, f"v{short}"):
            if sh(["git", "clone", "-q", "--depth", "1", "--branch", tag, f"https://github.com/{repo}", src], log, 300) == 0:
                break
        else:
            return finish(done, {**row, "status": "no matching tag"})
        # Test the installed package, not the source tree beside the tests.
        for top in list(src.iterdir()):
            if (top / "__init__.py").exists() and top.name not in ("tests", "test") and not tests.startswith(top.name + "/"):
                top.rename(src / f"_{top.name}_source")
    for env in ("old", "new"):
        if (d / env / "ok").exists():
            continue
        if sh(["uv", "venv", "-q", "--clear", "--python", "3.12", d / env], log, 120):
            return finish(done, {**row, "status": "no python"})
        when = ["--exclude-newer", OLD] if env == "old" else []
        if sh(["uv", "pip", "install", "-q", "--python", d / env / "bin/python", *when, f"{name}=={version}", "pytest==8.4.1", "pytest-timeout", "setuptools<81", *extra], log, 900):
            return finish(done, {**row, "status": f"{env} environment does not install"})
        (d / env / "ok").touch()
    versions = {}
    for env in ("old", "new"):
        out = subprocess.run(["uv", "pip", "freeze", "--python", str(d / env / "bin/python")], capture_output=True, text=True, env=ENV).stdout
        (d / f"{env}.freeze.txt").write_text(out)
        versions[env] = dict(line.split("==") for line in out.splitlines() if "==" in line)
    row["changed"] = {k: [versions["old"].get(k), versions["new"].get(k)] for k in ("numpy", "scipy", "pandas", "scikit-learn", "astropy", "xarray", "numba", "statsmodels", "matplotlib")
                      if k in versions["new"] and versions["old"].get(k) != versions["new"].get(k)}
    row["minutes"] = {}

    def run(tag, env):
        start = time.time()
        inside = next((d / env / "lib").glob("python*/site-packages")) / {"scikit-bio": "skbio"}.get(name, name.replace("-", "_"))
        target = [tests] if tests else [inside, f"--rootdir={inside}"]
        e = {**ENV, "PYTHONPATH": str(HERE), "XDG_CACHE_HOME": str(d / "cache"), "MPLCONFIGDIR": str(d / f"mpl-{tag}"), "NUMBA_CACHE_DIR": str(d / f"numba-{env}"), "TMPDIR": str(d / f"tmp-{tag}"),
             "HOME": str(d / f"home-{tag}"), "PATH": f"{d / env / 'bin'}:{ENV['PATH']}"}
        (d / f"home-{tag}").mkdir(exist_ok=True)
        (d / f"tmp-{tag}").mkdir(exist_ok=True)
        cwd = d / f"tmp-{tag}"
        if tests:  # a copy each: some suites write files where they run, and the four runs would delete each other's
            cwd = d / f"src-{tag}"
            shutil.rmtree(cwd, ignore_errors=True)
            shutil.copytree(src, cwd, symlinks=True, ignore=shutil.ignore_patterns(".git", "__pycache__"))
        code = sh([d / env / "bin/python", "-m", "pytest", *target, "-q", "-p", "pytest_moved", "-p", "no:cacheprovider", "-o", "enable_assertion_pass_hook=true",
                   "-o", "xfail_strict=false", "-o", "addopts=", "--continue-on-collection-errors", "-W", "ignore", "--timeout", "120", "--tb", "line", "--moved-out", d / f"{tag}.npz"], d / f"{tag}.log", limit, cwd=cwd, env=e)
        row["minutes"][tag] = round((time.time() - start) / 60, 1)
        return code
    with ThreadPoolExecutor(4) as ex:
        codes = list(ex.map(lambda t: run(*t), [("old1", "old"), ("old2", "old"), ("new", "new"), ("new2", "new")]))
    row["exit"] = codes
    if not all((d / f"{t}.npz").exists() for t in ("old1", "old2", "new", "new2")):
        return finish(done, {**row, "status": "tests did not finish"})
    r = json.loads(subprocess.run([str(d / "old/bin/python"), str(HERE / "moved.py"), str(d / "old1.npz"), str(d / "new.npz"), "--again", str(d / "old2.npz"), "--again-after", str(d / "new2.npz"), "--json"], capture_output=True, text=True, env=ENV).stdout)
    row.update(status="ran", green=r["green_tests"], compared=r["comparisons"], random=r["random_left_out"], unreadable=r["unreadable"], reordered=r["reordered"], gone=r["gone"], newly_failing=len(r["newly_failing"]), level=r["level"], top=r["top"])
    return finish(done, row)


def finish(path, row):
    path.write_text(json.dumps(row, indent=1))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work", type=pathlib.Path)
    ap.add_argument("--only")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--limit", type=int, default=3000)
    a = ap.parse_args()
    a.work = a.work.resolve()
    pk = [p for p in PACKAGES if not a.only or p[0] in a.only.split(",")]

    def safe(p):
        try:
            r = one(p, a.work, a.limit)
        except Exception as e:
            r = {"package": p[0], "status": f"harness error {type(e).__name__}: {e}"}
        lv = r.get("level", {})
        print(f"{r['package']:16} {r.get('version', ''):9} {r['status']:34} green {r.get('green', '')} compared {r.get('compared', '')} >1e-6 {lv.get('1e-06', '')} >0.1% {lv.get('0.001', '')} >1% {lv.get('0.01', '')} newly failing {r.get('newly_failing', '')}", flush=True)
        return r
    with ThreadPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(safe, pk))
    (a.work / "rows.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
