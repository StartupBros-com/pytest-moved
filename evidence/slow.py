"""How much slower is a test suite with the plugin on? Each suite twice without and twice with, taking turns, after one run to warm up. The time is processor time, so other work on the machine counts less."""
import json, multiprocessing, os, pathlib, resource, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor
W = pathlib.Path(sys.argv[1]).resolve()  # the work folder of hundred.py, with clean/ in it; T = W / "slow"; T.mkdir(exist_ok=True)
CODE = pathlib.Path(__file__).resolve().parent
INSIDE = {"networkx": "networkx", "photutils": "photutils", "geopandas": "geopandas", "datashader": "datashader"}
CLONE = {"pastas": ("pastas/pastas", "v1.10.1", "tests"), "lifelines": ("CamDavidsonPilon/lifelines", "v0.30.0", "lifelines/tests"), "seaborn": ("mwaskom/seaborn", "v0.13.2", "tests"),
         "rio-tiler": ("cogeotiff/rio-tiler", "7.8.1", "tests"), "numpy-quaternion": ("moble/quaternion", "v2024.0.10", "tests"), "uproot": ("scikit-hep/uproot5", "v5.6.4", "tests")}
ARGS = ["-q", "-p", "no:cacheprovider", "-p", "no:randomly", "-o", "required_plugins=", "-o", "xfail_strict=false", "-o", "addopts=", "--continue-on-collection-errors", "-W", "ignore", "--timeout", "120", "--tb", "line"]
def one(name):
    py = W / "clean" / name / "old/bin/python"
    if name in CLONE:
        repo, tag, tests = CLONE[name]; src = T / name
        if not src.exists():
            r = subprocess.run(["git", "-c", "advice.detachedHead=false", "clone", "-q", "--depth", "1", "--branch", tag, f"https://github.com/{repo}", str(src)])
            if r.returncode: print(name, "no such tag", flush=True); return
        cwd, target = src, [tests]
    else:
        at = next((W / "clean" / name / "old/lib").glob("python*/site-packages")) / INSIDE[name]; cwd = T / f"cwd-{name}"; cwd.mkdir(exist_ok=True); target = [str(at), f"--rootdir={at}"]
    row = {"package": name, "warm": [], "without": [], "with": []}
    for turn in ("warm", "without", "with", "without", "with"):
        env = {**os.environ, "PYTHONPATH": str(CODE), "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "MPLBACKEND": "Agg", "MPLCONFIGDIR": str(T / "mpl"), "NUMBA_CACHE_DIR": str(T / f"numba-{name}")}
        more = ["-p", "pytest_moved", "-o", "enable_assertion_pass_hook=true", "--moved-out", str(T / f"{name}.npz")] if turn == "with" else []
        a, t = resource.getrusage(resource.RUSAGE_CHILDREN), time.time()
        r = subprocess.run([py, "-m", "pytest", *target, *ARGS, *more], cwd=cwd, env=env, capture_output=True, text=True)
        b = resource.getrusage(resource.RUSAGE_CHILDREN)
        row[turn].append({"seconds": round(time.time() - t, 1), "cpu": round(b.ru_utime + b.ru_stime - a.ru_utime - a.ru_stime, 1), "last": r.stdout.strip().splitlines()[-1][-160:] if r.stdout.strip() else r.stderr[-160:]})
    (T / f"{name}.json").write_text(json.dumps(row, indent=1))
    print(name, [x["cpu"] for x in row["without"]], [x["cpu"] for x in row["with"]], row["without"][1]["last"], "|", row["with"][1]["last"], flush=True)

if __name__ == "__main__":
    with ProcessPoolExecutor(4, max_tasks_per_child=1, mp_context=multiprocessing.get_context("spawn")) as ex:
        list(ex.map(one, [*CLONE, *INSIDE]))
    print("end")
