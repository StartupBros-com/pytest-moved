"""Wrong results that the projects themselves admitted and fixed: would the tests of that day have shown them, and would the plugin?

    python known_bugs.py WORKDIR [--jobs 3] [--only package,package#pr]

For each fix in known_bugs.json: the package as it was just before the fix and just after it, with the libraries of that day, and on both
sides the tests from before the fix. Those tests had let the bug through. If one that passes before fails after, the tests notice the
number. If none does and a number moved by more than 0.1% in a test that passes on both sides, only the plugin notices.
Each side runs twice. Tests that hold a moved or a random number run 10 more times on each side with other seeds.
"""
import argparse
import datetime
import json
import os
import pathlib
import re
import shutil
import subprocess
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import hundred
from hundred import ARGS, HERE, find_tests, norm, numbers, sh
from moved import compare
from trial import ENV

LIST = json.loads((HERE / "known_bugs.json").read_text())["bugs"]
IMPORTS = {"scikit-bio": "skbio", "scikit-posthocs": "scikit_posthocs"}
EXTRA = {"xclim": ["pip", "filelock", "h5py", "pytest-xdist", "xdoctest", "pooch", "h5netcdf", "netcdf4", "matplotlib"], "photutils": ["pytest-astropy", "scikit-image", "matplotlib", "regions", "gwcs", "bottleneck", "shapely", "rasterio"],
         "pvlib": ["pytest-mock", "requests-mock", "pytest-rerunfailures", "numba", "statsmodels", "h5py", "ephem"], "statsmodels": ["matplotlib", "joblib"], "networkx": ["pandas", "numpy", "scipy", "matplotlib"], "scikit-bio": ["matplotlib", "responses"],
         "pygam": ["mock", "pandas"], "scikit-posthocs": ["matplotlib", "seaborn"], "pingouin": ["openpyxl", "mpmath"]}
DATA = {("xclim", 1838): {"XCLIM_TESTDATA_BRANCH": "v2023.12.14"}}  # the test files its own CI used that day; the default has moved since
ONE_BY_ONE = {("scikit-posthocs", 98), ("scikit-posthocs", 99), ("scikit-posthocs", 101), ("xclim", 1838)}  # their tests trip over each other when 3 workers share them
SIDES = {"before1": "before", "before2": "before", "after1": "after", "after2": "after"}


def prepare(b, d, log, row):
    """The package just before and just after its fix, each in its own environment with the libraries of that day. Returns what went wrong, if anything did."""
    git = d / "git"
    shutil.rmtree(git, ignore_errors=True)
    sh(["git", "init", "-q", git], log, 60)
    if sh(["git", "-C", git, "fetch", "-q", "--depth", "2", f"https://github.com/{b['repo']}", b["sha"]], log, 900):
        return "commit not reachable"
    parent = subprocess.run(["git", "-C", str(git), "rev-parse", f"{b['sha']}^1"], capture_output=True, text=True).stdout.strip()
    changed = subprocess.run(["git", "-C", str(git), "diff", "--name-only", parent, b["sha"]], capture_output=True, text=True).stdout.split()
    if not set(b["code"]) & set(changed):
        return "the fix is spread over several commits"
    row["parent"] = parent
    for side, commit in (("before", parent), ("after", b["sha"])):
        shutil.rmtree(d / f"src-{side}", ignore_errors=True)
        sh(["git", "-C", git, "worktree", "add", "-q", "--detach", "--force", d / f"src-{side}", commit], log, 300)
        toml = d / f"src-{side}/pyproject.toml"
        if toml.exists() and "README.rst" in toml.read_text() and not (d / f"src-{side}/README.rst").exists():  # statsmodels, for a few weeks
            (d / f"src-{side}/README.rst").write_text("")
    day = (datetime.date.fromisoformat(b["merged"]) + datetime.timedelta(days=1)).isoformat()
    # Both sides get the same libraries: what the version from before the fix gets, with what its tests ask for.
    env = {**ENV, "SETUPTOOLS_SCM_PRETEND_VERSION": "99.0", "GIT_TERMINAL_PROMPT": "0"}
    if sh(["uv", "venv", "-q", "--clear", "--python", "3.12", d / "before"], log, 120):
        return "no environment"
    extras = [m for m in ("test", "tests", "testing", "all") if re.search(rf"^{m}\s*=\s*\[", (d / "src-before/pyproject.toml").read_text() if (d / "src-before/pyproject.toml").exists() else "", re.M)][:1]
    fixed = ["pytest<9", "pytest-timeout", "pytest-xdist", "setuptools<81", "--constraint", HERE / "same.txt"] if day > "2025-09-01" else ["pytest<9", "pytest-timeout", "pytest-xdist", "setuptools<81"]
    more = [*EXTRA.get(b["package"], [])]
    for what in ([f"{d / 'src-before'}[{extras[0]}]", *more], [d / "src-before", *more], [d / "src-before"]) if extras else ([d / "src-before", *more], [d / "src-before"]):
        if sh(["uv", "pip", "install", "-q", "--python", d / "before/bin/python", "--exclude-newer", day, *fixed, *what], log, 2400, env=env) == 0:
            break
    else:
        return "does not install"
    frozen = subprocess.run(["uv", "pip", "freeze", "--python", str(d / "before/bin/python")], capture_output=True, text=True, env=ENV).stdout
    (d / "libraries.txt").write_text("".join(f"{ln}\n" for ln in frozen.splitlines() if " @ " not in ln and "==" in ln))
    if sh(["uv", "venv", "-q", "--clear", "--python", "3.12", d / "after"], log, 120) or sh(["uv", "pip", "install", "-q", "--python", d / "after/bin/python", "-r", d / "libraries.txt"], log, 1200) or \
       sh(["uv", "pip", "install", "-q", "--python", d / "after/bin/python", "--no-deps", "--exclude-newer", day, d / "src-after"], log, 2400, env=env):
        return "does not install"


def one(b, work):
    d = work / f"{norm(b['package'])}-{b['pr']}"
    done, log = d / "row.json", d / "log.txt"
    if done.exists():
        return json.loads(done.read_text())
    d.mkdir(parents=True, exist_ok=True)
    row = {k: b[k] for k in ("package", "pr", "merged", "sha", "entry")}
    name = IMPORTS.get(b["package"], b["package"])

    def finish(status, **more):
        row.update(status=status, **more)
        done.write_text(json.dumps(row, indent=1))
        for x in d.iterdir():
            if x.is_dir():
                shutil.rmtree(x, ignore_errors=True)
        return row
    if (wrong := prepare(b, d, log, row)):
        return finish(wrong)
    sites = {s: next((d / s / "lib").glob("python*/site-packages")) for s in ("before", "after")}
    src = d / "src-before"
    tests = find_tests({"name": b["package"]}, src)
    if not tests:
        return finish("no tests")
    inside = next((x for x in (src / name, src / "src" / name) if x.exists() and any(x.rglob("test_*.py"))), None)
    if inside:  # the tests from before the fix, over whatever tests each side came with
        for s in sites.values():
            for f in [*(s / name).rglob("*")]:
                if f.is_file() and "tests" in f.relative_to(s).parts:
                    f.unlink()
            for f in inside.rglob("*"):
                if f.is_file() and ("tests" in f.relative_to(inside).parts or f.name == "conftest.py"):
                    to = s / name / f.relative_to(inside)
                    to.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, to)
    else:
        for top in (src / name, src / "src" / name):
            if top.exists():
                top.rename(top.with_name(f"_{name}_source"))

    def run(tag, *more, seconds=3000):
        side = SIDES.get(tag, tag.split("-")[0])
        cwd = d / f"cwd-{tag}"
        if inside:
            cwd.mkdir(exist_ok=True)
            at = [sites[side] / name, f"--rootdir={sites[side] / name}"]
        else:
            shutil.copytree(src, cwd, symlinks=True, ignore=shutil.ignore_patterns(".git", "__pycache__"), ignore_dangling_symlinks=True, dirs_exist_ok=True)
            at = [tests]
        for x in ("home", "tmp"):
            (d / f"{x}-{tag}").mkdir(exist_ok=True)
        e = {**ENV, "PYTHONPATH": str(HERE), "XDG_CACHE_HOME": str(d / f"cache-{tag}"), "MPLBACKEND": "agg", "MPLCONFIGDIR": str(d / f"mpl-{tag}"), "NUMBA_CACHE_DIR": str(d / f"numba-{tag}"), "TMPDIR": str(d / f"tmp-{tag}"), "HOME": str(d / f"home-{tag}"), **DATA.get((b["package"], b["pr"]), {}),
             "PATH": f"{d / side / 'bin'}:{ENV['PATH']}"}
        steady = ["--hypothesis-seed", "0"] if list(sites[side].glob("hypothesis-*.dist-info")) else []
        code = sh([d / side / "bin/python", "-m", "pytest", *at, *ARGS, *steady, *(["-n", "0"] if (b["package"], b["pr"]) in ONE_BY_ONE else ["-n", "3", "--dist", "loadfile"]), *more, "--moved-out", d / f"{tag}.npz"], d / f"{tag}.log", seconds, cwd=cwd, env=e)
        shutil.rmtree(cwd, ignore_errors=True)
        return code
    start = time.time()
    with ThreadPoolExecutor(2) as ex:
        row["exit"] = list(ex.map(run, SIDES))
    files = [d / f"{t}.npz" for t in ("before1", "after1", "before2", "after2")]
    if not all(f.exists() for f in files):
        return finish("tests did not run")
    r = compare(*files)
    draws = {"old": [], "new": []}
    if r["rerun"]:
        (d / "rerun.txt").write_text("".join(f"{t}\n" for t in r["rerun"]))
        jobs = [(s, i) for i in range(1, hundred.DRAWS + 1) for s in ("before", "after")]
        with ThreadPoolExecutor(2) as ex:
            list(ex.map(lambda j: run(f"{j[0]}-seed{j[1]}", "--moved-only", d / "rerun.txt", "--moved-seed", j[1], seconds=1500), jobs))
        draws = {"old": sorted(d.glob("before-seed*.npz")), "new": sorted(d.glob("after-seed*.npz"))}
        r = compare(*files, draws["old"], draws["new"])
    row.update(green=r["green_tests"], compared=r["comparisons"], newly_failing=len(r["newly_failing"]), **numbers(r, draws))
    row["minutes"] = round((time.time() - start) / 60, 1)
    moved = bool(row["moved_tests"] or row["shifted_tests"])
    row["seen_by"] = "tests" if r["newly_failing"] else "plugin" if moved else "neither"
    row["plugin_too"] = moved
    return finish("ran" if r["green_tests"] >= 10 else "too few tests pass")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work", type=pathlib.Path)
    ap.add_argument("--only")
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    a.work = a.work.resolve()
    a.work.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("GIT_TERMINAL_PROMPT", "0")
    todo = [b for b in LIST if not a.only or b["package"] in a.only.split(",") or f"{b['package']}#{b['pr']}" in a.only.split(",")]

    def safe(b):
        try:
            r = one(b, a.work)
        except Exception as e:
            (a.work / f"{norm(b['package'])}-{b['pr']}" / "error.txt").write_text(traceback.format_exc())
            r = {**b, "status": f"harness error {type(e).__name__}: {str(e)[:150]}"}
        print(f"{time.strftime('%H:%M')} {b['package']}#{b['pr']} {r['status']} | seen by {r.get('seen_by', '')} | green {r.get('green', '')} compared {r.get('compared', '')} failing {r.get('newly_failing', '')} moved {len(set(r.get('moved_tests', [])) | set(r.get('shifted_tests', [])))} min {r.get('minutes', '')}", flush=True)
        return r
    with ThreadPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(safe, todo))
    if not a.only:
        (a.work / "known_bugs_results.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
