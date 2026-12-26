"""The trial, on 100 packages: do numbers move when only the libraries underneath change?

    python hundred.py WORKDIR [--jobs 5] [--want 100] [--only a,b]

The rule for which packages, fixed before the first run (packages.json is its output, choose.py makes it):
  1. The 24 of the first trial, then PyPI's most downloaded packages in download order (the public top 15,000 of December 1, 2026).
  2. The package says it is for scientists (both PyPI labels: "Topic :: Scientific/Engineering" and "Intended Audience ::
     Science/Research") and needs numpy, scipy or pandas to run. Packages also labelled "Artificial Intelligence" are left out:
     most of them run large models. So are the libraries that this trial updates.
  3. Down the list until WANT packages have given at least 10 numbers to compare, in at least 10 tests that passed before and after.
     Every package tried is listed, with the reason if it dropped out.
Each package stays at its last release before OLD. Only what is installed under it changes: what pip would have picked on OLD, and
what it would pick on NEW. Python 3.12. Its own tests, as they were at that release, run twice on each side. Then the tests that
hold a random or a moved number run 10 more times on each side with other random seeds.

With --next it asks about the future instead: each package at its newest release, before and after the test releases in COMING are put
in, with anything new that they require, and nothing else changes. Same list, same order. numpy stays put where numba is installed, because numba refuses a numpy it
doesn't know.

Two dry runs came first, on December 25, 2026, and both were thrown away. They showed faults in the plugin and in this file, a reviewer found
more, and after the last fix everything was run again from the start. What changed: the plugin measures each number against itself and judges
random answers entry by entry, a line that ran a different number of times is listed apart, hypothesis (it makes up test cases) stays at one version with a fixed seed, the plugin that shuffles tests is
off, and the runs with other seeds start the same way as the first ones. The rule for picking packages stayed as it was.
After the run, two changes to how the recordings are read: a random answer needs 10 draws a side to be judged, the number its odds are worked
out for (it was 8), and a line that ran a different number of times is always listed. All recordings were counted again with that code. The same 68 tests
are flagged. 799 random answers can't be judged, where it was 746.

Test requirements are found the same way for every package: what the project itself lists for testing, then any library that a test
file fails to import, if it is among the 15,000. The first 24 keep the hand-made list of the first trial.
"""
import argparse
import json
import pathlib
import re
import shutil
import subprocess
import time
import tomllib
import traceback
from concurrent.futures import ThreadPoolExecutor

from moved import REPORT, compare, name as label
from trial import ENV, HERE, OLD, PACKAGES

NEW = "2026-12-25"
DRAWS = 10
COMING = {"numpy": "2.6.0rc1", "scipy": "2.0.0rc1", "astropy": "8.1.0rc2"}  # out as test releases on December 25, 2026
AHEAD = False  # --next
LIBRARIES = ("numpy", "scipy", "pandas", "scikit-learn", "astropy", "xarray", "numba", "statsmodels", "matplotlib")
IMPORT_NAMES = {"yaml": "pyyaml", "PIL": "pillow", "sklearn": "scikit-learn", "skimage": "scikit-image", "cv2": "opencv-python-headless", "bs4": "beautifulsoup4", "dateutil": "python-dateutil",
                "attr": "attrs", "Bio": "biopython", "osgeo": "", "skbio": "scikit-bio", "serial": "pyserial", "git": "gitpython", "pkg_resources": "setuptools", "OpenGL": "pyopengl", "shapefile": "pyshp",
                "pytest_cases": "pytest-cases", "tables": "tables", "netCDF4": "netcdf4", "ruamel": "ruamel.yaml", "igraph": "igraph", "nose": "", "mpl_toolkits": "matplotlib", "zmq": "pyzmq", "jose": "", "test": "", "tests": ""}
ARGS = ["-q", "-p", "pytest_moved", "-p", "no:cacheprovider", "-p", "no:randomly", "-o", "required_plugins=", "-o", "enable_assertion_pass_hook=true", "-o", "xfail_strict=false", "-o", "addopts=",
        "--continue-on-collection-errors", "-W", "ignore", "--timeout", "120", "--tb", "line"]


def sh(cmd, log, timeout, cwd=None, env=None):
    with open(log, "a") as fh:
        fh.write(f"\n$ {' '.join(map(str, cmd))[:3000]}\n")
        fh.flush()
        try:
            return subprocess.run(list(map(str, cmd)), stdout=fh, stderr=subprocess.STDOUT, timeout=timeout, cwd=cwd, env=env or ENV, stdin=subprocess.DEVNULL).returncode
        except subprocess.TimeoutExpired:
            return "timeout"


def norm(s):
    return re.sub(r"[-_.]+", "-", s).lower()


def fetch(p, src, log):
    """The project's repository at the release's tag."""
    if not p["repo"]:
        return "no public repository named on PyPI"
    url, v = f"https://github.com/{p['repo']}", p["version"]
    r = subprocess.run(["git", "ls-remote", "--tags", "--refs", url], capture_output=True, text=True, timeout=120, env={**ENV, "GIT_TERMINAL_PROMPT": "0"})
    if r.returncode:
        return "repository not reachable"
    tags = [ln.split("refs/tags/")[1] for ln in r.stdout.splitlines() if "refs/tags/" in ln]
    def bare(t):  # "release_1_4_2", "V1.4.2", "shapely-1.4.2" all say 1.4.2
        t = re.sub(rf"^({re.escape(p['name'])}|{re.escape(p['repo'].split('/')[1])}|python|release|rel|version|ver|py|v)[-_/. ]*", "", t, flags=re.I)
        return re.sub(r"^v(?=\d)", "", t, flags=re.I).replace("_", ".").replace("-", ".")
    for want in (v, v.split(".post")[0], re.sub(r"(\.0)+$", "", v)):
        best = sorted((t for t in tags if want in (bare(t), bare(bare(t)))), key=len) or [t for t in tags if norm(t) == norm(f"{p['name']}-{want.replace('.', '')}")]
        if best:
            code = sh(["git", "clone", "-q", "--depth", "1", "--branch", best[0], url, src], log, 600, env={**ENV, "GIT_TERMINAL_PROMPT": "0", "GIT_LFS_SKIP_SMUDGE": "1"})
            return None if code == 0 else "clone failed"
    return "no tag for this release"


def find_tests(p, src):
    """The folder that holds the most test files, leaving out examples, benchmarks and copies of other projects."""
    count = {}
    for f in src.rglob("*.py"):
        parts = f.relative_to(src).parts
        if any(x in ("examples", "benchmarks", "docs", "doc", "vendor", "third_party", "external", "node_modules", "build") for x in parts[:-1]) or not re.match(r"test_.*|.*_test\.py$", f.name):
            continue
        top = next((i for i, x in enumerate(parts[:-1]) if x in ("tests", "test")), None)
        key = "/".join(parts[:top + 1]) if top is not None and top <= 2 else parts[0] if len(parts) > 1 else "."
        count[key] = count.get(key, 0) + 1
    if not count:
        return None
    best = max(count, key=count.get)
    # many small folders inside the package itself: take the whole package
    package = {}
    for k, n in count.items():
        package[k.split("/")[0]] = package.get(k.split("/")[0], 0) + n
    whole = max(package, key=package.get)
    return whole if package[whole] > 1.5 * count[best] and whole not in ("src", "python") else best


def wanted(p, src):
    """What the project says its tests need: extras on PyPI, dependency groups and requirement files in the repository."""
    extras = sorted({m[1] for r in p["requires"] for m in re.finditer(r"extra == ['\"]([^'\"]+)['\"]", r)})
    pick = [e for e in extras if norm(e) in ("test", "tests", "testing", "all-tests", "test-extras", "tests-extra")] or [e for e in extras if norm(e) in ("dev", "develop", "development")]
    groups = []
    try:
        found = tomllib.loads((src / "pyproject.toml").read_text()).get("dependency-groups", {})
        groups = [g for g in found if norm(g) in ("test", "tests", "testing")] or [g for g in found if norm(g) == "dev"]
    except (OSError, tomllib.TOMLDecodeError):
        pass
    files = [f for pat in ("*requirements*test*.txt", "*test*requirements*.txt", "requirements/*test*.txt", "tests/requirements*.txt", "requirements*dev*.txt") for f in sorted(src.glob(pat))][:2]
    base = f"{p['name']}[{','.join(pick)}]=={p['version']}" if pick else f"{p['name']}=={p['version']}"
    group = [x for g in groups for x in ("--group", f"{src / 'pyproject.toml'}:{g}")]
    reqs = [x for f in files for x in ("-r", f)]
    plain = f"{p['name']}=={p['version']}"
    tries = [[base, *group, *reqs], [base, *group], [base, *reqs], [base], [plain]]
    return [t for i, t in enumerate(tries) if t not in tries[:i]]


def install(d, env, what, log):
    if sh(["uv", "venv", "-q", "--clear", "--python", "3.12", d / env], log, 120):
        return False
    return sh(["uv", "pip", "install", "-q", "--python", d / env / "bin/python", "--exclude-newer", date(env), "--constraint", HERE / "same.txt", "pytest==8.4.1", "pytest-timeout", "setuptools<81", *what], log, 1200) == 0


def date(env):
    return OLD if env == "old" and not AHEAD else NEW


def frozen(d, env):
    out = subprocess.run(["uv", "pip", "freeze", "--python", str(d / env / "bin/python")], capture_output=True, text=True, env=ENV).stdout
    (d / f"{env}.freeze.txt").write_text(out)
    return {norm(a): b for a, b in (ln.split("==") for ln in out.splitlines() if "==" in ln)}


def step_ahead(d, log):
    """Put the test releases into the second setup. False if that can't be done."""
    have = frozen(d, "new")
    put = [f"{k}=={v}" for k, v in COMING.items() if k in have and not (k == "numpy" and "numba" in have)]
    # Without --no-deps, so that a requirement the last release didn't have comes along: astropy 8.1 needs configobj. What is there already and new enough stays.
    return bool(put) and sh(["uv", "pip", "install", "-q", "--exclude-newer", NEW, "--constraint", HERE / "same.txt", "--python", d / "new/bin/python", *put], log, 600) == 0


def numbers(r, draws):
    """What a comparison says, as it goes into a package's row."""
    verdicts = [v for v, _ in r["drawn"].values()]
    moved = [(s, k) for s, k, *_ in r["moved"] if s > REPORT]
    shifted = [(v[1], k) for k, v in r["drawn"].items() if v[0] == "moved"]
    return dict(rerun=len(r["rerun"]), draws=[len(draws["old"]), len(draws["new"])], drawn={v: verdicts.count(v) for v in ("inside", "small", "moved", "unjudged")}, reordered=len({k[0] for _, k, *_ in r["reordered"]}),
               near_zero=len(r["near_zero"]), gone=len(r["gone"]), recount=len(r["recount"]), unreadable=len(r["unreadable"]), not_kept=r["not_kept"],
               moved_tests=sorted({k[0] for _, k in moved}), shifted_tests=sorted({k[0] for _, k in shifted}), undecided_tests=sorted({k[0] for s, k in r["undecided"] if s > REPORT}), moved=[[s if s < 1e300 else "new", label(k)] for s, k in moved[:200]], shifted=[[s, label(k)] for s, k in shifted[:200]],
               reordered_tests=sorted({k[0] for _, k, *_ in r["reordered"]})[:200], failing_now=r["newly_failing"][:400])


def one(p, work, limit):
    d = work / norm(p["name"])
    d.mkdir(parents=True, exist_ok=True)
    done, log = d / "row.json", d / "log.txt"
    if done.exists():
        return json.loads(done.read_text())
    row = {k: p[k] for k in ("name", "version", "released", "downloads", "field")}
    src = d / "src"
    hand = p.get("hand")

    def finish(status, **more):
        row.update(status=status, **more)
        done.write_text(json.dumps(row, indent=1))
        shutil.rmtree(src, ignore_errors=True)
        for x in d.glob("src-*"):
            shutil.rmtree(x, ignore_errors=True)
        if not row.get("keep"):
            for x in ("old", "new", "cache"):
                shutil.rmtree(d / x, ignore_errors=True)
        for x in [*d.glob("home-*"), *d.glob("tmp-*"), *d.glob("mpl-*"), *d.glob("numba-*")]:
            shutil.rmtree(x, ignore_errors=True)
        return row
    shutil.rmtree(src, ignore_errors=True)
    inside = hand and not hand["tests"]
    if not inside:
        why = fetch(p, src, log)
        if why:
            return finish(why)
    tests = None if inside else hand["tests"] if hand else find_tests(p, src)
    if not inside and not tests:
        return finish("no tests in the repository")
    tries = [[f"{p['name']}=={p['version']}", *hand["extra"]]] if hand else wanted(p, src)
    use = next((t for t in tries if install(d, "old", t, log) and install(d, "new", t, log)), None)
    if use is None:
        return finish("does not install on both sides")
    if not inside:  # test the installed package, not the source tree beside the tests
        for top in [*src.iterdir(), *(src / "src").glob("*"), *(src / "python").glob("*")]:
            rel = str(top.relative_to(src))
            if (top / "__init__.py").exists() and top.name not in ("tests", "test") and not f"{tests}/".startswith(f"{rel}/"):
                top.rename(top.with_name(f"_{top.name}_source"))

    def folder(env):
        return next((d / env / "lib").glob("python*/site-packages"))

    if not inside:  # tests that sit inside the package's own folder run against that folder, completed from the installed package
        parts = tests.split("/")
        paths = ["/".join(parts[:i + 1]) for i in range(len(parts))]
        at = next((x for x in paths if (src / x / "__init__.py").exists() and x.split("/")[-1] not in ("tests", "test")), None)
        if at and (folder("old") / at.split("/")[-1]).exists():
            row["laid_over"] = at
    env_of = {"old1": "old", "old2": "old", "new": "new", "new2": "new"}

    def place(tag, env):
        """A folder of its own for one run: some suites write files where they run."""
        cwd = d / f"src-{tag}"
        shutil.rmtree(cwd, ignore_errors=True)
        if inside:
            cwd.mkdir()
            return cwd
        shutil.copytree(src, cwd, symlinks=True, ignore=shutil.ignore_patterns(".git", "__pycache__"), ignore_dangling_symlinks=True)
        top = row.get("laid_over")
        if top:  # compiled parts come from the installed package, tests from the repository
            installed = folder(env) / top.split("/")[-1]
            for f in installed.rglob("*"):
                to = cwd / top / f.relative_to(installed)
                if f.is_file() and f.suffix in (".so", ".dylib", ".pyd") or f.is_file() and not to.exists() and "__pycache__" not in f.parts:
                    to.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, to)
        return cwd

    def pytest(tag, env, cwd, target, *more, seconds=limit):
        for x in ("home", "tmp"):
            (d / f"{x}-{tag}").mkdir(exist_ok=True)
        e = {**ENV, "PYTHONPATH": str(HERE), "XDG_CACHE_HOME": str(d / "cache"), "MPLCONFIGDIR": str(d / f"mpl-{tag}"), "NUMBA_CACHE_DIR": str(d / f"numba-{env}"), "TMPDIR": str(d / f"tmp-{tag}"),
             "HOME": str(d / f"home-{tag}"), "PATH": f"{d / env / 'bin'}:{ENV['PATH']}"}
        steady = ["--hypothesis-seed", "0"] if list(folder(env).glob("hypothesis-*.dist-info")) else []
        return sh([d / env / "bin/python", "-m", "pytest", *target, *ARGS, *steady, *more], d / f"{tag}.log", seconds, cwd=cwd, env=e)

    def target(env):
        if not inside:
            return [tests]
        at = folder(env) / {"scikit-bio": "skbio"}.get(p["name"], p["name"].replace("-", "_"))
        return [at, f"--rootdir={at}"]

    # Libraries that test files import and the project forgot to list. Only names among the 15,000, never a guess.
    known = set(json.loads((HERE / "known.json").read_text()))
    added = []
    for turn in range(0 if hand else 5):
        def collect(env):
            (d / f"collect-{env}.log").unlink(missing_ok=True)
            pytest(f"collect-{env}", env, place(f"collect-{env}", env), target(env), "--collect-only", seconds=600)
            return (d / f"collect-{env}.log").read_text(errors="replace")
        with ThreadPoolExecutor(2) as ex:
            text = "\n".join(ex.map(collect, ("old", "new")))
        missing = {m.split(".")[0] for m in re.findall(r"No module named '([\w.]+)'", text)}
        need = sorted({IMPORT_NAMES.get(m, m) for m in missing} & known | {IMPORT_NAMES[m] for m in missing if IMPORT_NAMES.get(m)})
        need = [n for n in need if norm(n) not in map(norm, added) and norm(n) != norm(p["name"])]
        if not need:
            break
        for n in need:  # one by one, so a library that does not install costs only itself
            if all(sh(["uv", "pip", "install", "-q", "--python", d / e / "bin/python", "--exclude-newer", date(e), "--constraint", HERE / "same.txt", f"{p['name']}=={p['version']}", n], log, 600) == 0 for e in ("old", "new")):
                added.append(n)
            else:
                known.discard(n)
    row["added"] = added
    if AHEAD and not step_ahead(d, log):
        return finish("none of the test releases fits")
    versions = {env: frozen(d, env) for env in ("old", "new")}
    if any(versions[e].get(norm(p["name"])) != p["version"] for e in ("old", "new")):
        return finish("the package's own version did not stay put")
    row["changed"] = {k: [versions["old"].get(k), versions["new"].get(k)] for k in LIBRARIES if k in versions["new"] and versions["old"].get(k) != versions["new"].get(k)}
    row["others_changed"] = sum(versions["old"].get(k) != v for k, v in versions["new"].items()) - len(row["changed"])
    start = time.time()

    def full(tag):
        return pytest(tag, env_of[tag], place(tag, env_of[tag]), target(env_of[tag]), "--moved-out", d / f"{tag}.npz")
    with ThreadPoolExecutor(4) as ex:
        row["exit"] = list(ex.map(full, env_of))
    row["minutes"] = round((time.time() - start) / 60, 1)
    files = {t: d / f"{t}.npz" for t in env_of}
    if not all(f.exists() for f in files.values()):
        return finish("tests did not finish in time" if "timeout" in row["exit"] else "tests did not start")
    r = compare(files["old1"], files["new"], files["old2"], files["new2"])
    row.update(green=r["green_tests"], compared=r["comparisons"], random=r["random_left_out"], newly_failing=len(r["newly_failing"]))
    if r["green_tests"] < 10 or r["comparisons"] < 10:
        return finish("too little to compare")
    draws = {"old": [], "new": []}
    if r["rerun"]:
        (d / "rerun.txt").write_text("".join(f"{t}\n" for t in r["rerun"] if "\n" not in t))
        start = time.time()

        def draw(job):
            i, env = job
            tag = f"{env}-seed{i}"
            pytest(tag, env, place(tag, env), target(env), "--moved-only", d / "rerun.txt", "--moved-seed", i, "--moved-out", d / f"{tag}.npz", seconds=1800)
            shutil.rmtree(d / f"src-{tag}", ignore_errors=True)
            return env, d / f"{tag}.npz"
        with ThreadPoolExecutor(4) as ex:
            for env, f in ex.map(draw, [(i, env) for i in range(1, DRAWS + 1) for env in ("old", "new")]):
                if f.exists():
                    draws[env].append(f)
        row["minutes_seeds"] = round((time.time() - start) / 60, 1)
        r = compare(files["old1"], files["new"], files["old2"], files["new2"], draws["old"], draws["new"])
    row.update(numbers(r, draws))
    row["keep"] = bool(row["moved_tests"] or row["shifted_tests"] or row["reordered"])
    return finish("ran")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work", type=pathlib.Path)
    ap.add_argument("--only")
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--want", type=int, default=100)
    ap.add_argument("--limit", type=int, default=3600)
    ap.add_argument("--next", action="store_true", help="today's libraries against the test releases in COMING")
    a = ap.parse_args()
    global AHEAD
    AHEAD = a.next
    a.work = a.work.resolve()
    a.work.mkdir(parents=True, exist_ok=True)
    todo = json.loads((HERE / "packages.json").read_text())
    hand = {n.lower(): {"tests": t, "extra": e} for n, _, _, t, e in PACKAGES}
    for p in todo:
        if a.next:
            p["version"], p["released"] = p["newest"]
        if p["first"]:
            p["hand"] = hand[p["name"].lower()]
    if a.only:
        todo = [p for p in todo if p["name"].lower() in a.only.lower().split(",")]
    have = []

    def safe(p):
        if len(have) >= a.want and not a.only and not (a.work / norm(p["name"]) / "row.json").exists():
            return None
        try:
            r = one(p, a.work, a.limit)
        except Exception as e:
            (a.work / norm(p["name"]) / "error.txt").write_text(traceback.format_exc())
            r = {"name": p["name"], "status": f"harness error {type(e).__name__}: {str(e)[:200]}"}
        if r["status"] == "ran":
            have.append(p["name"])
        print(f"{time.strftime('%H:%M')} {len(have):3} {r['name']:22} {r['status'][:46]:46} green {r.get('green', '')} compared {r.get('compared', '')} moved {len(r.get('moved_tests', []))} random {r.get('drawn', '')} failing {r.get('newly_failing', '')} min {r.get('minutes', '')}+{r.get('minutes_seeds', '')}", flush=True)
        return r
    with ThreadPoolExecutor(a.jobs) as ex:
        rows = [r for r in ex.map(safe, todo) if r]
    if not a.only:
        (a.work / "hundred.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
