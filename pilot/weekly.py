"""The six packages where a number moved, stepped forward one week at a time: when would a weekly run have said something?

    python weekly.py WORKDIR --from TRIALDIR [--only a,b] [--jobs 12]

TRIALDIR is where trial.py ran. The package itself stays at the version used there. Every Monday from 2025-09-01 gets the libraries pip would have chosen that day, and
the package's whole test suite runs once. Two weeks with the same libraries share a run. Each run is compared with the one before it.
Where a number moved by more than 0.1%, both of those weeks run a second time, so that a random number isn't counted as a move.

Changed after the first pass on 2026-12-24: a test that failed the week before is compared with the last week it passed. The first pass
missed a wrong error bar in pastas that way, because its test was broken from January to October and came back green with the wrong number.
"""
import argparse
import datetime as dt
import json
import pathlib
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from moved import compare, load, name as label  # noqa: E402
from trial import ENV, HERE, PACKAGES, sh  # noqa: E402

SIX = ("lifelines", "pastas", "photutils", "umap-learn", "arviz", "networkx")
FIRST, LAST = dt.date(2025, 9, 1), dt.date(2026, 12, 21)
WEEKS = [str(FIRST + dt.timedelta(7 * i)) for i in range((LAST - FIRST).days // 7 + 1)]


def setup(pkg, version, d, week):
    env = d / week / "env"
    if not (d / week / "ok").exists():
        (d / week).mkdir(parents=True, exist_ok=True)
        log = d / week / "setup.log"
        if sh(["uv", "venv", "-q", "--clear", "--python", "3.12", env], log, 300) or sh(["uv", "pip", "install", "-q", "--python", env / "bin/python", "--exclude-newer", week, f"{pkg[0]}=={version}",
                                                                                           "pytest==8.4.1", "pytest-timeout", "setuptools<81", *pkg[4]], log, 1200):
            return week, None
        (d / week / "ok").touch()
    return week, subprocess.run(["uv", "pip", "freeze", "--python", str(env / "bin/python")], capture_output=True, text=True, env=ENV, check=True).stdout


def suite(pkg, src, d, week, turn):
    out, work, env = d / week / f"{turn}.npz", d / week / f"work{turn}", d / week / "env"
    if out.exists():
        return
    shutil.rmtree(work, ignore_errors=True)
    (work / "home").mkdir(parents=True)
    (work / "tmp").mkdir()
    inside = next((env / "lib").glob("python*/site-packages")) / pkg[0].replace("-", "_")
    target, cwd = [inside, f"--rootdir={inside}"], work / "tmp"
    if pkg[3]:
        target, cwd = [pkg[3]], work / "src"
        shutil.copytree(src, cwd, symlinks=True, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    e = {**ENV, "PYTHONPATH": str(HERE), "HOME": str(work / "home"), "TMPDIR": str(work / "tmp"), "XDG_CACHE_HOME": str(work / "home/cache"), "MPLCONFIGDIR": str(work / "home/mpl"),
         "NUMBA_CACHE_DIR": str(work / "home/numba"), "PATH": f"{env / 'bin'}:{ENV['PATH']}"}
    sh([env / "bin/python", "-m", "pytest", *target, "-q", "-p", "pytest_moved", "-p", "no:cacheprovider", "-o", "enable_assertion_pass_hook=true", "-o", "xfail_strict=false", "-o", "addopts=",
        "--continue-on-collection-errors", "-W", "ignore", "--timeout", "120", "--tb", "line", "--moved-out", out], d / week / f"{turn}.log", 3000, cwd=cwd, env=e)
    shutil.rmtree(work, ignore_errors=True)


def big(r):
    return [(s, k) for s, k, *_ in r["moved"] if s > 1e-3]


def came_back(weeks, rec, i):
    """Tests that pass in week i and didn't the week before, by the last week each of them did pass."""
    now, before = (load(rec(weeks[j], 1))[0] for j in (i, i - 1))
    left = {t for t, o in now.items() if o == "passed" and before.get(t) != "passed"}
    groups = {}
    for j in range(i - 2, -1, -1):
        if not left:
            break
        there = {t for t, o in load(rec(weeks[j], 1))[0].items() if o == "passed"} & left
        if there:
            groups[weeks[j]] = there
            left -= there
    return groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work", type=pathlib.Path)
    ap.add_argument("--from", dest="trial", type=pathlib.Path, required=True)
    ap.add_argument("--only")
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    a.work, a.trial = a.work.resolve(), a.trial.resolve()
    pool, result = ThreadPoolExecutor(a.jobs), {}
    chosen = {p[0]: p for p in PACKAGES if p[0] in (a.only.split(",") if a.only else SIX)}
    version = {n: json.loads((a.trial / n / "row.json").read_text())["version"] for n in chosen}
    frozen = {n: [pool.submit(setup, p, version[n], a.work / n, w) for w in WEEKS] for n, p in chosen.items()}
    steps = {}
    for n in chosen:
        steps[n], last = [], None
        for week, text in (f.result() for f in frozen[n]):
            if text is None:
                print(n, week, "does not install", flush=True)
            elif text != last:
                steps[n].append((week, text))
                last = text
        print(n, version[n], "different setups:", len(steps[n]), "of", len(WEEKS), "weeks", flush=True)

    def run(n, week, turn):
        suite(chosen[n], a.trial / n / "src", a.work / n, week, turn)
    list(pool.map(lambda j: run(*j), [(n, w, 1) for n in chosen for w, _ in steps[n]]))
    print("every week has run once", flush=True)

    def rec(n, week, turn):
        f = a.work / n / week / f"{turn}.npz"
        return str(f) if f.exists() else None
    pairs = [(n, x, y) for n in chosen for x, y in zip(steps[n], steps[n][1:]) if rec(n, x[0], 1) and rec(n, y[0], 1)]
    again = {(n, w, 2) for n, x, y in pairs if big(compare(rec(n, x[0], 1), rec(n, y[0], 1))) for w in (x[0], y[0])}
    back = {}
    for n in chosen:
        weeks = [w for w, _ in steps[n] if rec(n, w, 1)]
        for i in range(1, len(weeks)):
            for w0, tests in came_back(weeks, lambda w, turn, n=n: rec(n, w, turn), i).items():
                back.setdefault((n, weeks[i]), []).append((w0, tests))
                if any(k[0] in tests for _, k in big(compare(rec(n, w0, 1), rec(n, weeks[i], 1)))):
                    again |= {(n, w0, 2), (n, weeks[i], 2)}
    print("second runs:", len(again), flush=True)
    list(pool.map(lambda j: run(*j), sorted(again)))
    for n, (w0, t0), (w1, t1) in pairs:
        r = compare(rec(n, w0, 1), rec(n, w1, 1), rec(n, w0, 2), rec(n, w1, 2))
        old, new = (dict(x.split("==") for x in t.splitlines() if "==" in x) for t in (t0, t1))
        result.setdefault(n, []).append({"week": w1, "since": w0, "changed": {k: [old.get(k), new.get(k)] for k in sorted(old.keys() | new.keys()) if old.get(k) != new.get(k)}, "pass_both": r["green_tests"], "compared": r["comparisons"],
                                         "now_fail": r["newly_failing"][:60], "now_fail_count": len(r["newly_failing"]), "reordered": sorted({k[0] for _, k, *_ in r["reordered"]}), "moved": [[s if s < float("inf") else "new", label(k)] for s, k in big(r)],
                                         **{x: [label(k) for k in r[x]] for x in ("gone", "unreadable", "near_zero")}, "random": r["random_left_out"],
                                         "passed": sum(o == "passed" for o in load(rec(n, w1, 1))[0].values()), "came_back": sum(len(t) for _, t in back.get((n, w1), [])),
                                         "came_back_moved": [[s if s < float("inf") else "new", label(k), w] for w, tests in back.get((n, w1), []) for s, k in big(compare(rec(n, w, 1), rec(n, w1, 1), rec(n, w, 2), rec(n, w1, 2))) if k[0] in tests]})
    (a.work / "weekly.json").write_text(json.dumps(result, indent=1))
    for n, rows in result.items():
        print(f"\n{n}: {len(rows)} steps, {sum(bool(r['moved']) for r in rows)} with a move above 0.1%, {sum(bool(r['came_back_moved']) for r in rows)} where a test came back with a moved number, {sum(bool(r['now_fail_count']) for r in rows)} with a newly failing test")
        for r in rows:
            if r["moved"] or r["now_fail_count"] or r["reordered"] or r["came_back"]:
                print("  ", r["week"], "moved in", len({m[1].split('|')[0] for m in r["moved"]}), "tests, largest", r["moved"][0][0] if r["moved"] else "-", "| reordered", len(r["reordered"]), "| now fail", r["now_fail_count"], "| came back", r["came_back"], "moved in", len({m[1].split('|')[0] for m in r["came_back_moved"]}),
                      "|", ", ".join(f"{k} {v[0]}>{v[1]}" for k, v in r["changed"].items() if k in ("numpy", "scipy", "pandas", "astropy", "photutils", "numba", "scikit-learn", "matplotlib", "xarray", "pynndescent", "statsmodels", "networkx", "llvmlite")))


if __name__ == "__main__":
    main()
