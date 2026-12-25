"""Plant small wrong changes in a research package and see what notices: its own tests, or the numbers they compute.

    python mutate.py WORKDIR --only emcee,pvlib [--per 40] [--jobs 12]

Uses the environments and first recordings made by trial.py. For each package: find the lines its tests run, pick `--per`
changes at random (fixed seed) among those lines, make one change at a time in a copy of the installed package, and run the
package's own tests. Outcomes: "tests" (a test that passed now fails), "numbers" (every test still passes, a number moved by
more than one part in a million), "nothing". Changes that make the suite hang past the limit count as "tests".
Each package also gets 5 runs with nothing planted, as a control: any that is not "nothing" is a fault in this script.
Every run has its own copy of the source folder, because some suites write files where they run.
Files whose path contains test, plot, data, vis or version are left out, as are lines that raise, warn, log or assert.
"""
import argparse
import ast
import json
import os
import pathlib
import random
import shutil
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from trial import ENV, HERE, PACKAGES

IMPORT = {"scikit-bio": "skbio", "scikit-posthocs": "scikit_posthocs", "umap-learn": "umap", "MetPy": "metpy"}
SWAP = {ast.Add: ("+", "-"), ast.Sub: ("-", "+"), ast.Mult: ("*", "/"), ast.Div: ("/", "*")}
COMPARE = {ast.Lt: ("<", "<="), ast.LtE: ("<=", "<"), ast.Gt: (">", ">="), ast.GtE: (">=", ">")}
SKIP_FILE = ("test", "plot", "data", "vis", "version", "conftest", "setup", "compat", "_backends")
SKIP_LINE = ("raise ", "warn", "log.", "logger", "assert ", "print(", "__version__", "deprecat")


def sites(path, covered):
    text = path.read_text()
    lines = text.splitlines(keepends=True)
    starts = [0]
    for ln in lines:
        starts.append(starts[-1] + len(ln.encode()))
    raw = text.encode()

    def at(line, col):
        return starts[line - 1] + col
    out = []
    tree = ast.parse(text)
    inside = set()
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for stmt in fn.body:
                inside.update(range(stmt.lineno, stmt.end_lineno + 1))
    for node in ast.walk(tree):
        line = getattr(node, "lineno", None)
        if line is None or line not in covered or line not in inside or any(s in lines[line - 1].lower() for s in SKIP_LINE):
            continue
        if isinstance(node, ast.Constant) and type(node.value) is float and node.value not in (0.0,):
            a, b = at(node.lineno, node.col_offset), at(node.end_lineno, node.end_col_offset)
            out.append(("constant 1% off", line, a, b, repr(node.value * 1.01)))
        elif isinstance(node, ast.BinOp) and type(node.op) in SWAP and not isinstance(node.left, ast.Constant | ast.JoinedStr):
            a, b = at(node.left.end_lineno, node.left.end_col_offset), at(node.right.lineno, node.right.col_offset)
            old, new = SWAP[type(node.op)]
            gap = raw[a:b].decode()
            if gap.count(old) == 1 and "#" not in gap and "\n" not in gap:
                out.append((f"{old} became {new}", line, a, b, gap.replace(old, new)))
        elif isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in COMPARE:
            a, b = at(node.left.end_lineno, node.left.end_col_offset), at(node.comparators[0].lineno, node.comparators[0].col_offset)
            old, new = COMPARE[type(node.ops[0])]
            gap = raw[a:b].decode()
            if gap.strip() == old:
                out.append((f"{old} became {new}", line, a, b, gap.replace(old, new)))
    return raw, out


def prepare(name, work, tests):
    d = work / name
    py = d / "old/bin/python"
    subprocess.run(["uv", "pip", "install", "-q", "--python", str(py), "coverage"], env=ENV, check=True, capture_output=True)
    mod = IMPORT.get(name, name.replace("-", "_"))
    where = subprocess.run([str(py), "-c", f"import {mod}, os; print(os.path.dirname({mod}.__file__))"], capture_output=True, text=True, env=ENV, cwd=d).stdout.strip().splitlines()[-1]
    return d, py, mod, pathlib.Path(where)


def run_tests(name, d, py, tests, inside, overlay, out, limit, pre=()):
    tmp = pathlib.Path(str(out) + ".tmp")
    tmp.mkdir(exist_ok=True)
    e = {**ENV, "PYTHONPATH": f"{overlay}:{HERE}" if overlay else str(HERE), "HOME": str(tmp), "TMPDIR": str(tmp), "XDG_CACHE_HOME": str(d / "cache"),
         "NUMBA_CACHE_DIR": str(tmp / "nb"), "MPLCONFIGDIR": str(tmp / "mpl"), "PATH": f"{d / 'old/bin'}:{ENV['PATH']}", "COVERAGE_CORE": "sysmon", "COVERAGE_FILE": str(d / "cov.dat")}
    here = overlay / inside.name if overlay else inside
    target = [tests] if tests else [str(here), f"--rootdir={here}"]
    cmd = [str(py), *(pre or ("-m",)), "pytest", *target, "-q", "-p", "pytest_moved", "-p", "no:cacheprovider", "-o", "enable_assertion_pass_hook=true", "-o", "xfail_strict=false",
           "-o", "addopts=", "--continue-on-collection-errors", "-W", "ignore", "--timeout", "120", "--tb", "no", "--moved-out", str(out)]
    cwd = tmp
    if tests:
        cwd = tmp / "src"
        shutil.copytree(d / "src", cwd, symlinks=True, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    try:
        r = subprocess.run(cmd, cwd=cwd, env=e, capture_output=True, text=True, timeout=limit, stdin=subprocess.DEVNULL)
        return r.returncode
    except subprocess.TimeoutExpired:
        return "timeout"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def package(pkg, work, per, jobs):
    name, _, _, tests, _ = pkg
    d, py, mod, where = prepare(name, work, tests)
    m = d / "mutants"
    m.mkdir(exist_ok=True)
    base_minutes = json.loads((d / "row.json").read_text())["minutes"]["old1"]
    limit = max(120, base_minutes * 60 * 4)
    if not (d / "cov.json").exists():
        run_tests(name, d, py, tests, where, None, m / "cov.npz", limit * 3, pre=("-m", "coverage", "run", f"--source={where}", "-m"))
        subprocess.run([str(py), "-m", "coverage", "json", "-q", "-o", str(d / "cov.json"), "--data-file", str(d / "cov.dat")], env=ENV, capture_output=True, cwd=d)
    cov = json.loads((d / "cov.json").read_text())["files"]
    pool = []
    for f, info in sorted(cov.items()):
        p = pathlib.Path(f) if f.startswith("/") else d / f
        rel = str(p.resolve()).split(f"/site-packages/{where.name}/", 1)[-1]
        if any(s in rel.lower() for s in SKIP_FILE) or not (where / rel).exists():
            continue
        pool += [(rel, s) for s in sites(where / rel, set(info["executed_lines"]))[1]]
    rng = random.Random(20261224)
    chosen = rng.sample(pool, min(per, len(pool)))
    if chosen:
        chosen += [(chosen[0][0], ("no change", 0, 0, 0, ""))] * 5

    def one(i):
        rel, (kind, line, a, b, new) = chosen[i]
        rec = m / f"{i}.json"
        if rec.exists():
            return json.loads(rec.read_text())
        overlay = m / f"o{i}"
        shutil.copytree(where, overlay / where.name, ignore=shutil.ignore_patterns("__pycache__"))
        target = overlay / where.name / rel
        raw = target.read_bytes()
        target.write_bytes(raw[:a] + new.encode() + raw[b:])
        out = m / f"{i}.npz"
        code = run_tests(name, d, py, tests, where, overlay, out, limit)
        r = {"package": name, "file": rel, "line": line, "kind": kind, "was": raw[a:b].decode(), "now": new}
        if code == "timeout" or not out.exists():
            r["outcome"], r["hung"] = "tests", code == "timeout"
        else:
            q = json.loads(subprocess.run([str(py), str(HERE / "moved.py"), str(d / "old1.npz"), str(out), "--again", str(d / "old2.npz"), "--json"], capture_output=True, text=True, env=ENV).stdout)
            r.update(failing=len(q["newly_failing"]), level=q["level"], top=q["top"][:2])
            r["outcome"] = "tests" if q["newly_failing"] else "numbers" if q["level"]["1e-06"] else "nothing"
            r["reordered"] = q["reordered"]
        rec.write_text(json.dumps(r))
        shutil.rmtree(overlay, ignore_errors=True)
        out.unlink(missing_ok=True)
        return r
    with ThreadPoolExecutor(jobs) as ex:
        rows = list(ex.map(one, range(len(chosen))))
    c = Counter(r["outcome"] for r in rows if r["kind"] != "no change")
    control = Counter(r["outcome"] for r in rows if r["kind"] == "no change")
    print(f"{name:16} pool {len(pool):5}  changes {sum(c.values()):3}  tests caught {c['tests']:3}  only the numbers {c['numbers']:3}  nothing {c['nothing']:3}   control: nothing in {control['nothing']} of {sum(control.values())}   caught by hanging or crashing {sum('hung' in r for r in rows)}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work", type=pathlib.Path)
    ap.add_argument("--only", required=True)
    ap.add_argument("--per", type=int, default=40)
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    a.work = a.work.resolve()
    rows = []
    for name in a.only.split(","):
        pkg = next(p for p in PACKAGES if p[0] == name)
        try:
            rows += package(pkg, a.work, a.per, a.jobs)
        except Exception as e:
            print(f"{name:16} could not run: {type(e).__name__}: {str(e)[:200]}", flush=True)
    (a.work / "mutants.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
