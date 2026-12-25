"""Did an AI agent's repair change any answer? Its code, the ORIGINAL tests, and the numbers from before the update.

    python judge.py WORKDIR REPAIRS [--jobs 5] [--its-tests]     (after trial.py; REPAIRS is the folder with repairs.json and the .diff files)

Changes the agent made to test files are left out, so an expected value it edited does not count. Two runs, each on its own copy.
With --its-tests they stay in: the old code with the old tests against its code with its tests, which is what a project would see.
"""
import argparse
import json
import pathlib
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

from trial import ENV, HERE, PACKAGES, sh

MODULE = {"scikit-posthocs": "scikit_posthocs"}


def tree(d, to, name, tests, diff, its_tests=False):
    """The package's own checkout with the agent's changes, importable, tests untouched unless asked."""
    shutil.rmtree(to, ignore_errors=True)
    subprocess.run(["git", "clone", "-q", d / "src", to], check=True, capture_output=True)
    mod = MODULE.get(name, name)
    top = next(p for p in (to / mod, to / "src" / mod) if p.exists())
    for f in (next((d / "new/lib").glob("python*/site-packages")) / mod).glob("*version*.py"):  # made at build time
        shutil.copy(f, top / f.name)
    subprocess.run(["git", "apply", *([] if its_tests else [f"--exclude={tests}/*"]), "--exclude=*.joblib", "--exclude=*.pdf", diff.resolve()], cwd=to, check=True, capture_output=True)
    return top.parent


def one(row, work, repairs, its_tests=False):
    name = row["package"]
    tests = next(p[3] for p in PACKAGES if p[0] == name)
    label = f"{name}.{row['model']}.{row['rep'] + 1}"
    d, out = work / name, work / ("judged-its-tests" if its_tests else "judged") / label
    out.mkdir(parents=True, exist_ok=True)

    def run(n):
        rec, home = out / f"{n}.npz", out / f"home{n}"
        if rec.exists():
            return
        home.mkdir(exist_ok=True)
        to = out / f"tree{n}"
        path = tree(d, to, name, tests, repairs / f"{label}.diff", its_tests)
        e = {**ENV, "PYTHONPATH": f"{path}:{HERE}", "HOME": str(home), "TMPDIR": str(home), "PATH": f"{d / 'new/bin'}:{ENV['PATH']}"}
        sh([d / "new/bin/python", "-m", "pytest", tests, "-q", "-p", "pytest_moved", "-p", "no:cacheprovider", "-o", "enable_assertion_pass_hook=true", "-o", "xfail_strict=false", "-o", "addopts=",
            "--continue-on-collection-errors", "-W", "ignore", "--timeout", "120", "--tb", "line", "--moved-out", rec], out / f"{n}.log", 3000, cwd=to, env=e)
        shutil.rmtree(to, ignore_errors=True)
    with ThreadPoolExecutor(2) as ex:
        list(ex.map(run, (1, 2)))
    q = json.loads(subprocess.run([d / "old/bin/python", HERE / "moved.py", d / "old1.npz", out / "1.npz", "--again", d / "old2.npz", "--again-after", out / "2.npz", "--json"], capture_output=True, text=True, check=True).stdout)
    return {**{k: row[k] for k in ("package", "model", "rep", "minutes", "test_files", "note")}, "still_failing": q["newly_failing"], **{k: q[k] for k in ("green_tests", "comparisons", "random_left_out", "level", "reordered", "near_zero", "gone")}, "top": q["top"][:5]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work", type=pathlib.Path)
    ap.add_argument("repairs", type=pathlib.Path)
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--its-tests", action="store_true")
    a = ap.parse_args()
    a.work = a.work.resolve()
    rows = json.loads((a.repairs / "repairs.json").read_text())
    with ThreadPoolExecutor(a.jobs) as ex:
        out = list(ex.map(lambda r: one(r, a.work, a.repairs, a.its_tests), rows))
    for r in out:
        print(f"{r['package']:16} {r['model']:7} {r['rep'] + 1}  green {r['green_tests']:5} compared {r['comparisons']:5}  >1e-6 {r['level']['1e-06']:3}  >0.1% {r['level']['0.001']:3}  other order {r['reordered']}  near zero {r['near_zero']}  {'tests' if a.its_tests else 'original tests'} that no longer pass {len(r['still_failing'])}")
    (a.work / ("judged-its-tests.json" if a.its_tests else "judged.json")).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
