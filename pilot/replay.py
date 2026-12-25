"""One real update at a time: every merged bot pull request of MetPy in a year that changed a numerical library.

    python replay.py WORKDIR [--jobs 4]

MetPy pins its libraries in ci/*.txt, so each of these updates has a pull request. Both setups use the code of that commit, and
nothing released after the merge. The tests in tests/calc and tests/interpolate run twice on each side.
The other projects in the trial had no such pull request that year: their bots only update test machinery.
"""
import argparse
import json
import pathlib
import subprocess
from concurrent.futures import ThreadPoolExecutor

from trial import ENV, HERE, sh

UPDATES = [3984, 3986, 3987, 3995, 4004, 4005, 4012, 4017, 4018, 4045, 4060, 4075, 4091, 4097, 4100]


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


def one(pr, work, commit, day):
    d, log = work / str(pr), work / f"{pr}.log"
    if (d / "row.json").exists():
        return json.loads((d / "row.json").read_text())
    d.mkdir(exist_ok=True)
    changed = [ln for ln in git(work / "repo", "diff", "-U0", f"{commit}^1", commit, "--", "ci").splitlines() if ln[:1] in "+-" and ln[:3] not in ("+++", "---")]
    row = {"pull_request": pr, "merged": day, "changed": changed}
    for env, at in (("old", f"{commit}^1"), ("new", commit)):
        src = d / f"src-{env}"
        if not src.exists():
            git(work / "repo", "worktree", "add", "-f", "--detach", str(src), at)
        reqs = [x for f in ("requirements", "extra_requirements", "test_requirements") if (src / f"ci/{f}.txt").exists() for x in ("-r", src / f"ci/{f}.txt")]
        sh(["uv", "venv", "-q", "--clear", "--python", "3.12", d / env], log, 120)
        if sh(["uv", "pip", "install", "-q", "--python", d / env / "bin/python", "--exclude-newer", day, *reqs, "pytest-timeout", "setuptools"], log, 900) or \
                sh(["uv", "pip", "install", "-q", "--no-deps", "--python", d / env / "bin/python", "--exclude-newer", day, src], log, 900, env={**ENV, "SETUPTOOLS_SCM_PRETEND_VERSION": "1.7.99"}):
            return {**row, "status": f"{env} setup does not install"}

    def run(tag, env):
        home = d / f"home-{tag}"
        home.mkdir(exist_ok=True)
        sh([d / env / "bin/python", "-m", "pytest", "tests/calc", "tests/interpolate", "-q", "-p", "pytest_moved", "-p", "no:cacheprovider", "-o", "enable_assertion_pass_hook=true", "-o", "xfail_strict=false",
            "-o", "addopts=", "--continue-on-collection-errors", "-W", "ignore", "--timeout", "120", "--tb", "line", "--moved-out", d / f"{tag}.npz"], d / f"{tag}.log", 1800, cwd=d / f"src-{env}",
           env={**ENV, "PYTHONPATH": str(HERE), "HOME": str(home), "TMPDIR": str(home), "PATH": f"{d / env / 'bin'}:{ENV['PATH']}"})
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda t: run(*t), [("old1", "old"), ("old2", "old"), ("new", "new"), ("new2", "new")]))
    if not all((d / f"{t}.npz").exists() for t in ("old1", "old2", "new", "new2")):
        return {**row, "status": "tests did not finish"}
    q = json.loads(subprocess.run([d / "old/bin/python", HERE / "moved.py", d / "old1.npz", d / "new.npz", "--again", d / "old2.npz", "--again-after", d / "new2.npz", "--json"], capture_output=True, text=True, check=True).stdout)
    row.update(status="ran", **{k: q[k] for k in ("green_tests", "comparisons", "random_left_out", "level", "reordered", "near_zero", "gone", "newly_failing")}, top=q["top"][:5])
    (d / "row.json").write_text(json.dumps(row, indent=1))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work", type=pathlib.Path)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    a.work.mkdir(exist_ok=True)
    a.work = a.work.resolve()
    repo = a.work / "repo"
    if not repo.exists():
        subprocess.run(["git", "clone", "-q", "https://github.com/Unidata/MetPy", str(repo)], check=True)
    jobs = []
    for ln in git(repo, "log", "--merges", "--format=%H|%cI|%s", "origin/main").splitlines():
        commit, day, subject = ln.split("|", 2)
        if subject.startswith("Merge pull request #") and int(subject.split("#")[1].split()[0]) in UPDATES:
            jobs.append((int(subject.split("#")[1].split()[0]), a.work, commit, day))
    print("found", len(jobs), "of", len(UPDATES), flush=True)
    with ThreadPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(lambda j: one(*j), jobs))
    for r in rows:
        lv = r.get("level", {})
        print(r["pull_request"], r["merged"][:10], r["status"], " ".join(r["changed"]), "| green", r.get("green_tests"), "compared", r.get("comparisons"), "at all", lv.get("0"), ">1e-6", lv.get("1e-06"), ">0.1%", lv.get("0.001"), "fail now", len(r.get("newly_failing", [])), [(round(t["shift"], 9), t["where"][-90:]) for t in r.get("top", [])[:2]])
    (a.work / "replay.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
