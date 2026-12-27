"""Inputs aimed at the 10 real repairs by AI agents: did one of them change an answer that nothing else showed?

    python aimed_repairs.py WORKDIR stage                  # the package as released, with the libraries from before and after the update
    python aimed_repairs.py WORKDIR grade INPUTS_DIR

The repairs are the .diff files in ../pilot/repairs: an update broke a package, an AI agent repaired it. With the tests the
packages have, 3 of the 10 changed an answer and had a test edited to agree, and pytest-moved pointed at all 3.

The rule, written on December 27, 2026, before any of these inputs was written:
1. Same as aimed_inputs.py: the writer gets the package from before the change and the code part of the diff. It's told that somebody
   changed the package so that it works with newer libraries, and not that an AI did, that anything is wrong, or what moved before.
   At most 30 tests per repair, no expected answers, and it can run them on the old setup only.
2. Each file runs twice on the old setup (released code, libraries from before the update) and twice on the repaired one (repaired code,
   libraries from after it). It also runs twice on the released code with the new libraries, to tell the repair from the update.
3. All 10 are reported. A moved number counts as new if no test in the package, before or after the agent's edits, had shown it.
4. Whether a moved number is an answer that matters is judged from the code by an agent that wrote neither the repair nor the inputs.
"""
import argparse
import json
import pathlib
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

from blind_inputs import CHANGELOGS, HEAD, env
from hundred import ARGS, HERE, numbers, sh
from moved import compare
from trial import ENV, PACKAGES

DIFFS, FREEZE = HERE.parent / "pilot/repairs", HERE.parent / "pilot/versions"
MODULE = {"scikit-posthocs": "scikit_posthocs"}
SETUPS = {"old": ("old", "released"), "repaired": ("new", "repaired"), "unrepaired": ("new", "released")}


def base(name, work, log):
    """Both environments and the released source, once per package."""
    d = work / "base" / name
    if (d / "ready").exists():
        return d
    d.mkdir(parents=True, exist_ok=True)
    repo = next(p[2] for p in PACKAGES if p[0] == name)
    frozen = {side: (FREEZE / name / f"{side}.freeze.txt").read_text().split() for side in ("old", "new")}
    version = next(x.split("==")[1] for x in frozen["old"] if x.lower().replace("_", "-").startswith(name.lower() + "=="))
    for side in ("old", "new"):
        assert sh(["uv", "venv", "-q", "--clear", "--python", "3.12", d / side], log, 120) == 0
        assert sh(["uv", "pip", "install", "-q", "--no-deps", "--python", d / side / "bin/python", *frozen[side], "pytest-xdist", "execnet"], log, 1200) == 0, f"{name} {side}"
    for tag in (f"v{version}", version, f"V{version}"):
        shutil.rmtree(d / "src", ignore_errors=True)
        if sh(["git", "clone", "-q", "--depth", "1", "--branch", tag, f"https://github.com/{repo}", d / "src"], log, 600) == 0:
            break
    mod = MODULE.get(name, name)
    site = next((d / "new/lib").glob("python*/site-packages"))
    top = next(p for p in (d / "src" / mod, d / "src/src" / mod) if p.exists())
    for f in (site / mod).glob("*version*.py"):  # made when the package is built
        shutil.copy(f, top / f.name)
    (d / "ready").write_text(str(top.parent.relative_to(d / "src")))
    return d


def stage(diff, work):
    repair, name = diff.stem.replace(".", "-"), diff.stem.split(".")[0]
    d = work / "base" / name
    out, give = work / "repairs" / repair, work / "give" / repair
    for x in (out, give):
        shutil.rmtree(x, ignore_errors=True)
        x.mkdir(parents=True)
    inside = (d / "ready").read_text()
    repaired = out / "repaired"
    shutil.copytree(d / "src", repaired, symlinks=True, ignore=shutil.ignore_patterns(".git"))
    subprocess.run(["git", "init", "-q", str(repaired)], check=True)
    r = subprocess.run(["git", "-C", str(repaired), "apply", "--include=*.py", "--exclude=*tests/*", str(diff)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[:300]
    shutil.rmtree(repaired / ".git")
    changed = subprocess.run(["diff", "-rq", str(d / "src"), str(repaired)], capture_output=True, text=True).stdout.count("differ")
    (out / "inside").write_text(inside)
    parts = ["diff --git" + p for p in diff.read_text().split("diff --git")[1:]]
    (give / "change.diff").write_text("".join(p for p in parts if p.split("\n", 1)[0].endswith(".py") and "tests/" not in p.split("\n", 1)[0]))
    shutil.copytree(d / "src", give / "source", symlinks=True, ignore=lambda at, ns: [n for n in ns if n in (".git", "docs", "doc", "examples") or n.upper().startswith(CHANGELOGS) or n.endswith((".png", ".ipynb", ".nc"))])
    shutil.copy2(FREEZE / name / "old.freeze.txt", give / "libraries.txt")
    (give / f"inputs_{repair.replace('-', '_')}.py").write_text(HEAD.format(name=name))
    return f"{repair}: {changed} code files changed"


def grade(diff, work, inputs):
    repair, name = diff.stem.replace(".", "-"), diff.stem.split(".")[0]
    d, out = work / "base" / name, work / "repairs" / repair
    file, inside = inputs / f"inputs_{repair.replace('-', '_')}.py", (out / "inside").read_text()
    row = {"repair": repair, "package": name}

    def run(tag):
        setup = tag[:-1]
        side, code = SETUPS[setup]
        where = (out / "repaired" if code == "repaired" else d / "src") / inside
        cwd = out / f"cwd-{tag}"
        shutil.rmtree(cwd, ignore_errors=True)
        cwd.mkdir()
        shutil.copy2(file, cwd / f"test_{file.stem}.py")
        e = env(out, side, tag)
        e["PYTHONPATH"] = f"{where}:{HERE}"
        e["PATH"] = f"{d / side / 'bin'}:{ENV['PATH']}"
        return sh([d / side / "bin/python", "-m", "pytest", f"test_{file.stem}.py", *ARGS, "--moved-out", out / f"{tag}.npz"], out / f"{tag}.log", 900, cwd=cwd, env=e)
    tags = [f"{s}{i}" for s in SETUPS for i in (1, 2)]
    with ThreadPoolExecutor(3) as ex:
        row["exit"] = dict(zip(tags, ex.map(run, tags)))
    f = {t: out / f"{t}.npz" for t in tags}
    for setup in ("repaired", "unrepaired"):
        r = compare(f["old1"], f[f"{setup}1"], f["old2"], f[f"{setup}2"])
        row[setup] = dict(green=r["green_tests"], compared=r["comparisons"], newly_failing=len(r["newly_failing"]), **numbers(r, {"old": [], "new": []}))
    (out / "row.json").write_text(json.dumps(row, indent=1))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work", type=pathlib.Path)
    ap.add_argument("what", choices=("stage", "grade"))
    ap.add_argument("inputs", nargs="?", type=pathlib.Path)
    ap.add_argument("--jobs", type=int, default=5)
    a = ap.parse_args()
    a.work = a.work.resolve()
    a.work.mkdir(parents=True, exist_ok=True)
    diffs = sorted(DIFFS.glob("*.diff"))
    if a.what == "stage":
        with ThreadPoolExecutor(a.jobs) as ex:
            list(ex.map(lambda n: base(n, a.work, a.work / f"{n}.log"), sorted({d.stem.split(".")[0] for d in diffs})))
            for line in ex.map(lambda d: stage(d, a.work), diffs):
                print(time.strftime("%H:%M"), line, flush=True)
        return
    with ThreadPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(lambda d: grade(d, a.work, a.inputs.resolve()), diffs))
    for r in rows:
        print(r["repair"], *(f"| {s}: ran {r[s]['green']} moved {len(r[s]['moved_tests'])} stopped working {r[s]['newly_failing']}" for s in ("repaired", "unrepaired")), flush=True)
    (a.work / "aimed_repairs_results.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
