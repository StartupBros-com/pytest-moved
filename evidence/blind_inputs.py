"""Can AI agents write the inputs that a project's tests never try, without writing a single expected answer?

    python blind_inputs.py WORKDIR prepare [--only package]     # for the writer: one package, before any of its missed bugs was fixed
    python blind_inputs.py WORKDIR try inputs_package.py package # the writer's file on that version, twice
    python blind_inputs.py WORKDIR grade INPUTS_DIR [--only package,package#pr] [--jobs 4]

The question. Of the 37 real wrong results in known_bugs.json, 25 were seen by neither the tests nor pytest-moved, mostly because no
test used the input that goes wrong. If an agent writes more inputs, and the version before a change supplies the answers, how many of
the 25 show?

The rule, written on December 27, 2026, before any input was written:
1. One agent per package or pair of packages, one file per package. It gets the package's source as it stood just before the earliest of
   that package's missed fixes, without git history or changelog, and a copy it can run. It isn't told that anything is wrong or that
   any bug is known. It may not use the internet. Its whole transcript is kept and searched for a look at anything else.
2. A file is a normal pytest file of at most 150 tests. Each test calls the package and hands what comes back to keep(), which compares
   it with itself, so nothing can fail because an answer is wrong. No expected answers.
3. The first file each agent hands in counts. Nobody edits it afterwards, except that a file that can't be loaded at all is fixed and said so.
4. For each of the 25 bugs the file runs twice on the version just before the fix and twice on the version just after, same libraries.
   A number counts as moved by the plugin's own rule: more than 0.1%, in a test that passes on both sides, and the same in both runs of a side.
5. A bug counts as shown if a number that moved is one the project's own changelog entry calls wrong, or another wrong number that the
   same fix put right. That's the rule the 37 were judged by. A second agent that didn't write the inputs judges it, from the fix itself.
6. All 25 are reported, also the ones that couldn't run.

Added on December 27 after the first files came in and before any result was looked at: the agent for photutils had searched this script
for the way to run a file, and so read the paragraph above. It learned that 25 real bugs exist and went unseen, not which ones. Its file
doesn't count. A new agent writes another one with a runner that holds none of this, and that one counts. Both are kept and both are
reported. The transcripts of the other agents show no look at anything outside their folder and the runner they were given.

What this can't show: the agents may have read about some of these fixes in training (the earliest is from November 2025, 24 of the 25 are
from 2026), and I had read the list of bugs when I wrote the request to the agents, so the request names no kind of input.
"""
import argparse
import json
import os
import pathlib
import shutil
import subprocess
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

from hundred import ARGS, HERE, norm, numbers, sh
from known_bugs import IMPORTS, LIST, prepare
from moved import compare
from trial import ENV

VERDICTS = json.loads((HERE / "known-bugs-verdicts.json").read_text())["verdicts"]
MISSED = [b for b in LIST if VERDICTS[f"{b['package']}#{b['pr']}"]["noticed_by"] == "neither"]
CHANGELOGS = ("CHANGE", "HISTORY", "NEWS", "RELEASE", "WHATSNEW", "WHATS_NEW", "WHATS-NEW")
SIDES = {"before1": "before", "before2": "before", "after1": "after", "after2": "after"}
HEAD = '''"""Inputs for {name}, written by an AI agent. No expected answers: pytest-moved keeps what comes back, to compare between versions."""
import random

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _same_draws():
    random.seed(0)
    np.random.seed(0)


def keep(value):
    """Hand every number that comes back to the plugin. It can't fail because an answer is wrong."""
    if hasattr(value, "select_dtypes"):
        value = value.select_dtypes(["number", "bool"]).to_numpy(dtype=float)
    value = np.ma.filled(value, np.nan) if isinstance(value, np.ma.MaskedArray) else np.asarray(value)
    value = value if value.dtype.kind == "c" else value.astype(float)
    np.testing.assert_array_equal(value, value)


'''


def env(d, side, tag):
    for x in ("home", "tmp"):
        (d / f"{x}-{tag}").mkdir(exist_ok=True)
    return {**ENV, "PYTHONPATH": str(HERE), "PYTHONHASHSEED": "0", "XDG_CACHE_HOME": str(d / f"cache-{tag}"), "MPLBACKEND": "agg", "MPLCONFIGDIR": str(d / f"mpl-{tag}"), "NUMBA_CACHE_DIR": str(d / f"numba-{tag}"),
            "TMPDIR": str(d / f"tmp-{tag}"), "HOME": str(d / f"home-{tag}"), "PATH": f"{d / side / 'bin'}:{ENV['PATH']}"}


def run(d, side, tag, file, seconds=1500):
    """The file of inputs on one side, in a folder of its own that holds nothing else."""
    cwd = d / f"cwd-{tag}"
    shutil.rmtree(cwd, ignore_errors=True)
    cwd.mkdir(parents=True)
    shutil.copy2(file, cwd / f"test_{file.stem}.py")
    code = sh([d / side / "bin/python", "-m", "pytest", f"test_{file.stem}.py", *ARGS, "-n", "3", "--dist", "load", "--moved-out", d / f"{tag}.npz"], d / f"{tag}.log", seconds, cwd=cwd, env=env(d, side, tag))
    shutil.rmtree(cwd, ignore_errors=True)
    return code


def first(package):
    return min((b for b in MISSED if b["package"] == package), key=lambda b: (b["merged"], b["pr"]))


def writer(package, work):
    """The version the writer sees: just before the earliest of the package's missed fixes."""
    b, d = first(package), work / "write" / norm(package)
    d.mkdir(parents=True, exist_ok=True)
    row = {}
    if (wrong := prepare(b, d, d / "log.txt", row)):
        return print(package, wrong, flush=True)
    show = d / "source"
    shutil.rmtree(show, ignore_errors=True)
    shutil.copytree(d / "src-before", show, symlinks=True, ignore=lambda at, names: [n for n in names if n == ".git" or n.upper().startswith(CHANGELOGS)])
    for x in ("git", "src-before", "src-after", "after"):
        shutil.rmtree(d / x, ignore_errors=True)
    (d / f"inputs_{norm(package).replace('-', '_')}.py").write_text(HEAD.format(name=package))
    print(package, "ready, as before", b["merged"], flush=True)


def one(b, work, inputs):
    d = work / "grade" / f"{norm(b['package'])}-{b['pr']}"
    done, log = d / "row.json", d / "log.txt"
    if done.exists():
        return json.loads(done.read_text())
    d.mkdir(parents=True, exist_ok=True)
    row = {k: b[k] for k in ("package", "pr", "merged", "sha", "entry")}
    file = inputs / f"inputs_{norm(b['package']).replace('-', '_')}.py"

    def finish(status, **more):
        row.update(status=status, **more)
        done.write_text(json.dumps(row, indent=1))
        for x in d.iterdir():
            if x.is_dir():
                shutil.rmtree(x, ignore_errors=True)
        return row
    if (wrong := prepare(b, d, log, row)):
        return finish(wrong)
    with ThreadPoolExecutor(2) as ex:
        row["exit"] = list(ex.map(lambda t: run(d, SIDES[t], t, file), SIDES))
    files = [d / f"{t}.npz" for t in ("before1", "after1", "before2", "after2")]
    if not all(f.exists() for f in files):
        return finish("inputs did not run")
    r = compare(*files)
    row.update(green=r["green_tests"], compared=r["comparisons"], newly_failing=len(r["newly_failing"]), **numbers(r, {"old": [], "new": []}))
    return finish("ran")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work", type=pathlib.Path)
    ap.add_argument("what", choices=("prepare", "try", "grade"))
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--only")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    a.work = a.work.resolve()
    a.work.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("GIT_TERMINAL_PROMPT", "0")
    only = a.only.split(",") if a.only else None
    if a.what == "prepare":
        with ThreadPoolExecutor(a.jobs) as ex:
            list(ex.map(lambda p: writer(p, a.work), sorted({b["package"] for b in MISSED if not only or b["package"] in only})))
        return
    if a.what == "try":
        file, package = pathlib.Path(a.rest[0]).resolve(), a.rest[1]
        d = a.work / "write" / norm(package)
        for tag in ("before1", "before2"):
            (d / f"{tag}.npz").unlink(missing_ok=True)
            (d / f"{tag}.log").unlink(missing_ok=True)
        with ThreadPoolExecutor(2) as ex:
            list(ex.map(lambda t: run(d, "before", t, file), ("before1", "before2")))
        print("\n".join((d / "before1.log").read_text().splitlines()[-60:]))
        if (d / "before1.npz").exists() and (d / "before2.npz").exists():
            r = compare(d / "before1.npz", d / "before2.npz", d / "before1.npz", d / "before2.npz")
            print(f"\n{r['green_tests']} tests ran without an error, {r['comparisons']} values kept. Not the same in 2 runs: {len(r['rerun'])} tests {sorted(r['rerun'])[:20]}")
        return
    inputs = pathlib.Path(a.rest[0]).resolve()
    todo = [b for b in MISSED if not only or b["package"] in only or f"{b['package']}#{b['pr']}" in only]

    def safe(b):
        try:
            r = one(b, a.work, inputs)
        except Exception as e:
            (a.work / "grade" / f"{norm(b['package'])}-{b['pr']}" / "error.txt").write_text(traceback.format_exc())
            r = {**{k: b[k] for k in ("package", "pr", "merged", "sha", "entry")}, "status": f"harness error {type(e).__name__}: {str(e)[:150]}"}
        print(f"{time.strftime('%H:%M')} {b['package']}#{b['pr']} {r['status']} | ran {r.get('green', '')} kept {r.get('compared', '')} | moved {len(r.get('moved_tests', []))} | stopped working {r.get('newly_failing', '')} | random {r.get('rerun', '')}", flush=True)
        return r
    with ThreadPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(safe, todo))
    if not only:
        (a.work / "blind_inputs_results.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
