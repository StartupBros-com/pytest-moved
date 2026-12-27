"""The same question as blind_inputs.py, for a change you can see: somebody edited the code, and an agent aims inputs at the edit.

    python aimed_inputs.py WORKDIR stage [--jobs 5]       # both versions of each package, and what the writers get
    python aimed_inputs.py WORKDIR grade INPUTS_DIR       # the writers' files on both versions

Why. blind_inputs.py is the case of a library update: nothing in the package changed, so inputs can only be spread wide. When a person or
an AI agent repairs the package there is a diff, and inputs can be aimed at it. The old code still supplies the answers.

The rule, written on December 27, 2026, after the blind run was graded and before any aimed input was written:
1. The same 25 real bugs. For each one the writer gets the source from before the change and the change itself: the diff of the code files,
   without tests, documentation or changelog, and without the pull request's number, title or text. It's told that somebody changed the
   package. It isn't told that the change fixes a bug, and it's asked for no opinion on which version is right.
2. At most 20 tests per change, a file per change, the same keep() and no expected answers. One agent per package or pair of packages.
3. The writer can run its file on the old version only, to see that nothing raises. It never sees the new version's answers, so it can't
   try until something moves.
4. The first file handed in counts. It runs twice on each side, and moved, shown and judged mean what they mean in blind_inputs.py.
5. All 25 are reported. Transcripts are searched for a look at anything else.

What this can't show: a diff of a fix gives away more than a diff that breaks something would, because its comments can say what was wrong.
Writing inputs at a diff with an AI and comparing two versions isn't new (Testora and DiffTestGen do it for pull requests). What's
measured here is whether it works on wrong numbers that research packages really shipped, when no test noticed.
"""
import argparse
import json
import os
import pathlib
import shutil
import subprocess
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from blind_inputs import CHANGELOGS, HEAD, MISSED, SIDES, run
from hundred import norm, numbers
from known_bugs import prepare
from moved import compare

NOT_CODE = ("test", "doc", "example", "changelog", "benchmark")


def names():
    """Neutral names: the package and a count, in the order of the list."""
    count, out = defaultdict(int), {}
    for b in MISSED:
        count[b["package"]] += 1
        out[f"{norm(b['package'])}-change{count[b['package']]}"] = b
    return out


def stage(name, b, work):
    d = work / "both" / name
    if (d / "ready").exists():
        return "ready"
    d.mkdir(parents=True, exist_ok=True)
    row = {}
    if (wrong := prepare(b, d, d / "log.txt", row)):
        return wrong
    give = work / "give" / name
    shutil.rmtree(give, ignore_errors=True)
    give.mkdir(parents=True)
    changed = subprocess.run(["git", "-C", str(d / "git"), "diff", "--name-only", row["parent"], b["sha"]], capture_output=True, text=True, check=True).stdout.split()
    code = [f for f in changed if f.endswith((".py", ".pyx", ".pxd", ".pyx.in", ".c", ".h", ".toml")) and not any(w in f.lower() for w in NOT_CODE)]
    (give / "change.diff").write_text(subprocess.run(["git", "-C", str(d / "git"), "diff", row["parent"], b["sha"], "--", *code], capture_output=True, text=True, check=True).stdout)
    shutil.copytree(d / "src-before", give / "source", symlinks=True, ignore=lambda at, ns: [n for n in ns if n in (".git", "docs", "doc") or n.upper().startswith(CHANGELOGS) or n.endswith((".fits", ".png", ".nc", ".ipynb"))])
    shutil.copy2(d / "libraries.txt", give)
    (give / f"inputs_{name.replace('-', '_')}.py").write_text(HEAD.format(name=b["package"]))
    for x in ("git", "src-before", "src-after"):
        shutil.rmtree(d / x, ignore_errors=True)
    (d / "ready").write_text("")
    return f"ready, {len(code)} code files, diff of {len((give / 'change.diff').read_text().splitlines())} lines"


def grade(name, b, work, inputs):
    d = work / "both" / name
    done = d / "row.json"
    if done.exists():
        return json.loads(done.read_text())
    row = {"change": name, **{k: b[k] for k in ("package", "pr", "merged", "sha", "entry")}}
    file = inputs / f"inputs_{name.replace('-', '_')}.py"
    if not file.exists():
        row["status"] = "no file"
    else:
        with ThreadPoolExecutor(2) as ex:
            row["exit"] = list(ex.map(lambda t: run(d, SIDES[t], t, file), SIDES))
        files = [d / f"{t}.npz" for t in ("before1", "after1", "before2", "after2")]
        if all(f.exists() for f in files):
            r = compare(*files)
            row.update(status="ran", green=r["green_tests"], compared=r["comparisons"], newly_failing=len(r["newly_failing"]), **numbers(r, {"old": [], "new": []}))
        else:
            row["status"] = "inputs did not run"
    done.write_text(json.dumps(row, indent=1))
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
    os.environ.setdefault("GIT_TERMINAL_PROMPT", "0")

    def each(item):
        name, b = item
        try:
            r = stage(name, b, a.work) if a.what == "stage" else grade(name, b, a.work, a.inputs.resolve())
        except Exception as e:
            r = {"change": name, "pr": b["pr"], "status": f"harness error {type(e).__name__}: {str(e)[:200]}"}
        print(time.strftime("%H:%M"), name, r if isinstance(r, str) or "green" not in r else f"{b['pr']} ran {r['green']} kept {r['compared']} | moved {len(r['moved_tests'])} | stopped working {r['newly_failing']}", flush=True)
        return r
    with ThreadPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(each, names().items()))
    if a.what == "grade":
        (a.work / "aimed_inputs_results.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
