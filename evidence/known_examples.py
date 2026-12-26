"""The same admitted wrong results as known_bugs.py, seen through the documentation's examples instead of the tests.

    python known_examples.py WORKDIR [--jobs 4] [--only package#pr]

For each fix: the package just before and just after it, with the libraries of that day, and the docstrings, pages, notebooks and example
scripts from before the fix, run twice on each side. A number counts as moved when it differs by more than 0.1% between the sides and
the two runs of each side agree.
"""
import argparse
import collections
import json
import math
import pathlib
import shutil
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

from hundred import HERE, norm, sh
from known_bugs import DATA, EXTRA, IMPORTS, LIST, prepare
from trial import ENV

SHARDS = 3


def read(files):
    docs = {}
    for f in files:
        for ln in f.read_text().splitlines() if f.exists() else []:
            r = json.loads(ln)
            if "kept" in r:
                docs[r["doc"]] = r["kept"]
    return docs


def apart(a, b):
    """How far two kept values differ, as a share of the larger one. None when they cannot be told apart by a number."""
    if isinstance(a, str) or isinstance(b, str):
        return None if a == b else math.inf
    if len(a) != len(b):
        return math.inf
    worst = 0.0
    for x, y in zip(a, b, strict=True):
        if x == y or (math.isnan(x) and math.isnan(y)):
            continue
        d = abs(x - y)
        worst = max(worst, d / max(abs(x), abs(y)) if math.isfinite(d) else math.inf)
    return worst


def moves(b1, b2, a1, a2):
    out, noisy, same = [], 0, 0
    for doc in b1.keys() & b2.keys() & a1.keys() & a2.keys():
        for k in b1[doc].keys() | a1[doc].keys():
            v = [s[doc].get(k) for s in (b1, b2, a1, a2)]
            if v[0] is None and v[2] is None:
                continue
            if v[0] != v[1] and (v[0] is None or v[1] is None or (apart(v[0], v[1]) or 0) > 1e-9) or v[2] != v[3] and (v[2] is None or v[3] is None or (apart(v[2], v[3]) or 0) > 1e-9):
                noisy += 1
                continue
            d = math.inf if v[0] is None or v[2] is None else apart(v[0], v[2]) or 0
            if d > 1e-3:
                out.append([d if math.isfinite(d) else "changed shape or kind", doc, k, (v[0] or [])[:6], (v[2] or [])[:6]])
            else:
                same += 1
    return sorted(out, key=lambda m: -m[0] if isinstance(m[0], float) else -9e9), noisy, same


def one(b, work):
    d = work / f"{norm(b['package'])}-{b['pr']}"
    done, log = d / "row.json", d / "log.txt"
    if done.exists():
        return json.loads(done.read_text())
    d.mkdir(parents=True, exist_ok=True)
    row = {k: b[k] for k in ("package", "pr", "merged", "entry")}
    start = time.time()

    def finish(status, **more):
        row.update(status=status, minutes=round((time.time() - start) / 60, 1), **more)
        done.write_text(json.dumps(row, indent=1))
        for x in d.iterdir():
            if x.is_dir():
                shutil.rmtree(x, ignore_errors=True)
        return row
    if (wrong := prepare(b, d, log, {})):
        return finish(wrong)
    for side in ("before", "after"):
        sh(["uv", "pip", "install", "-q", "--python", d / side / "bin/python", "matplotlib", *(["pooch"] if "pooch" not in EXTRA.get(b["package"], []) else [])], log, 600)
    name = IMPORTS.get(b["package"], b["package"])

    def run(job):
        tag, k = job
        side, cwd = tag[:-1], d / f"cwd-{tag}-{k}"
        shutil.copytree(d / "src-before", cwd, symlinks=True, ignore=shutil.ignore_patterns(".git", "__pycache__"), ignore_dangling_symlinks=True, dirs_exist_ok=True)
        home = d / f"home-{tag}-{k}"
        home.mkdir(exist_ok=True)
        e = {**ENV, "PYTHONPATH": str(HERE), "PYTHONSAFEPATH": "1", "XDG_CACHE_HOME": str(home / "cache"), "MPLBACKEND": "agg", "MPLCONFIGDIR": str(home / "mpl"), "NUMBA_CACHE_DIR": str(home / "numba"), "TMPDIR": str(home), "HOME": str(home), "PYTHONHASHSEED": "0", **DATA.get((b["package"], b["pr"]), {})}
        for _ in range(8):  # an example that kills the process is skipped on the next go
            if (code := sh([d / side / "bin/python", HERE / "examples.py", cwd, name, d / f"{tag}-{k}.jsonl", "--shard", f"{k}/{SHARDS}"], d / f"{tag}-{k}.log", 2700, cwd=cwd, env=e)) in (0, "timeout"):
                break
        shutil.rmtree(cwd, ignore_errors=True)
        return code
    with ThreadPoolExecutor(SHARDS) as ex:
        row["exit"] = [str(c) for c in ex.map(run, [(t, k) for t in ("before1", "after1", "before2", "after2") for k in range(SHARDS)])]
    sides = {t: read([d / f"{t}-{k}.jsonl" for k in range(SHARDS)]) for t in ("before1", "before2", "after1", "after2")}
    moved, noisy, same = moves(*(sides[t] for t in ("before1", "before2", "after1", "after2")))
    return finish("ran", documents=len(sides["before1"]), numbers=same + len(moved), noisy=noisy, moved_documents=sorted({m[1] for m in moved}), moved=moved[:200])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work", type=pathlib.Path)
    ap.add_argument("--only")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    a.work = a.work.resolve()
    a.work.mkdir(parents=True, exist_ok=True)
    todo = [b for b in LIST if not a.only or f"{b['package']}#{b['pr']}" in a.only.split(",")]

    def safe(b):
        try:
            r = one(b, a.work)
        except Exception as e:
            (a.work / f"{norm(b['package'])}-{b['pr']}" / "error.txt").write_text(traceback.format_exc())
            r = {**b, "status": f"harness error {type(e).__name__}: {str(e)[:150]}"}
        print(f"{time.strftime('%H:%M')} {b['package']}#{b['pr']} {r['status']} | documents {r.get('documents', '')} numbers {r.get('numbers', '')} noisy {r.get('noisy', '')} moved in {len(r.get('moved_documents', []))} min {r.get('minutes', '')}", flush=True)
        return r
    with ThreadPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(safe, todo))
    if not a.only:
        (a.work / "known_examples_results.json").write_text(json.dumps(rows, indent=1))
    print(dict(collections.Counter(r["status"] for r in rows)))


if __name__ == "__main__":
    main()
