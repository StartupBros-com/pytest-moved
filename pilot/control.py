"""Does recording change the tests? Each suite once more on both setups without the plugin, compared test by test.

    python control.py WORKDIR [--jobs 6]          (after trial.py)
"""
import argparse
import collections
import json
import pathlib
import shutil
import subprocess
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

from trial import ENV, PACKAGES, sh

READ = "import sys,json,numpy as np;print(json.dumps(json.loads(np.load(sys.argv[1])['about'].tobytes())['outcome']))"


def key(nodeid):
    """tests/a/test_b.py::TestC::test_d[x] -> the way junit writes it: a.test_b.TestC, test_d[x]"""
    path, *rest = nodeid.split("::")
    return ".".join([path.removesuffix(".py").replace("/", "."), *rest[:-1]]), rest[-1] if rest else ""


def one(job, work):
    pkg, env = job
    name, _, _, tests, _ = pkg
    d = work / name
    recording = d / ("old1.npz" if env == "old" else "new.npz")
    if not recording.exists():
        return {"package": name, "setup": env, "status": "no recording"}
    out = d / f"plain-{env}.xml"
    if not out.exists():
        inside = next((d / env / "lib").glob("python*/site-packages")) / {"scikit-bio": "skbio"}.get(name, name.replace("-", "_"))
        for k in ("home", "tmp"):
            (d / f"{k}-plain-{env}").mkdir(exist_ok=True)
        cwd = d / f"tmp-plain-{env}"
        if tests:
            cwd = d / f"src-plain-{env}"
            shutil.rmtree(cwd, ignore_errors=True)
            shutil.copytree(d / "src", cwd, symlinks=True, ignore=shutil.ignore_patterns(".git", "__pycache__"))
        e = {**ENV, "XDG_CACHE_HOME": str(d / "cache"), "MPLCONFIGDIR": str(d / f"mpl-plain-{env}"), "NUMBA_CACHE_DIR": str(d / f"numba-{env}"), "TMPDIR": str(d / f"tmp-plain-{env}"),
             "HOME": str(d / f"home-plain-{env}"), "PATH": f"{d / env / 'bin'}:{ENV['PATH']}"}
        sh([d / env / "bin/python", "-m", "pytest", *([tests] if tests else [inside, f"--rootdir={inside}"]), "-q", "-p", "no:cacheprovider", "-o", "xfail_strict=false", "-o", "addopts=",
            "--continue-on-collection-errors", "-W", "ignore", "--timeout", "120", "--tb", "line", f"--junitxml={out}"], d / f"plain-{env}.log", 3000, cwd=cwd, env=e)
    if not out.exists():
        return {"package": name, "setup": env, "status": "did not finish"}
    plain = {}
    for c in ET.parse(out).iter("testcase"):
        got = "failed" if c.find("failure") is not None or c.find("error") is not None else "skipped" if c.find("skipped") is not None else "passed"
        k = (c.get("classname"), c.get("name"))
        plain[k] = "failed" if plain.get(k) == "failed" else got
    seen = json.loads(subprocess.run([str(d / "old/bin/python"), "-c", READ, str(recording)], capture_output=True, text=True).stdout)
    seen = {key(k): v for k, v in seen.items()}
    both = plain.keys() & seen.keys()
    diff = {".".join(k): [plain[k], seen[k]] for k in both if plain[k] != seen[k]}
    return {"package": name, "setup": env, "status": "ran", "without": len(plain), "with": len(seen), "in_both": len(both), "same_result": len(both) - len(diff),
            "without_counts": dict(collections.Counter(plain.values())), "with_counts": dict(collections.Counter(seen.values())), "different": diff}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work", type=pathlib.Path)
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    a.work = a.work.resolve()
    rows = []
    with ThreadPoolExecutor(a.jobs) as ex:
        for r in ex.map(lambda j: one(j, a.work), [(p, env) for p in PACKAGES for env in ("old", "new")]):
            rows.append(r)
            print({k: v for k, v in r.items() if k != "different"}, "different", len(r.get("different", {})), list(r.get("different", {}).items())[:4], flush=True)
    (a.work / "control.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
