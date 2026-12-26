"""Make packages.json, the list hundred.py works down, and known.json, the names it may install when a test file asks for one.

    python choose.py pypi.json       # pypi.json: PyPI's own facts on the 15,000 most downloaded packages, made by fetch.py
"""
import json
import pathlib
import re
import sys
import urllib.request

from trial import OLD, PACKAGES

NEW = "2026-12-25"
HERE = pathlib.Path(__file__).resolve().parent
UPDATED = {"numpy", "scipy", "pandas", "scikit-learn", "matplotlib", "xarray", "astropy", "numba"}  # the libraries the trial updates; statsmodels is one of the first 24


def norm(s):
    return re.sub(r"[-_.]+", "-", s).lower()


def last_release(releases, before=OLD):
    ok = [r for r in releases if r[1] < before and not r[2] and re.fullmatch(r"[\d.]+(\.?post\d+)?", r[0])]
    return max(ok, key=lambda r: r[1]) if ok else None


def needs(requires):
    return {norm(re.match(r"[A-Za-z0-9._-]+", r)[0]) for r in requires if "extra ==" not in r}


def field(classifiers):
    topics = [c.split(" :: ") for c in classifiers if c.startswith("Topic :: Scientific/Engineering :: ")]
    return topics[0][2].lower() if topics else "science"


def repo(urls):
    for u in urls.values():
        m = re.match(r"https?://(?:www\.)?github\.com/([\w.-]+)/([\w.-]+)", u or "")
        if m and m[1] not in ("sponsors", "orgs"):
            return f"{m[1]}/{re.sub(r'.git$', '', m[2])}"
    return None


def fetch(name):
    d = json.load(urllib.request.urlopen(f"https://pypi.org/pypi/{name}/json", timeout=60))
    return {"name": d["info"]["name"], "requires": d["info"]["requires_dist"] or [], "releases": [[v, min(f["upload_time"] for f in fs)[:10], all(f["yanked"] for f in fs), True] for v, fs in d["releases"].items() if fs]}


rows = [r for r in json.load(open(sys.argv[1]))["rows"] if "error" not in r]
by_name = {norm(r["name"]): r for r in rows}
out, left_out = [], {}
for name, fld, where, _, _ in PACKAGES:
    r = by_name.get(norm(name)) or fetch(name)
    v = last_release(r["releases"])
    out.append({"name": name, "first": True, "field": fld, "version": v[0], "released": v[1], "downloads": r.get("downloads"), "repo": where, "requires": r["requires"], "newest": last_release(r["releases"], NEW)[:2]})
first = {norm(p["name"]) for p in out}
for r in rows:
    c = r["classifiers"]
    if not any(x.startswith("Topic :: Scientific/Engineering") for x in c) or "Intended Audience :: Science/Research" not in c or not needs(r["requires"]) & {"numpy", "scipy", "pandas"} or norm(r["name"]) in first:
        continue
    v = last_release(r["releases"])
    why = "one of the updated libraries" if norm(r["name"]) in UPDATED else "also labelled Artificial Intelligence" if any("Artificial Intelligence" in x for x in c) else None if v else "no release before the cutoff"
    if why:
        left_out[why] = left_out.get(why, 0) + 1
        continue
    out.append({"name": r["name"], "first": False, "field": field(c), "version": v[0], "released": v[1], "downloads": r["downloads"], "repo": repo(r["urls"]), "requires": [x for x in r["requires"] if "extra ==" in x], "newest": last_release(r["releases"], NEW)[:2]})
(HERE / "packages.json").write_text(json.dumps(out, indent=0))
(HERE / "known.json").write_text(json.dumps(sorted(by_name)))
print(len(out), "packages on the list, in this order after the first 24:", ", ".join(p["name"] for p in out[24:60]), "...")
print("left out by the rule:", left_out)
