"""Recount every package from its recordings with the current moved.py, and print one table.

    python table.py WORKDIR [--json OUT]
"""
import argparse
import json
import pathlib
import sys
from collections import Counter

from moved import compare, load, name as label  # noqa: E402
from trial import PACKAGES  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work", type=pathlib.Path)
    ap.add_argument("--json", type=pathlib.Path)
    a = ap.parse_args()
    out = []
    print(f"{'package':16}{'version':13}{'old pass':>9}{'old fail':>9}{'new fail':>9}{'both':>7}{'numbers':>8}{'random':>7}{'order':>6}{'zero':>5}{'gone':>5}{'>1e-6':>7}{'tests':>6}{'>0.1%':>7}{'tests':>6}{'>1%':>5}")
    for name, field, *_ in PACKAGES:
        d = a.work / name
        row = json.loads((d / "row.json").read_text()) if (d / "row.json").exists() else {"package": name, "field": field, "status": "not run"}
        files = [d / f"{t}.npz" for t in ("old1", "new", "old2", "new2")]
        if not all(f.exists() for f in files):
            print(f"{name:16}{row.get('version', ''):13}{row['status']}")
            out.append({k: row.get(k) for k in ("package", "field", "version", "status")})
            continue
        r = compare(*map(str, files))
        old, new = load(files[0])[0], load(files[1])[0]
        level = {t: [x for x in r["moved"] if x[0] > t] for t in (1e-6, 1e-3, 1e-2)}
        tests = {t: len({x[1][0] for x in v}) for t, v in level.items()}
        c = Counter(old.values())
        broken = sum(o == "passed" and new.get(t) != "passed" for t, o in old.items())
        row = {"package": name, "field": field, "version": row.get("version"), "released": row.get("released"), "changed": row.get("changed"), "old_passed": c["passed"], "old_failed": c["failed"],
               "no_longer_pass": broken, "pass_both": r["green_tests"], "compared": r["comparisons"], "random": r["random_left_out"], "reordered": len(r["reordered"]), "tests_reordered": len({x[1][0] for x in r["reordered"]}), "near_zero": len(r["near_zero"]), "gone": len(r["gone"]), "unreadable": len(r["unreadable"]), "not_kept": r["not_kept"],
               "moved_1e-6": len(level[1e-6]), "tests_1e-6": tests[1e-6], "moved_0.1%": len(level[1e-3]), "tests_0.1%": tests[1e-3], "moved_1%": len(level[1e-2]),
               "where": [[s if s < float("inf") else "new", label(k)] for s, k, *_ in level[1e-6]], "reordered_where": [label(k) for _, k, *_ in r["reordered"]], "near_zero_where": [label(k) for k in r["near_zero"][:20]], "gone_where": [label(k) for k in r["gone"][:20]]}
        out.append(row)
        print(f"{name:16}{row['version']:13}{c['passed']:9}{c['failed']:9}{broken:9}{r['green_tests']:7}{r['comparisons']:8}{r['random_left_out']:7}{row['reordered']:6}{row['near_zero']:5}{row['gone']:5}{len(level[1e-6]):7}{tests[1e-6]:6}{len(level[1e-3]):7}{tests[1e-3]:6}{len(level[1e-2]):5}")
    done = [r for r in out if r.get("pass_both")]
    print(f"\n{len(done)} packages with something to compare; {sum(r['compared'] for r in done)} comparisons in {sum(r['pass_both'] for r in done)} tests that pass before and after; "
          f"{sum(r['tests_1e-6'] for r in done)} of those tests hold a number that moved by more than one part in a million, {sum(r['tests_0.1%'] for r in done)} by more than 0.1%, in {sum(r['tests_0.1%'] > 0 for r in done)} packages; "
          f"{sum(r['tests_reordered'] for r in done)} hold the same numbers in another order; {sum(r['gone'] for r in done)} comparisons were made before and not after")
    if a.json:
        a.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
