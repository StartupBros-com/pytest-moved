"""Compare two recordings made by pytest_moved: which numbers moved while the tests stayed green?

    python moved.py before.npz after.npz [--again before2.npz] [--again-after after2.npz] [--json]

`--again` and `--again-after` are second recordings of the same setups. A number that differs between two runs of one setup is
random, not moved, and is left out. Listed apart, never dropped in silence: the same numbers in another order (a loop over a
set, swapped columns), numbers too close to zero for a relative size to mean anything, comparisons a passing test no longer
makes, and plain asserts whose text holds a different count of numbers.
"""
import argparse
import json
import sys

import numpy as np

TINY = 1e-12  # below this, a relative change is most likely rounding
TINY_ERROR = 1e-6  # the same for a number that is compared with zero, so a leftover error


def load(path):
    """How each test ended, {(test, line, kind, which time): {side: numbers}}, and what the plugin could not keep."""
    z = np.load(path)
    if "about" not in z.files:
        sys.exit(f"{path} is not a recording this version can read")
    about, keys = (json.loads(z[k].tobytes()) for k in ("about", "keys"))
    data, at, values = {}, 0, z["values"]
    for (*key, side), size in zip(keys, z["lengths"]):
        data.setdefault(tuple(key), {})[side] = values[at:at + size]
        at += size
    return about["outcome"], data, about["not_kept"]


def name(key):
    return "|".join(map(str, key))


def same(a, b):
    return a.keys() == b.keys() and all(np.array_equal(a[s], b[s], equal_nan=True) for s in a)


def _size(*sides):
    return max((float(np.max(np.abs(v[np.isfinite(v)]), initial=0.0)) for v in sides), default=0.0)


def shift(a, b):
    """Largest change, relative to the largest number in the comparison, before or after. None if all of it is close to zero."""
    if same(a, b):
        return 0.0
    if a.keys() != b.keys() or any(a[s].shape != b[s].shape for s in a) or any(a[s] != b[s] for s in a if s.endswith(" size")):
        return float("inf")
    a, b = ({s: v for s, v in one.items() if not s.endswith(" size")} for one in (a, b))
    if any(np.any((a[s] != b[s]) & ~(np.isnan(a[s]) & np.isnan(b[s])) & ~(np.isfinite(a[s]) & np.isfinite(b[s]))) for s in a):
        return float("inf")  # a number became infinite or missing, or came back
    with np.errstate(all="ignore"):
        change = max(float(np.nanmax(np.abs(np.where(np.isfinite(a[s]), a[s] - b[s], 0.0)), initial=0.0)) for s in a)
    scale = _size(*a.values(), *b.values())
    leftover = len(a) == 2 and not np.any(a["right"]) and not np.any(b["right"])
    return None if scale < (TINY_ERROR if leftover else TINY) else change / scale


@np.errstate(all="ignore")
def _reordered(da, db):
    """Lines of a test that hold the same numbers before and after, in another order."""
    groups = {}
    for which, data in enumerate((da, db)):
        for k, sides in data.items():
            groups.setdefault(k[:3], ([], []))[which].extend(sides.values())
    found = set()
    for g, (a, b) in groups.items():
        if a and b:
            x, y = np.sort(np.concatenate(a)), np.sort(np.concatenate(b))
            if x.shape == y.shape and np.all((x == y) | (np.isnan(x) & np.isnan(y)) | (np.abs(x - y) <= 1e-9 * np.abs(x)) | (np.maximum(np.abs(x), np.abs(y)) < TINY)):
                found.add(g)
    return found


def compare(before, after, again=None, again_after=None):
    oa, da, cut_a = load(before)
    ob, db, cut_b = load(after)
    green = {t for t, r in oa.items() if r == "passed" and ob.get(t) == "passed"}
    random = set()
    for one, second in ((da, again), (db, again_after)):
        if second:
            oc, dc, _ = load(second)
            green &= {t for t, r in oc.items() if r == "passed"}
            random |= {k for k in one if k not in dc or not same(one[k], dc[k])}
    random = {k for k in random if k[0] in green}
    reordered = _reordered(da, db)
    rows, order, near_zero, unreadable, n = [], [], [], [], 0
    gone = [k for k in da if k[0] in green and k not in random and k not in db]
    for k, a in da.items():
        if k[0] not in green or k in random or k not in db:
            continue
        b = db[k]
        if k[2] == "assert" and a["left"].shape != b["left"].shape:
            unreadable.append(k)
            continue
        n += 1
        s = shift(a, b)
        if s is None:
            near_zero.append(k)
        elif s > 1e-9 and k[:3] in reordered:
            order.append((s, k, a, b))
        elif s > 0:
            rows.append((s, k, a, b))
    rows.sort(key=lambda r: -r[0])
    return {"green_tests": len(green), "comparisons": n, "random_left_out": len(random), "not_kept": {k: [cut_a[k], cut_b[k]] for k in cut_a}, "unreadable": unreadable, "near_zero": near_zero, "gone": gone,
            "reordered": order, "newly_failing": sorted(t for t, r in oa.items() if r == "passed" and ob.get(t) != "passed"), "moved": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("before")
    ap.add_argument("after")
    ap.add_argument("--again")
    ap.add_argument("--again-after")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--top", type=int, default=8)
    a = ap.parse_args()
    r = compare(a.before, a.after, a.again, a.again_after)
    level = {t: sum(s > t for s, *_ in r["moved"]) for t in (0, 1e-9, 1e-6, 1e-3, 1e-2)}
    if a.json:
        lists = {k: r[k] for k in ("unreadable", "near_zero", "gone")} | {"reordered": [k for _, k, *_ in r["reordered"]]}
        print(json.dumps({**{k: v for k, v in r.items() if k != "moved" and k not in lists}, **{k: len(v) for k, v in lists.items()}, "level": {str(k): v for k, v in level.items()},
                          "top": [{"shift": s, "where": name(k)} for s, k, *_ in r["moved"][:50]], **{f"{k}_where": [name(x) for x in v[:50]] for k, v in lists.items()}}))
        return
    if not (r["comparisons"] or r["newly_failing"] or r["gone"]):
        sys.exit("Nothing to compare: no test passed in both recordings with a number in it. Was the plugin on, and are these two runs of the same tests?")
    print(f"{r['green_tests']} tests passed before and after. {r['comparisons']} numbers or arrays compared, {r['random_left_out']} random ones left out.")
    print(f"Moved by more than 0.1%: {level[1e-3]}.  More than one part in a million: {level[1e-6]}.  At all: {level[0]}.")
    for s, k, x, y in r["moved"][:a.top]:
        test, where, kind, nth = k
        if s == float("inf"):
            print(f"        new   a different count of numbers, or one became infinite or missing   {test} ({where}, {kind} #{nth})")
            continue
        side = max(x, key=lambda q: np.nanmax(np.abs(x[q] - y[q]), initial=0))
        i = int(np.nanargmax(np.abs(x[side] - y[side])))
        print(f"  {100 * s:9.4g}%  {x[side][i]:.8g} -> {y[side][i]:.8g}   {test} ({where}, {kind} #{nth})")
    if r["reordered"]:
        print(f"Same numbers, another order: {len(r['reordered'])}. Harmless in a loop, but a list matched by position can now mean something else:")
        for test, where, _ in list(dict.fromkeys(k[:3] for _, k, *_ in r["reordered"]))[:a.top]:
            print(f"    {test} ({where})")
    for what, keys in (("Changed, but too close to zero to say by how much", r["near_zero"]), ("Compared before, not now, in tests that still pass", r["gone"]), ("Plain asserts that hold a different count of numbers now", r["unreadable"])):
        if keys:
            print(f"{what}: {len(keys)}. First: {keys[0][0]} ({keys[0][1]})")
    sampled, looped, short = (max(r["not_kept"][k]) for k in ("sampled", "in_long_loops", "shortened_asserts"))
    if sampled or looped or short:
        print(f"Not fully kept: {sampled} long arrays (a sample of each), {looped} comparisons in long loops, {short} asserts whose text pytest shortened.")
    if r["newly_failing"]:
        print(f"Passed before, not now: {len(r['newly_failing'])}")


if __name__ == "__main__":
    main()
