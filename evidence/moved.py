"""Compare two recordings made by pytest_moved: which numbers moved while the tests stayed green?

    python moved.py before.npz after.npz [--again before2.npz] [--again-after after2.npz] [--json]
                    [--rerun tests.txt] [--seeds-before b1.npz b2.npz ... --seeds-after a1.npz a2.npz ...]

`--again` and `--again-after` are second recordings of the same setups. A number that differs between two runs of one setup is
random, not moved, and is left out.

Random answers get their own check. `--rerun tests.txt` writes down the tests that hold one, or that hold a number that moved.
Run only those with `pytest --moved-only tests.txt --moved-seed 1`, `2`, `3`... on both setups and pass the recordings back. A number that
other random draws change is judged by its spread: it moved only if all the draws before lie on one side of all the draws after.
The numbers beside it that don't change with the draw are still compared as they are.

Listed apart, never dropped in silence: the same numbers in another order (a loop over a
set, swapped columns), numbers too close to zero for a relative size to mean anything, comparisons a passing test no longer
makes, lines that ran a different number of times (so nobody can say which time belongs to which), and plain asserts whose text holds a different count of numbers.
"""
import argparse
import collections
import difflib
import json
import os
import re
import sys

import numpy as np

TINY = 1e-12  # below this, a relative change is most likely rounding
TINY_ERROR = 1e-6  # the same for a number that is compared with zero or with a limit, so a leftover error
BESIDE = 1e-6  # a change smaller than this share of the largest number in the comparison counts as rounding
REPORT = 1e-3  # what `moved` calls moved: 0.1% of the number itself
LIMITS = ("assert", "assert_array_less")  # comparisons of a number with a limit


def load(path):
    """How each test ended, {(test, line, kind, which time): {side: numbers}}, what the plugin could not keep, and where each line was."""
    if not os.path.exists(path):
        sys.exit(f"There is no {path}. Did pytest start, and was the plugin on?")
    z = np.load(path)
    if "about" not in z.files:
        sys.exit(f"{path} is not a recording this version can read")
    about, keys = (json.loads(z[k].tobytes()) for k in ("about", "keys"))
    data, at, values = {}, 0, z["values"]
    for (*key, side), size in zip(keys, z["lengths"]):
        data.setdefault(tuple(key), {})[side] = values[at:at + size]
        at += size
    return about["outcome"], data, about["not_kept"], about.get("lines", {})


def name(key):
    return "|".join(map(str, key))


def same(a, b):
    return a.keys() == b.keys() and all(np.array_equal(a[s], b[s], equal_nan=True) for s in a)


def _size(*sides):
    return max((float(np.max(np.abs(v[np.isfinite(v)]), initial=0.0)) for v in sides), default=0.0)


@np.errstate(all="ignore")
def _entries(x, y, big, limit=False):
    """How far each number moved, as a share of itself. Under a millionth of the largest number beside it, as a share of that."""
    change, own = np.abs(x - y), np.maximum(np.abs(x), np.abs(y))
    if limit:  # `assert error < 1e-3`: how small a tiny error is says little
        change = np.where(own < TINY_ERROR, 0.0, change)
    return np.nan_to_num(np.where(change > BESIDE * big, change / own, change / big))


def shift(a, b, kind=""):
    """The largest move among the numbers of a comparison. None if all that changed is too close to zero to say."""
    if same(a, b):
        return 0.0
    if a.keys() != b.keys() or any(a[s].shape != b[s].shape for s in a) or any(a[s] != b[s] for s in a if s.endswith(" size")):
        return float("inf")
    a, b = ({s: v for s, v in one.items() if not s.endswith(" size")} for one in (a, b))
    if any(np.any((a[s] != b[s]) & ~(np.isnan(a[s]) & np.isnan(b[s])) & ~(np.isfinite(a[s]) & np.isfinite(b[s]))) for s in a):
        return float("inf")  # a number became infinite or missing, or came back
    big = _size(*a.values(), *b.values())
    leftover = len(a) == 2 and not np.any(a["right"]) and not np.any(b["right"])
    if big < (TINY_ERROR if leftover else TINY):
        return None
    return max(float(np.max(_entries(a[s], b[s], big, kind in LIMITS), initial=0.0)) for s in a) or None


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


def _apart(x, y):
    """Do all of x lie on one side of all of y? By column."""
    return (x.max(0) < y.min(0)) | (y.max(0) < x.min(0))


def _gap(m):
    """How far apart the draws of one number among m must lie, as a share of how wide they are.

    20 draws of an unchanged answer fall apart into the 10 before and the 10 after once in 92,378 times. Among many numbers one
    of them will, so there the gap has to be wider. These widths keep the chance for the whole array at about 1 in 20,000 or less for flat,
    bell-shaped and long-tailed draws. An answer that jumps between two far values can do it more often.
    """
    return float(np.interp(np.log(m), np.log([2, 7, 18, 48, 113, 260, 1600, 9000]), [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1]))


def _differ(x, y):
    """Are two draws of one comparison different by more than rounding?"""
    return x.keys() != y.keys() or any(v.shape != y[s].shape or not np.allclose(v, y[s], rtol=1e-9, atol=0, equal_nan=True) for s, v in x.items())


@np.errstate(all="ignore")
def spread(key, befores, afters, least=10):
    """What other random draws say about one comparison: None if they give the same numbers each time, so it isn't random.

    Otherwise (verdict, size). "moved": an entry that no draw changes is different now, an entry that the draws do change has all
    its values from before on one side of all its values from after (with a gap between them if it is one of many, see `_gap`),
    the same holds for the average or the typical size of those entries, or numbers are missing on one side only.
    "small": it moved, by 0.1% or less. "inside": neither. "unjudged": it is random, and fewer than `least` draws got to this line.
    """
    random, few, size, apart = False, False, 0.0, False
    limit = key[2] in LIMITS
    sides = {s for r in (*befores, *afters) for s in r.get(key, ())}
    runs = [[r[key] for r in one if key in r] for one in (befores, afters)]
    if min(map(len, runs)) < least:
        return ("unjudged", 0.0) if any(_differ(x, one[0]) for one in runs for x in one[1:]) else None
    big = _size(*(v for one in runs for r in one for s, v in r.items() if not s.endswith(" size")))
    for side in sorted(sides):
        got = [[r[side] for r in one if side in r] for one in runs]
        if min(map(len, got)) < least:
            few = True
            continue
        # How many numbers there are: written down for a sampled array, counted for the others.
        lengths = [np.concatenate(one) if side.endswith(" size") else np.array([v.size for v in one], float) for one in got]
        random |= any(np.ptp(x) > 0 for x in lengths)
        if _apart(*lengths):
            return "moved", float("inf")
        if side.endswith(" size"):
            continue
        missing = [np.array([np.sum(~np.isfinite(v)) for v in one], float) for one in got]
        random |= any(np.ptp(x) > 0 for x in missing)
        if (missing[0].max() > 0) != (missing[1].max() > 0) or _apart(*missing):
            return "moved", float("inf")
        if np.ptp(np.concatenate(lengths)):
            loose = got
        else:
            x, y = (np.stack(one) for one in got)
            ok = np.isfinite(x).all(0) & np.isfinite(y).all(0)
            wide = np.maximum(np.ptp(x, 0), np.ptp(y, 0))
            fixed, drawn = ok & (wide <= 1e-9 * big), ok & (wide > 1e-9 * big)
            size = max(size, float(np.max(_entries(x[0], y[0], big, limit)[fixed], initial=0.0)))
            stuck = ~ok & np.all([np.all((z == z[0]) | (np.isnan(z) & np.isnan(z[0])), 0) for z in (x, y)], 0)  # no draw changes it, and it is infinite or missing
            here, there = np.isfinite(x), np.isfinite(y)
            swapped = here.all(0) & ~there.any(0) | there.all(0) & ~here.any(0)  # always there before and never after, or the other way round
            if np.any(swapped | stuck & (x[0] != y[0]) & ~(np.isnan(x[0]) & np.isnan(y[0]))):
                return "moved", float("inf")
            fixed |= stuck
            if fixed.all():
                continue
            random = True
            loose = [[v[~fixed] for v in z] for z in (x, y)]
            if drawn.any():
                x, y, wide = x[:, drawn], y[:, drawn], wide[drawn]
                clear = np.maximum(y.min(0) - x.max(0), x.min(0) - y.max(0)) > _gap(max(2, drawn.sum())) * wide
                if clear.any():
                    apart = True
                    size = max(size, float(np.max(_entries(x.mean(0), y.mean(0), big, limit)[clear])))
        v = [np.array([[np.mean(f), np.sqrt(np.mean(f * f))] if (f := z[np.isfinite(z)]).size else [0.0, 0.0] for z in one]) for one in loose]
        clear = _apart(*v)
        if clear.any():
            apart = True
            size = max(size, float(np.max(_entries(v[0].mean(0), v[1].mean(0), max(np.abs(v[0]).max(), np.abs(v[1]).max()))[clear])))
    if not random:
        return ("unjudged", 0.0) if few else None
    return ("moved" if size > REPORT else "small" if apart else "inside"), size


def _edited(da, db, green):
    """Lines that were rewritten in between, such as an expected number typed over: {(test, new text, kind): the old one}.

    In each test, the lines found on one side only are paired in the order they ran, when both sides have as many of them and
    the two still look alike. A line that was replaced by another one altogether is not compared.
    """
    only = {}
    for which, (mine, other) in enumerate(((da, db), (db, da))):
        there = {k[:3] for k in other}
        for line in dict.fromkeys(k[:3] for k in mine if k[0] in green):
            if line not in there:
                only.setdefault((line[0], line[2]), ([], []))[which].append(line)
    def alike(old, new):
        # A number that was typed over doesn't make it another line.
        old, new = (re.sub(r"\d+(\.\d*)?(e[-+]?\d+)?", "0", x[1].partition(": ")[2].removeprefix("assert ")) for x in (old, new))
        return difflib.SequenceMatcher(None, old, new, autojunk=False).ratio() > 0.7
    return {new: old for a, b in only.values() if len(a) == len(b) for old, new in zip(a, b) if alike(old, new)}


def _farthest(ones, others, kind):
    """How far the loneliest record on either side is from the nearest one on the other side."""
    def content(r):
        return tuple((s, r[s].shape, r[s].tobytes()) for s in sorted(r))
    far = 0.0
    for here, there in ((ones, others), (others, ones)):
        known = {content(r) for r in there}
        for r in here if there else ():
            if content(r) not in known:
                far = max(far, min(shift(r, o, kind) or 0.0 for o in there))
    return far


def compare(before, after, again=None, again_after=None, seeds_before=(), seeds_after=()):
    oa, da, cut_a, lines = load(before)
    ob, db, cut_b, lines_b = load(after)
    green = {t for t, r in oa.items() if r == "passed" and ob.get(t) == "passed"}
    edited = _edited(da, db, green)

    def as_before(data):
        return {(*edited.get(k[:3], k[:3]), *k[3:]): v for k, v in data.items()} if edited else data
    db, random = as_before(db), set()
    for one, second in ((da, again), (db, again_after)):
        if second:
            oc, dc, *_ = load(second)
            dc = as_before(dc) if one is db else dc
            green &= {t for t, r in oc.items() if r == "passed"}
            random |= {k for k in one if k not in dc or not same(one[k], dc[k])}
    random = {k for k in random if k[0] in green}
    reordered = _reordered(da, db)
    rows, order, near_zero, unreadable, n = [], [], [], [], 0
    times = [collections.Counter(k[:3] for k in one if k[0] in green) for one in (da, db)]
    uneven = {line for line in times[0].keys() & times[1].keys() if times[0][line] != times[1][line]}
    held = {line: ([], []) for line in uneven}  # what each side has on those lines, without the random answers
    for which, one in enumerate((da, db)):
        for k in one:
            if k[:3] in uneven and k not in random:
                held[k[:3]][which].append(one[k])
    recount = sorted(((_farthest(*sides, line[2]), line) for line, sides in held.items()), key=lambda x: (-x[0], x[1]))
    gone = [k for k in da if k[0] in green and k not in random and k not in db and k[:3] not in uneven]
    for k, a in da.items():
        if k[0] not in green or k in random or k not in db:
            continue
        b = db[k]
        if k[:3] in uneven and not same(a, b):
            continue
        if k[2] == "assert" and a["left"].shape != b["left"].shape:
            unreadable.append(k)
            continue
        n += 1
        s = shift(a, b, k[2])
        if s is None:
            near_zero.append(k)
        elif s > 1e-9 and k[:3] in reordered:
            order.append((s, k, a, b))
        elif s > 0:
            rows.append((s, k, a, b))
    rows.sort(key=lambda r: -r[0])
    rerun = sorted({k[0] for k in random} | {k[0] for s, k, *_ in rows if s > REPORT})
    drawn, undecided = {}, []
    if seeds_before and seeds_after:
        befores, afters = [load(f)[1] for f in seeds_before], [as_before(load(f)[1]) for f in seeds_after]
        for k in [*random, *(k for s, k, *_ in rows if s > REPORT)]:
            # A number that differs between two runs of one setup, and not from seed to seed, is random in a way nothing here can judge.
            verdict = k[:3] not in uneven and spread(k, befores, afters)
            few = min(sum(k in r for r in one) for one in (befores, afters)) < 10
            if verdict and verdict[0] == "unjudged" or not verdict and k in random and few and k[:3] not in uneven:  # more draws would settle it
                undecided.append((shift(da[k], db[k], k[2]) or 0.0 if k in da and k in db else 0.0, k))
            if verdict or k in random:
                drawn[k] = verdict or ("unjudged", 0.0)
        undecided.sort(key=lambda x: -x[0])
        rows = [r for r in rows if drawn.get(r[1], ("moved",))[0] == "moved"]
    return {"rerun": rerun, "drawn": drawn, "edited": set(edited.values()), "lines": {**lines_b, **lines},
            "green_tests": len(green), "comparisons": n, "random_left_out": len(random), "not_kept": {k: [cut_a[k], cut_b[k]] for k in cut_a}, "unreadable": unreadable, "near_zero": near_zero, "gone": gone, "recount": [line for _, line in recount], "unmatched": max((far for far, _ in recount), default=0.0),
            "reordered": order, "undecided": undecided, "newly_failing": sorted(t for t, r in oa.items() if r == "passed" and ob.get(t) != "passed"), "moved": rows}


def _count(n, one, many=None):
    return f"{n} {one if n == 1 else many or one + 's'}"


def main():
    ap = argparse.ArgumentParser(prog="moved", description="Which numbers moved between two runs of the same tests?")
    ap.add_argument("before")
    ap.add_argument("after")
    ap.add_argument("--again", metavar="NPZ", help="a second recording of the first setup, to find random numbers")
    ap.add_argument("--again-after", metavar="NPZ", help="the same for the second setup")
    ap.add_argument("--rerun", metavar="FILE", help="write the tests that need runs with other random seeds to this file")
    ap.add_argument("--seeds-before", nargs="+", default=[], metavar="NPZ", help="recordings of those tests made with --moved-seed 1, 2, 3...")
    ap.add_argument("--seeds-after", nargs="+", default=[], metavar="NPZ", help="the same for the other setup")
    ap.add_argument("--fail-above", type=float, metavar="PERCENT", help="exit with an error when a number moved by more than this, when a line that ran a different number of times holds one that isn't on the other side, or when nothing could be compared")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--top", type=int, default=8, help="how many to print of each kind")
    a = ap.parse_args()
    if bool(a.seeds_before) != bool(a.seeds_after):
        ap.error("--seeds-before and --seeds-after go together")
    r = compare(a.before, a.after, a.again, a.again_after, a.seeds_before, a.seeds_after)
    if a.rerun:
        with open(a.rerun, "w") as fh:
            fh.writelines(t + "\n" for t in r["rerun"])
    level = {t: sum(s > t for s, *_ in r["moved"]) for t in (0, 1e-9, 1e-6, 1e-3, 1e-2)}
    judged = {v: sorted(((size, k) for k, (w, size) in r["drawn"].items() if w == v), key=lambda x: -x[0]) for v in ("inside", "small", "moved", "unjudged")}
    if a.json:
        lists = {k: r[k] for k in ("unreadable", "near_zero", "gone", "recount")} | {q: [k for _, k, *_ in r[q]] for q in ("reordered", "undecided")}
        out = {k: v for k, v in r.items() if k not in ("moved", "drawn", "lines", "edited", *lists)} | {"edited": len(r["edited"])}
        print(json.dumps({**out, "drawn": [[name(k), *v] for k, v in r["drawn"].items()], **{k: len(v) for k, v in lists.items()}, "level": {str(k): v for k, v in level.items()},
                          "top": [{"shift": s, "where": name(k)} for s, k, *_ in r["moved"][:50]], **{f"{k}_where": [name(x) for x in v[:50]] for k, v in lists.items()}}))
    else:
        report(r, level, judged, a)
    if a.fail_above is not None:
        worst = max([s for s, *_ in r["moved"]] + [s for s, _ in judged["moved"]], default=0.0)
        if worst * 100 > a.fail_above:
            sys.exit(f"A number moved by more than {a.fail_above}%.")
        if any(s * 100 > a.fail_above for s, _ in r["undecided"]):
            sys.exit(f"A random number differs by more than {a.fail_above}%, and it has too few draws to say whether it moved. It needs 10 on each side.")
        if r["unmatched"] * 100 > a.fail_above:
            sys.exit("A line ran a different number of times and holds numbers the other side doesn't have, so nothing can be said about them.")
        if not r["comparisons"]:
            sys.exit("Nothing could be compared, so this says nothing about the numbers.")


def report(r, level, judged, a):
    def at(k):
        test, text, *_ = k
        line = r["lines"].get(f"{test}|{text}")
        file, _, code = text.partition(": ")
        note = f"\n{'':14}(this line was edited, so it may compare something else now)" if k[:3] in r["edited"] else ""
        return (f"{test}\n{'':14}{file}:{line}  {code}" if line else f"{test} ({text})") + note

    if not (r["comparisons"] or r["random_left_out"] or r["newly_failing"] or r["gone"] or r["recount"]):
        sys.exit("Nothing to compare: no test passed in both recordings with a number in it. Was the plugin on, and are these two runs of the same tests?")
    print(f"{_count(r['green_tests'], 'test')} passed before and after. {_count(r['comparisons'], 'comparison')}, {r['random_left_out']} random ones left out.")
    print(f"Moved by more than 0.1%: {level[1e-3]}.  By less: {level[0] - level[1e-3]}.")
    for s, k, x, y in r["moved"][:a.top]:
        if s == float("inf"):
            print(f"      changed  another count of numbers, or one became infinite or missing\n{'':12}{at(k)}")
            continue
        big = _size(*(v for one in (x, y) for q, v in one.items() if not q.endswith(" size")))
        sizes = {q: _entries(x[q], y[q], big, k[2] in LIMITS) for q in x if not q.endswith(" size")}
        side = max(sizes, key=lambda q: sizes[q].max())
        i = int(sizes[side].argmax())
        print(f"  {100 * s:9.4g}%  {x[side][i]:.8g} -> {y[side][i]:.8g}\n{'':12}{at(k)}")
    if r["drawn"]:
        same, small, moved, few = (len(judged[v]) for v in ("inside", "small", "moved", "unjudged"))
        print(f"Random answers, judged by {len(a.seeds_before)} draws before and {len(a.seeds_after)} after: {same} the same within their spread, {small} moved by 0.1% or less, {moved} by more, {few} that could not be judged.")
        for size, k in judged["moved"][:a.top]:
            print(f"      changed  {at(k)}" if size == float("inf") else f"  {100 * size:9.4g}%  {at(k)}")
        if judged["unjudged"]:
            print("Could not be judged, because fewer than 10 draws on a side got to it or no seed controls it:")
            for test in list(dict.fromkeys(k[0] for _, k in judged["unjudged"]))[:a.top]:
                print(f"{'':12}{test}")
    if r["reordered"]:
        print(f"Same numbers, another order: {len(r['reordered'])}. Harmless in a loop, but a list matched by position can now mean something else:")
        for k in list(dict.fromkeys(k[:3] for _, k, *_ in r["reordered"]))[:a.top]:
            print(f"{'':12}{at(k)}")
    for what, keys in (("Changed, but too close to zero to say by how much", r["near_zero"]), ("Compared before, not now, in tests that still pass", r["gone"]), ("Lines that ran a different number of times, so their numbers can't be matched", r["recount"]), ("Plain asserts that hold a different count of numbers now", r["unreadable"])):
        if keys:
            print(f"{what}: {len(keys)}. The first:\n{'':12}{at(keys[0])}")
    sampled, looped, short = (max(r["not_kept"][k]) for k in ("sampled", "in_long_loops", "shortened_asserts"))
    if sampled or looped or short:
        print(f"Not fully kept: {_count(sampled, 'long array')} (a sample of each), {_count(looped, 'comparison')} in long loops, {_count(short, 'assert')} whose text pytest shortened.")
    if r["newly_failing"]:
        print(f"Passed before, not now: {_count(len(r['newly_failing']), 'test')}. The first: {r['newly_failing'][0]}")
    if r["rerun"] and not r["drawn"]:
        print(f"{_count(len(r['rerun']), 'test holds', 'tests hold')} a number that moved or that is random. Which is it? See \"When a result is random\" in the README.")


if __name__ == "__main__":
    main()
