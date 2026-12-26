# The evidence

Everything behind the numbers in the main README, so you can check them. An AI agent wrote these scripts, ran them and sorted the results, working under Will Mitchell's direction. No person has checked the sorting yet. You need `uv` and `git` to run them, and a later run gets later libraries.

## 100 packages, 16 months of library updates

Each package stays at its last release before September 1, 2025. Only the libraries under it change, to what `pip` would install on December 25, 2026. Its own tests run on both sides.

| | |
|---|---|
| `hundred.md` | one line per package |
| `hundred-results.json` | every package that was tried (the first 100 usable ones count), its libraries, the tests that hold a moved number, and the ones that broke |
| `hundred-labels.json` | what each moved number is: `wrong`, `real`, `not a result` or `unclear`, and why |
| `hundred.py` | the run. The rule for picking packages is at the top, with what 2 dry runs changed |
| `packages.json`, `choose.py`, `fetch.py`, `known.json` | the list it works down, and how it was made |
| `slow.py`, `slow.json` | how much longer 10 of the test suites take with the plugin on. They're 10 of the packages whose test setups were still on the machine afterwards, so not a random pick. lifelines comes out faster only because 3 of its tests stop early |
| `snapshot_plugins.py`, `snapshot-plugins.json` | which of the 100 already use a snapshot plugin such as pytest-regressions or syrupy: none for numbers, 5 for plots (pytest-mpl). It reads each project's code as it was on December 26, 2026, and finds all 4 of the known users it's tested on |
| `rio-tiler-pixels.py` | one of the results on its own: a map tile where 9.4% of the pixels change with the rasterio version. A few seconds |

```
python3 rio-tiler-pixels.py
uv run --no-project --python 3.12 --with numpy python hundred.py WORK --only rio-tiler
```

The raw recordings are too big for this repository.

After the run, the way the recordings are read changed twice: a random answer needs 10 draws a side to be judged (it was 8), and a line that ran a different number of times is always listed. All recordings were counted again with that code, which is the `moved.py` here. The same 68 tests are flagged. `undecided_tests` in the results names 19 tests in 9 packages, 1 of them also among the 68: a number in them differs by more than 0.1%, but fewer than 10 draws a side got to it, so nobody can say yet whether it's chance.

## The same question about libraries that aren't out yet

`hundred-next.json` is the same run one step ahead: each package at its newest release, with today's libraries and then with the test releases of NumPy 2.6, SciPy 2.0 and Astropy 8.1 put in. The labels are in the same `hundred-labels.json`. 330,661 tests pass on both sides and 66 hold a number that moved, 46 of them in arch, where SciPy 2.0's optimizer stops at a slightly different point. None looks wrong. awkward-cpp comes from awkward's repository and ran the same tests again, so it isn't counted and the next package on the list is.

```
uv run --no-project --python 3.12 --with numpy python hundred.py WORK --next --only arch
```

## 38 wrong results that packages admitted

Would it have caught bugs people really shipped? These are 38 wrong results that the first 24 packages admitted in their changelogs and fixed since January 2024. They were picked by reading the changelogs, before any of them was run. The rule is at the top of `known_bugs.json`.

For each one: the package just before the fix and just after it, with the libraries of that day, and on both sides the tests as they stood before the fix.

| Who noticed | Bugs |
|---|---|
| a test, usually because the old wrong answer was written into it | 7 |
| only `pytest-moved`: no test noticed and a number moved | 5 |
| neither | 25 |
| left out: the pull request changed only documentation | 1 |

The same fixes were also run through the examples in each project's documentation, with a prototype. They showed 2 of the 25 that the tests and the plugin both missed: pygam#404 and photutils#2198.

| | |
|---|---|
| `known-bugs-verdicts.json` | who noticed each bug, and why |
| `known-bugs-tests.json` | the tests that failed and the numbers that moved |
| `known-bugs-documentation.json` | the printed values that moved in the documentation |
| `known_bugs.py`, `known_examples.py` | the 2 runs |

A second AI agent judged the 18 cases that showed a failed test or a moved number, without seeing the first labels. It agreed on 15. Of the other 3, 2 labels were changed and 1 stayed. The last 2 cases came in after that and were judged once.

The labels need care: a test can fail after a fix for reasons that have nothing to do with the bug, such as a renamed argument, and those don't count as noticing it.

```
uv run --no-project --python 3.12 --with numpy python known_bugs.py WORK --only scikit-posthocs#99     # 2 minutes
uv run --no-project --python 3.12 --with numpy python known_examples.py WORK2 --only pygam#404         # 30 seconds
```
