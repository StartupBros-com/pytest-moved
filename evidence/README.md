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

## Can an AI agent write the inputs that no test tries?

25 of the 37 got past both the tests and the plugin, mostly because no test used the input that goes wrong. So AI agents (Claude Sonnet 5.6) wrote more inputs, and no expected answers. Each test hands what comes back to `keep()`, which compares it with itself. The version before the change supplies the answers, so the AI never says what's right.

Each rule was committed before any input was written, and is at the top of its script. The first file each agent handed in counts, except the one in `blind/not_blind_photutils.py`, whose writer had read that unseen bugs exist.

| What the agent saw | What showed | |
|---|---|---|
| **The package only.** Up to 150 tests spread over it, not told that anything is wrong | 5 of the 25 bugs | `blind_inputs.py`, `agent-inputs/blind*` |
| **The package and the change.** Up to 20 tests aimed at the changed code, not told it's a fix | 22 of the 25 | `aimed_inputs.py`, `agent-inputs/aimed*` |

22 is a best case. The changes shown were the fixes, and a fix points at its own bug, sometimes in a comment. The agents may also have met some of these packages' fixes in training.

An agent that wrote none of the inputs judged which moved numbers are the real bug. In the second run it said 23. One of those isn't counted, because the plugin printed only a changed array size there. The other 2 are a case the plugin lists as "same numbers, another order", and one where nothing moved by more than 0.1%. Reasons for all 25 are in `agent-inputs/aimed-verdicts.json`.

This way of testing isn't new. [Testora](https://arxiv.org/abs/2503.18597) and [DiffTestGen](https://arxiv.org/abs/2607.16024) do it for pull requests in general.

### Aimed at the 10 AI repairs

The same thing, on the repairs in `../pilot/repairs`: `aimed_repairs.py`, `agent-inputs/repairs*`. This is the fairer test, because nobody knew what it would find. A number moved in 9 of the 10. Another agent sorted the moved numbers into 41 findings: the new answer is worse in 7, the old one was wrong in 15, both are defensible in 10, and 9 aren't results. It checked most of them with its own calculation, and `repairs-verdicts.json` says how for each.

The 7 are in 3 of the 10 repairs:

- **lifelines.sonnet.1: patients with no date of death become deaths.** No test in lifelines shows it, before or after the repair. `lifelines_repair.py` shows it in 15 seconds. The same repair also turns survival times given as numpy day counts into nanoseconds. This agent ran out of time, but the tests don't show that either: it had made 2 small edits to other tests, and with those in, everything that passed before the update passes again. The same mistake was in a public pull request that adds pandas 3 to lifelines, from June 15 until its author fixed it on December 28, 2026, with all 89 tests of those helper functions passing. `lifelines_pull_request.py` shows both versions in about a minute. Only the author knows whether AI wrote any of it.
- **pingouin.haiku.2 and pingouin.sonnet.1: a less exact Wilcoxon p-value** on small samples with ties. The tests had shown this one, as a move from 0.2881 to 0.2858, and `wilcoxon_repair.py` shows how much it matters. On made-up ratings from 8 to 13 people the p-value moves in about 9 samples out of 10. In about 1 to 3 out of 100 it drops below 0.05 when the exact one doesn't.
- **pingouin.haiku.2: `logistic_regression` with `C` set.** It used to ignore `C` unless you also picked a penalty. Now it silently fits a penalised model and reports the errors as if it hadn't. You could argue about this one.

```
python3 lifelines_repair.py
python3 lifelines_pull_request.py
uv run --no-project --python 3.12 --with numpy --with scipy==1.18.1 python wilcoxon_repair.py
uv run --no-project --python 3.12 --with numpy python aimed_repairs.py WORK stage && uv run --no-project --python 3.12 --with numpy python aimed_repairs.py WORK grade agent-inputs/repairs
```
