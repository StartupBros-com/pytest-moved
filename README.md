# pytest-moved

[![tests](https://github.com/StartupBros-com/pytest-moved/actions/workflows/tests.yml/badge.svg)](https://github.com/StartupBros-com/pytest-moved/actions/workflows/tests.yml) [![real case](https://github.com/StartupBros-com/pytest-moved/actions/workflows/lifelines.yml/badge.svg)](https://github.com/StartupBros-com/pytest-moved/actions/workflows/lifelines.yml)

**Your tests passed. Did the answer change?**

A test passes when a number lands inside its tolerance. It doesn't tell you the number changed.

`pytest-moved` keeps the numbers your tests already compute, so you can compare 2 runs: before and after a dependency update, a refactor, or a fix written by an AI agent. You don't change your tests.

## A real one

lifelines is a survival analysis package. One of its models takes a separate penalty for each variable, as a list in column order. pandas 3 hands the columns back in a different order, so the same script puts the penalty on the wrong variable. All 6 tests of that feature pass before and after. Here's what this prints (test names shortened):

```
6 tests passed before and after. 6 comparisons, 0 random ones left out.
Moved by more than 0.1%: 1.  By less: 0.
      2.108%  0.66988619 -> 0.68431449
            test_penalizer_can_be_an_array_and_check_it_behaves_as_expected
              test_estimation.py:5120  assert abs(cph_array.summary.loc["z", "coef"]) > abs(cph_float.summary.loc["z", "coef"])
Same numbers, another order: 1. Harmless in a loop, but a list matched by position can now mean something else:
            test_penalizer_can_be_an_array
              test_estimation.py:5108  assert_frame_equal(cph_array.summary, cph_float.summary)
1 test holds a number that moved or that is random. Which is it? See "When a result is random" in the README.
```

You don't have to take my word for it. GitHub reruns this case on its own machine: open the latest run of [real case](https://github.com/StartupBros-com/pytest-moved/actions/workflows/lifelines.yml). Or run it yourself in about 3 minutes, with `uv` and `git`:

```
git clone https://github.com/StartupBros-com/pytest-moved && ./pytest-moved/demo/run.sh
```

**Reported so far:** [the lifelines penalty](https://github.com/CamDavidsonPilon/lifelines/pull/1684#issuecomment-8058734226) (reproduced and [fixed in that pull request](https://github.com/huntermills707/lifelines/commit/7ff57b814881fe39ff13e8e698a84b41009a9f52) by its author on December 28, not merged or released yet), [an error bar in pastas that can come out 10,000 times too small](https://github.com/pastas/pastas/issues/1420), and [wrong median survival times in lifelines](https://github.com/CamDavidsonPilon/lifelines/issues/1766) (somebody else opened [a fix](https://github.com/CamDavidsonPilon/lifelines/pull/1781) on December 30, not merged yet).

## Use it

```
pip install git+https://github.com/StartupBros-com/pytest-moved
pytest -o enable_assertion_pass_hook=true --moved-out before.npz
# ...update a library, or change the code...
pytest -o enable_assertion_pass_hook=true --moved-out after.npz
moved before.npz after.npz
```

It's new. Expect rough edges, and please tell me about them.

### On every pull request

```yaml
on: pull_request
jobs:
  numbers:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: StartupBros-com/pytest-moved@main
        with:
          install: pip install ".[test]"
```

It runs your tests on the code from before and after the change and writes what moved on the run's page. [Here's one](https://github.com/StartupBros-com/pytest-moved/pull/1): a change that looks like a tidy-up, passes every test and makes an error bar 11% too small. It only reports. To make the check fail as well, set `fail-above: 1` (percent). Then it also fails when there was nothing to compare at all, and when a line ran more or fewer times and its numbers can't be matched. Tests that break are left to your usual test run.

### When a result is random

Some answers depend on random draws, and a library update can change the draw without making the method any worse. Two steps tell those apart from a real move:

```
moved before.npz after.npz --rerun tests.txt     # writes down the tests that hold a moved or a random number
# in each setup, for N = 1 to 10. $SIDE is before or after
pytest --moved-only tests.txt -o enable_assertion_pass_hook=true --moved-seed $N --moved-out $SIDE$N.npz
moved before.npz after.npz --seeds-before before?*.npz --seeds-after after?*.npz
```

`--moved-seed` shifts the whole-number seeds given to numpy and to Python's `random`, the ones inside libraries included. A random answer counts as moved only when all 10 draws before lie on one side of all 10 draws after. In a long array, where one number out of many could do that by luck, there also has to be a gap between them. If nothing really changed, that happens about once in 20,000 comparisons at most, unless the answer jumps between two far values. With fewer draws luck does it more often, so a random answer that fewer than 10 draws a side got to is listed as one that couldn't be judged. `--fail-above` still fails on such a number if it differs, and says why. Numbers that are missing (NaN) on one side only always count. Numbers beside it that no draw changes are still compared as they are.

## What it reads

- both sides of the comparisons in `numpy.testing` (`assert_allclose`, `assert_array_equal` and 6 more) and `pandas.testing` (frames and series), and of `numpy.allclose`, `isclose` and `array_equal`, `pytest.approx` and `math.isclose`
- the numbers in plain `assert` lines, from the text pytest writes for them (that's what the `-o` option turns on)

Tolerances play no part, so loosening one can't hide a change. (If someone changes a limit written in a plain `assert`, that shows up as an edited line.)

## What it can't do

- It only sees numbers your tests compute. Code no test touches stays invisible.
- "Moved" doesn't mean "wrong". You decide.
- Without the seed runs above, record each setup twice and pass `--again before2.npz --again-after after2.npz`. Numbers that differ between 2 runs of the same setup are then left out, and a real change in one of them goes unseen.
- Some seeds stay as they are: inside compiled code, in jax and torch, and when a generator is seeded again later through its own `.seed()`. Such an answer is compared like a fixed one.
- Each number is measured against itself. If it moved by less than a millionth of the largest number in the same comparison, it's measured against that one, because that's how small rounding is.
- Numbers very close to zero (under 1e-12, or under 1e-6 when the test compares them with zero or with a limit) get no size, because rounding would look like a huge move. If they changed, they're counted on a line of their own.
- From an array of more than 4,096 numbers it keeps an even sample, and from 1 line in a loop it keeps the first 200 comparisons. When pytest shortens the text of a long `assert`, that one isn't kept. `moved` prints how often each of these happened.
- It matches comparisons by test and by the text of the line. If a line was edited, it's compared with the one it replaced and marked, because an expected number that got typed over is just what you want to see. Lines that were replaced by something else, or removed, are listed as gone. A line that ran a different number of times, in a loop for example, is always listed, because there's no telling which time belongs to which. With `fail-above` the check fails if such a line holds a number that isn't on the other side, so adding a case to a loop sets it off too.
- The same numbers in a different order are listed apart from the moved ones. Read that list: a column order that changed is how the lifelines bug shows up.
- Before each test it sets Python's and numpy's global random seeds, so that 1 failing test doesn't shift the random numbers of every later one. That can change a test's own result in 2 cases: it retries on fresh random data, or it counts on a seed set earlier, at the top of its file or by another test. `--moved-no-seed` turns it off.
- While it records, it swaps numpy's, pandas' and `math`'s comparison functions for stand-ins that act the same. Code that checks for one of them with `is`, or pickles one it picked up earlier, can tell the difference.
- To read a plain `assert`, pytest has to turn its values into text even when the test passes. In a few tests that's enough to change the result, because printing the object loads something or keeps it alive. It was 2 tests in the 24 packages of the first trial.
- If your tests were run before without the `-o` option, delete the `__pycache__` folders in your tests first. Otherwise pytest reuses the old compiled files and plain `assert` lines aren't recorded.

## How it was tested

The [first trial](pilot/) covers 24 research packages, 38,920 tests and 236,971 comparisons. It was made with an earlier version of this tool, which measured each move against the largest number in the comparison. The scripts, the results and what didn't work are all there.

This version then ran on 100 research packages ([see them all](https://startupbros-com.github.io/pytest-moved/), and [the data and scripts behind every number](evidence/)). Each stayed at its last release before September 2025, and only the libraries under it moved on to December 2026:

- 202,761 tests pass before and after, and hold 901,475 comparisons.
- 68 of those tests hold a number that moved by more than 0.1%, in 17 packages.
- In 4 of them the answer is wrong (3 causes, the ones reported above). In 40 a real answer moved. 22 aren't results: file sizes, thread counts, rounding. 2 aren't settled.
- 34,193 random numbers changed and stayed inside their usual spread, so they raised no alarm. 799 couldn't be judged.

AI agents made those labels in one pass, and no person has checked them yet.

AI agents wrote most of this code, under my direction. The tests, the trial and the case above are there so you can check it without trusting them or me.

## Licence

MIT. Will Mitchell.
