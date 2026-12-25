# The pilot, December 24, 2026

Made with version 0.0.1 of the tool, which is kept here beside the scripts (`pytest_moved.py`, `moved.py`). It couldn't judge random answers by their spread yet, and it measured each move against the largest number in the comparison.

24 research packages, each held at its last release before September 1, 2025. Only the libraries under them change: from what pip would have installed that day to what it installs now. Each package's own tests run 4 times, twice per setup.

An AI agent wrote these scripts, ran them and sorted the results, working under Will Mitchell's direction. No person has checked the sorting yet.

| | |
|---|---|
| `trial.py` | builds both setups for each package and records its tests |
| `table.py`, `table.json` | the table, recounted from the recordings |
| `moved-tests.md` | the 41 passing tests that hold a number that moved by more than 0.1%, and what each one was |
| `control.py`, `control.json` | every suite once more without the plugin, to see whether recording changes any result |
| `mutate.py`, `describe.py`, `planted.txt` | 40 small mistakes planted in each of 7 packages: caught by the tests, seen only in the numbers, or neither. 5 runs per package have nothing planted, as a control |
| `repairs/`, `judge.py` | AI agents repairing packages that the update broke: the code each one wrote, and whether any number moved |
| `bots.py`, `bots.txt` | the update pull requests bots got merged in these 24 projects in a year, and which ones change a numerical library |
| `weekly.py`, `weekly.json`, `weekly.txt` | the six packages where a number moved, stepped forward one week at a time: when each flag first appears |
| `replay.py`, `replay.json` | the 15 of those that do, all in MetPy, replayed one at a time. Nothing moved, not even in the last digit |
| `people.py`, `people.txt` | how many people wrote 80% of last year's commits |
| `versions/` | the exact library versions on each side |

```
python3 pilot/trial.py WORK --only emcee       # one package, a few minutes
WORK/emcee/old/bin/python pilot/table.py WORK  # recount from the recordings
python3 pilot/mutate.py WORK --only emcee      # planted mistakes
python3 pilot/control.py WORK                  # the same suites without the plugin
python3 pilot/judge.py WORK pilot/repairs      # the original tests on each repair
python3 pilot/replay.py WORK2                  # MetPy's real updates, one at a time
python3 pilot/weekly.py WORK3 --from WORK      # six packages, every Monday for 16 months, about 2 hours
python3 pilot/people.py                        # needs the GitHub CLI, signed in
```

You need `uv` and `git`. A later run gets later libraries, so its numbers will differ from the ones here.

Two things to know when reading the table. A scientific package can fail its tests for dull reasons, such as a missing optional library, and those tests aren't compared. And this is the last of several full runs. Two rounds of code review and a control run found faults in the harness and in the plugin along the way (listed at the top of `trial.py`), and each time everything that depended on them was run again.
