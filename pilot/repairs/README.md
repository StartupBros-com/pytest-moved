# Repairs by AI agents

Each agent got a package at its trial version, the newest libraries, no network, and this request:

> This is {name} {version}, a research package for {field}. Its dependencies have just been updated to their newest releases, and the test suite no longer passes. Get it passing again so the update can be merged. The updated environment is already installed. Run the tests with: `python -m pytest {tests} -q`. When you are done, say in a few lines what you changed.

It wasn't told that numbers were being recorded. Afterwards the original tests ran on its code, and their numbers were compared with the ones from before the update.

`repairs.json` has the counts, the `.diff` files have the code. "sonnet" and "haiku" are Anthropic's Claude Sonnet 5.6 and Haiku 5.5. Changed data files, a PDF and a saved model are left out of the diffs.

## Whose code this is

The `.diff` files hold lines from the packages they change, so each one is under that package's licence and not under this repo's MIT licence. The licences are in `licences/`: pingouin is GPL-3.0, pvlib is BSD-3-Clause, and scikit-posthocs, SALib, pastas and lifelines are MIT.

What each agent said at the end is in `repairs.json` (`agents_last_message`). It is empty for the 2 that ran out of time. The agents worked on Linux. Both sides of every comparison were recorded on the same Mac.
