# The 41 passing tests that hold a number that moved by more than 0.1%

Sorted by an AI agent on 2026-12-24, from the recordings, the test code and, where it mattered, a run outside the tests. Not yet looked at by a person.

| Kind | Tests | Which |
|---|---:|---|
| The new answer is wrong | 3 | lifelines `test_penalizer_can_be_an_array_and_check_it_behaves_as_expected`; pastas `test_to_file_and_load`, `test_copy` (one cause) |
| A real answer moved | 3 | photutils `test_iterative_psf_photometry_mode_new`, `test_psf_photometry`; lifelines `test_swapping_order_of_columns_in_a_df_is_okay` |
| Same seed, another random path | 25 | all umap-learn |
| Not a result | 10 | arviz: 5 sizes of saved animation files, 2 simulated bands; networkx `test_three_nodes[lobpcg]`: an ordering that may come out either way round; photutils `test_iterative_psf_photometry_mode_all`, `test_make_psf_model[kwargs3-tols3]`: leftovers near zero |

## lifelines 0.30.0, penalty on the wrong variable
- pandas 2.3.2 to 3.1.2 alone does it. `DataFrame.combine_first` no longer sorts the columns, so `add_covariate_to_timeline` returns them in another order, and a list of penalties is matched by position.
- `load_dfcv()`, penalizer `[0, 0.01]`: group 1.818301 to 1.73212, z 0.669886 to 0.684314.
- Same on the branch of lifelines pull request 1684 (head 755db6f1) with pandas 3.1.2. In its own test run there, 531 pass and 6 fail; the column-order tests and the penalty test pass. Of the 6, 5 also fail on the base branch with pandas 2.3.2.
- Restoring the sorted order after `combine_first` brings both numbers back, on both pandas versions.
- lifelines 0.30.3 requires pandas below 3.

## pastas 1.10.1, an error bar 26,000 times too small
- `rch_a`: optimal 154.75313 to 154.75360, stderr 28.659 to 0.00108.
- The response length is a whole number of days. At the new optimum it changes from 1068 to 1069 within 0.00001 of the fitted value, and the solver's numerical derivative steps over that edge. The derivative's size is 0.0101 for a step of 0.1 and 73.6 for the solver's step of 2.3e-6.
- No single library does it. Not pandas, scipy or numba alone, and not numpy, numba and scipy together. It takes pandas as well. What changed is only where the fit stops in the last digits.
- The update did not create it. It is a fault in pastas that any fit can hit, and it is still in pastas 2.0.1, the current release.
  - Same model, 300 refits from starting values up to 1% apart, an error bar under half or over twice the usual one: 2 of 300 (1.10.1, old libraries), 0 of 300 (1.10.1, new libraries), 4 of 300 (2.0.1, new libraries).
  - Made-up daily data and one exponential response (`pastas-error-bars.py`), error bar under half the usual one: 12 of 300 (1.10.1, old libraries), 15 of 300 (2.0.1). Usual 1.3468, smallest 0.000064. All 15 are between 0.000064 and 0.000100, so at least 13,000 times too small (run again on 2026-12-24 with pastas 2.0.1, pandas 3.1.2, numpy 2.5.5). With `jac="3-point"` 55 of 300, with `jac="cs"` 0 of 300.
- pastas issue 1318 (August 2026) is the maintainers working out why confidence intervals "seem too small" and going back to `"2-point"`. Issue 749 (April 2024 to May 2026) is users and maintainers seeing different answers across library versions. Whether either has this cause is not shown.

## photutils 2.2.0
- Fitted brightness by up to about 0.01 on 540, quoted errors by up to 0.9% of themselves (0.7032 to 0.6967). Upgrading astropy 7.1.0 to 8.0.3 alone reproduces it, and so does 8.0.1 to 8.0.2 alone. The notes for 8.0.2 (October 15, 2026) say it fixed the step size its fitters use to estimate slopes, so the new numbers are probably the better ones. Far smaller than the error bars.

## Same numbers, another order: 12 more tests
- lifelines 6: `test_penalizer_can_be_an_array`, `test_that_id_col_is_optional`, `test_ctv_fitter_will_handle_trivial_weight_col`, `test_doubling_the_weights_halves_the_variance`, and 2 tests of the order covariates are added in. All 6 are the column swap: sorting the columns after `combine_first`, that one line and nothing else, clears all 6 and both moved penalties.
- networkx 4: `test_digraph2`, `test_digraph3` (maximum flow) and `test_disconnected` for two solvers, the order nodes or edges come in.
- pastas 1: `test_residuals_with_normalize`.
- umap-learn 1: `test_umap_inverse_transform_on_iris`.

## Planted mistakes (`planted.txt`, `mutate.py`)
40 in each of 7 packages, seed 20261224: tests caught 189, only the numbers 17, neither 74. In 5 more runs per package with nothing planted, nothing was flagged in all 35. lifelines was planned as the eighth and gave nothing, because its tests load their own copy of the package.

The 17 (`describe.py` prints each one):
- emcee 6: 5 change how the sampler proposes its next step, and some of those may still be valid samplers. The 1% constant in `autocorr.py` is a real error.
- photutils 4: the star brightness formula in `starfinder.py` (× to ÷), the Gini kernel in `stats.py`, an id column that starts at -1, a 1% constant.
- SALib 3: the number of points skipped in the Saltelli sampler, a sign in a convergence check and a sign in a linear solve, both in `hdmr.py`.
- networkx 2: drawing layout.
- MetPy 1: a heat-index threshold, 1%.
- lmfit 1: the spacing of a printed report.

An earlier run said 216, 13 and 51. It was wrong: parallel runs shared one copy of the source, so a mistake planted in one could be "caught" in another.

Neither, 74: nobody has sorted these one by one. Read from `describe.py`: some can't change a result (`<` to `<=` on a random draw in emcee `mh.py`, `>` to `>=` on a temperature in MetPy `thermo.py`). Others are real errors in code the tests run and never look at (SALib `hdmr.py`, where a confidence interval is a product and became a quotient, and lmfit `lineshapes.py`, where a peak shape changed its formula).

## The pvlib repair
`test_fit_cec_sam` fits 6 values for a solar panel with nrel-pysam and compares them with stored ones, 5% tolerance. nrel-pysam 7.1.0 gives `Adjust` 2.227 against the stored 2.3 and passes. 8.0.0 gives 1.5068 and fails. The other 5 values move by at most 9%. The agent added the new values to the test as expected. Checked separately, by an AI: both sets reproduce the operating points and the temperature figures on the panel's datasheet about equally well. With the original tests the plugin can't show this one, because that test fails. With the agent's edited test it does: see `repairs/README.md`. The planned workflow runs both and stops on an edited test.

## Week by week (`weekly.py`, `weekly.json`, `weekly.txt`)
The outside question was: when would a weekly run have flagged each of the 41, and did a maintainer or user notice first? The 6 packages, at the version used in the trial, with whatever pip would have picked on each Monday from 2025-09-01 to 2026-12-21. 322 weekly updates in all, whole test suites, second runs where something moved.

| Package | Updates | Raise a flag | First flags of the 41 | Who noticed first |
|---|---:|---:|---|---|
| lifelines | 62 | 2 | penalty 2026-01-26 (pandas 3.0.0), median 2026-06-22 (numpy 2.5.0, scipy 1.18.0) | the plugin, by 9 days: pandas 3 was held back in 0.30.1 on 2026-02-04. No report of the penalty itself found |
| pastas | 57 | 1 | both 2026-10-26 (pandas 3.1.0) | users: issue 1318 is from 2026-08-07 |
| photutils | 68 | 1 | all 4 on 2026-10-19 (astropy 8.0.2) | no report found. astropy's own notes explain it |
| umap-learn | 46 | 4 | 10 on 2025-09-22, 8 on 2025-12-15, 7 on 2026-01-12 | the plugin, by 10 weeks for the first: see below |
| arviz | 56 | 4 | 2 on 2026-01-12, 5 on 2026-06-15 | not results |
| networkx | 33 | 11 | 1 | not a result: 2 versions of one test that can come out in either order |

- **A test that breaks and comes back.** The first version compared each week with the week before and missed both pastas tests: pandas 3.0 broke them from January to October 2026, and pandas 3.1 brought them back green with the wrong error bar. Now a returning test is compared with the last week it passed. 151 came back that week, 2 are flagged, both the error bar.
- **A plain install of lifelines** with nothing newer than 2026-01-20 gives group 1.8183, z 0.6699. With 2026-01-22 it gives 1.7321 and 0.6843. pandas 3.0.0 came out on 2026-01-21.
- **umap-learn, September 22, 2025.** numba 0.61.2 to 0.62.0 alone moves the same 11 tests. On December 5 a user asked why the same code and data drew a different map and traced it to that numba version (umap issue 1232). In March 2026 another user found that some points get an infinite width. We see it too: 5 of 200 with numba 0.62.0 and 0.68.1, none with 0.61.2, none in umap-learn 0.6.1.
- **But the flags are not that bug.** With only the two `fastmath` settings patched, the infinite widths go away and all 11 tests still move by the same amounts. umap's test data never produces an infinite width. So the plugin points at the right update and can't show the bug.
- **How many of the 23 weekly flags are noise: 15.** 11 are networkx, 4 are arviz (saved-file sizes, animation sizes, simulated bands). Counting the notes about reordered numbers as well, 33 weeks say something, 21 of them networkx.
- **Dropped comparisons.** In the 322 steps, no plain assert changed its count of numbers. 14 comparisons disappeared, all in one arviz week (2025-11-17), and 4 were too close to zero to size.
- **Test releases.** pandas 3.0.0rc0 came out on 2025-12-03. With lifelines 0.30.0 and rc0, rc1 or rc2 a plain script already gives the wrong coefficients (1.7321 and 0.6843). The whole suite on rc0, against the 2025-12-01 recording: 515 tests pass both times, 996 comparisons, 1 over 0.1%, the penalty. That is 7 weeks before pandas 3.0.0.
- **Who already tests against unreleased libraries.** Read from the workflow files on 2026-12-25: pingouin, networkx, MetPy, photutils, pyhf, tslearn and specutils have a scheduled job that installs pre-release or nightly numpy, scipy or pandas. xclim has one for other libraries, with numpy switched off. lifelines and pastas have none. The statsmodels schedule on Azure wasn't checked further.
- **It still happens.** On 2026-12-25, `pip install lifelines "pandas>=3"` in a new environment picked lifelines 0.30.0 with pandas 3.1.2 and gave the wrong coefficients. `pip install lifelines` alone picked 0.30.3 with pandas 2.3.3 and gave the right ones. Withdrawing 0.30.0 would not help: 0.29.0 has no upper limit either and gives the same wrong ones.
- Limits: these are the 6 packages where something had moved, so quieter packages aren't in it. The package itself stays at its 2025 version. Releases that were later withdrawn are skipped today, so a few weeks differ from what pip did then (lifelines 0.30.1 and 0.30.2).

## Does recording change a test? (`control.json`, `control.py`)
Every suite once more on both setups without the plugin: 107,197 results compared, 107,184 the same. The other 13 are 8 tests that pass without it and fail with it. None goes the other way.

- 5 depend on random numbers, and the plugin sets the seed before each test: SALib `test_regression_delta_svm` (fails 7 of 8 times on its own), lifelines `test_inverse_weibull_inference`, `test_weibull_data_inference` and `test_left_censorship_inference[750]` (they retry on fresh random data, and get the same data again), specutils `test_single_peak_fit_with_and_without_uncertainties` (it counts on the random state left by earlier tests).
- 2 fail because pytest writes out the values of a passing `assert` when a plugin asks for them: hyperspy `test_length[lazy]` (printing the object loads it), xclim `test_registering` (the object is kept alive). Both pass with the plugin when that pytest option is off.
- 1 failed in one recording and passed in the other: hyperspy `test_io_overwriting_None_existing_file_n`.

pyhf and ruptures have no recording to compare.

## Who uses a tool that stores numbers
The closest tool found is pytest-drift 0.1.17 (July 2026): it runs the same tests on another git branch and compares them, but only tests that return a value, and it compares code branches, not library versions. No project file in the trial mentions it. `other_tools.sh` runs it and the 6 nearest snapshot plugins (pytest-arraydiff, pytest-regressions, pytest-regtest, inline-snapshot, syrupy, pytest-snapshot) on 3 cases where `moved` pointed at a wrong answer: lifelines and pastas across an update, scikit-posthocs#99 across the fix. None flags anything, because no test there stores or returns a value for them. The output is in `other_tools.txt`. pytest-drift does catch the scikit-posthocs p-value (1 drifted) once a test is written that returns it.
None of the 24 test suites uses pytest-regressions, pytest-regtest, pytest-arraydiff or pytest-allclose (searched the test files for their fixtures and markers on 2026-12-24). The projects' own config files agree. photutils and specutils install pytest-astropy, a bundle that includes pytest-arraydiff, but no test of theirs calls it. Five projects use pytest-mpl, which compares pictures.
