"""The mistake in lifelines_repair.py also happened outside this pilot, in a public pull request that adds pandas 3 to lifelines.

    python lifelines_pull_request.py        # needs uv and git

https://github.com/CamDavidsonPilon/lifelines/pull/1684 as it stood from June 15, 2026, and after its author fixed this on December 28, 2026
(29 in UTC). Same 6 made-up patients. Then the project's own tests of these helper functions, which pass both times.
Nobody but its author knows whether AI wrote any of it.
"""
import pathlib
import tempfile

from lifelines_repair import CODE, sh

LIBRARIES = ["pandas==3.1.2", "numpy", "scipy", "matplotlib", "autograd", "autograd-gamma", "formulaic", "pytest", "flaky", "dill", "joblib", "scikit-learn"]
RUN = ["uv", "run", "-q", "--no-project", "--python", "3.12", *[x for lib in LIBRARIES for x in ("--with", lib)], "python"]

with tempfile.TemporaryDirectory() as tmp:
    code = pathlib.Path(tmp) / "lifelines"
    sh("git", "clone", "-q", "https://github.com/CamDavidsonPilon/lifelines", code)
    sh("git", "-C", code, "fetch", "-q", "origin", "755db6f1e018056b14282885e010274d9f91755a", "4ab316c5be0066f410e616cbf8ba76b15b69cb68")
    for what, commit in (("before the pull request", "7a8fc34a0"), ("the pull request from June 15", "755db6f1e"), ("after its author's fix", "4ab316c5b")):
        sh("git", "-C", code, "checkout", "-q", commit)
        print(what, commit)
        print(sh(*RUN, "-c", CODE, cwd=code), end="")
        if commit != "7a8fc34a0":
            print("  " + sh(*RUN, "-m", "pytest", "-q", "-p", "no:cacheprovider", "lifelines/tests/utils/test_utils.py", cwd=code).splitlines()[-1])
