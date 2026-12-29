"""An AI agent repaired lifelines for pandas 3, and patients with no date of death became deaths. A few seconds of code, 3 setups.

    python lifelines_repair.py        # needs uv and git

lifelines 0.30.0, which is the version the agent was given, on the libraries of September 1, 2025 and on newer ones, and then with the agent's own
changes (pilot/repairs/lifelines.sonnet.1.diff). 1900-01-01 stands for "no date", as it does in many databases, and the call says so.
"""
import pathlib
import subprocess
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
DIFF = HERE.parent / "pilot/repairs/lifelines.sonnet.1.diff"
CODE = '''
import warnings; warnings.simplefilter("ignore")
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.utils import datetimes_to_durations
start = pd.to_datetime(pd.Series(["2020-01-10", "2020-02-01", "2020-03-15", "2020-04-20", "2020-05-05", "2020-06-01"]))
death = pd.to_datetime(pd.Series(["2020-09-01", "1900-01-01", "2021-02-10", "1900-01-01", "2021-05-20", "1900-01-01"]))
T, E = datetimes_to_durations(start, death, fill_date="2022-01-01", na_values=["1900-01-01"])
print("  deaths", int(sum(E)), "of", len(E), "| days", [int(t) for t in T], "| median survival", KaplanMeierFitter().fit(T, E).median_survival_time_)
'''


def sh(*cmd, **more):
    return subprocess.run([str(c) for c in cmd], check=True, capture_output=True, text=True, **more).stdout


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        sh("git", "clone", "-q", "--depth", "1", "--branch", "v0.30.0", "https://github.com/CamDavidsonPilon/lifelines", tmp / "released")
        sh("git", "clone", "-q", tmp / "released", tmp / "repaired")
        sh("git", "-C", tmp / "repaired", "apply", DIFF)
        for what, code, libraries in (("released, old libraries", "released", ["pandas==2.3.2", "numpy==2.3.2", "scipy==1.16.1"]),
                                      ("released, new libraries", "released", ["pandas==3.1.2", "numpy", "scipy"]),
                                      ("repaired by the agent, new libraries", "repaired", ["pandas==3.1.2", "numpy", "scipy"])):
            more = [x for lib in [*libraries, "matplotlib", "autograd", "autograd-gamma", "formulaic"] for x in ("--with", lib)]
            print(what, sh("uv", "run", "-q", "--no-project", "--python", "3.12", *more, "python", "-c", CODE, cwd=tmp / code), sep="\n", end="")
