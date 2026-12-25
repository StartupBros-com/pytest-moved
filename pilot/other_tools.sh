#!/usr/bin/env bash
# Would a tool that already exists have caught these? The 7 nearest pytest plugins, on 3 cases where pytest-moved pointed at a wrong answer.
# 6 of them store values and compare later: they write on the old side and compare on the new one. pytest-drift compares 2 git branches, so it gets the case that was a code change.
#   bash other_tools.sh WORK        needs uv and git, about 3 minutes and 2 GB
set -uo pipefail
mkdir -p "${1:?give a work folder}"; here=$(cd "$1" && pwd); cd "$here"
A="pytest-arraydiff==0.7.0 pytest-regressions==3.1.1 pytest-regtest==2.7.0 inline-snapshot==0.38.0 syrupy==7.0.4"
clone() { [ -d "$1" ] || git -c advice.detachedHead=false clone -q "$2" "$1"; git -C "$1" -c advice.detachedHead=false checkout -q "$3"; git -C "$1" clean -fdxq; }
venv() { n=$1; shift; [ -x "$n/bin/python" ] && [ -f "$n/.ok" ] && return; uv venv -q --clear --python 3.12 "$n"; uv pip install -q --python "$n/bin/python" pytest==8.4.1 "$@" && touch "$n/.ok"; }
summary() { grep -E "passed|failed|error" "$1" | tail -1; }
library_case() { # name repo-dir tests select
  local n=$1 tests=$2 k=$3
  for set in A B; do
    git -C "$n" clean -fdxq
    if [ $set = A ]; then w="--force-regen --snapshot-update --arraydiff-generate-path=$here/$n-arrays --regtest-reset"; c="--arraydiff"; else w="--snapshot-update"; c=""; fi
    (cd "$n" && "../$n-before-$set/bin/python" -m pytest "$tests" -k "$k" -q -o addopts= -p no:cacheprovider -W ignore $w) > "$n-$set-before.log" 2>&1
    echo "$n set $set, old libraries, writing: $(summary $n-$set-before.log) | files stored: $( (git -C $n status --porcelain | grep -v pycache; ls $n-arrays 2>/dev/null) | wc -l)"
    (cd "$n" && "../$n-after-$set/bin/python" -m pytest "$tests" -k "$k" -q -o addopts= -p no:cacheprovider -W ignore $c) > "$n-$set-after.log" 2>&1
    echo "$n set $set, new libraries, comparing: $(summary $n-$set-after.log)"
  done
}
clone lifelines https://github.com/CamDavidsonPilon/lifelines v0.30.0
clone pastas https://github.com/pastas/pastas v1.10.1
for s in A B; do
  [ $s = A ] && extra=$A || extra="pytest-snapshot==0.9.0"
  venv lifelines-before-$s lifelines==0.30.0 pandas==2.3.2 numpy==2.3.2 scipy==1.16.1 flaky $extra
  venv lifelines-after-$s lifelines==0.30.0 pandas==3.1.2 numpy==2.3.2 scipy==1.16.1 flaky $extra
  venv pastas-before-$s pastas==1.10.1 numpy==2.2.6 pandas==2.3.2 scipy==1.16.1 numba==0.61.2 matplotlib==3.10.6 $extra
  venv pastas-after-$s pastas==1.10.1 numpy==2.5.5 pandas==3.1.2 scipy==1.18.1 numba==0.68.1 matplotlib==3.11.2 $extra
done
library_case lifelines lifelines/tests/test_estimation.py penalizer_can_be_an_array
library_case pastas tests/test_model.py "test_to_file_and_load or test_copy"

# pytest-drift, on the scikit-posthocs#99 fix
echo "== scikit-posthocs, branch before the fix against branch after it, tests as they stood before the fix"
P=f59c84509515a4562f37a9048e0eeaf35f7af9c9; F=58bd852128f2dfac6e95e4695d0e1b7974b248f2
[ -d sp ] || git clone -q https://github.com/maximtrp/scikit-posthocs sp
cd sp || exit 1; git config user.email a@example.invalid; git config user.name x; git -c advice.detachedHead=false checkout -qf $P; git branch -qf before $P
git checkout -qB after $F; git rm -rq tests; git checkout -q $P -- tests; git commit -qm "the fix, with the old tests"
cd ..; [ -f drift-env/.ok ] || { uv venv -q --clear --python 3.12 drift-env; uv pip install -q --python drift-env/bin/python pytest==8.4.1 pytest-drift==0.1.17 numpy scipy statsmodels "pandas<3" seaborn matplotlib && touch drift-env/.ok; }
cd sp; echo "== the tests as they are"
PYTHONPATH=. ../drift-env/bin/python -m pytest tests -q -o addopts= -p no:cacheprovider -W ignore --drift before > ../drift.log 2>&1
summary ../drift.log; grep "drift comparisons" ../drift.log || echo "pytest-drift compared nothing: no test returns a value"
echo "== control: a test written to return the p-values, on both branches"
for b in before after; do git checkout -q $b; git checkout -qB $b-returns; cat > tests/test_returns.py <<'PY'
import numpy as np, pandas as pd
import scikit_posthocs as sp
def test_conover_returns():
    df = pd.DataFrame({"v": [1.0, 5, np.nan, 2, 7, 9, 4, 8, 3], "g": list("aaabbbccc")})
    return sp.posthoc_conover(df, val_col="v", group_col="g").to_numpy()
PY
git add tests/test_returns.py; git commit -qm control || true; done
PYTHONPATH=. ../drift-env/bin/python -m pytest tests/test_returns.py -q -o addopts= -p no:cacheprovider -W ignore --drift before-returns 2>&1 | grep -E 'Max absolute|drift comparisons|passed'
