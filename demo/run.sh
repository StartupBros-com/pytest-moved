#!/usr/bin/env bash
# One real case, in about a minute: lifelines 0.30.0, before and after pandas 3. Needs uv and git.
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
work=${1:-$(mktemp -d)}
cd "$work"
[ -d lifelines ] || git -c advice.detachedHead=false clone -q --depth 1 --branch v0.30.0 https://github.com/CamDavidsonPilon/lifelines
for setup in "before pandas==2.3.2" "after pandas==3.1.2"; do
  read -r name pandas <<<"$setup"
  uv venv -q --clear --python 3.12 "$name"
  uv pip install -q --python "$name/bin/python" lifelines==0.30.0 "$pandas" numpy==2.3.2 scipy==1.16.1 pytest==8.4.1 flaky "$here"
  echo "== $name: $pandas"
  "$name/bin/python" "$here/demo/penalty.py"
  (cd lifelines && find . -name __pycache__ -prune -exec rm -r {} + && "../$name/bin/python" -m pytest lifelines/tests/test_estimation.py -k "penalizer_can_be_an_array" \
    -q -o addopts= -o enable_assertion_pass_hook=true -p no:cacheprovider -W ignore --moved-out "../$name.npz" | tail -1)
done
echo "== the test passed both times. What moved?"
before/bin/moved before.npz after.npz
