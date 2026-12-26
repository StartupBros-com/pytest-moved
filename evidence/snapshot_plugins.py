"""Which of the 100 packages already keep reference answers with a snapshot plugin?

Reads each project's current code from GitHub as a stream, saves nothing, and looks for the plugins by name
and by the way tests call them. An answer typed into a test by hand, or a project's own way of storing one,
isn't counted: pytest-moved reads those comparisons like any other.

    python3 snapshot_plugins.py > snapshot-plugins.json        # about a minute and a half
"""
import json, pathlib, re, subprocess, sys, tarfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).parent
NUMBERS = {
    "pytest-regressions": r"\b(num|ndarrays|dataframe|data|file)_regression\b|pytest[-_]regressions",
    "pytest-arraydiff": r"mark\.array_compare\b|pytest[-_]arraydiff",
    "syrupy": r"\bsyrupy\b",
    "inline-snapshot": r"\binline[-_]snapshot\b",
    "pytest-regtest": r"pytest[-_]regtest\b",
    "pytest-snapshot": r"pytest[-_]snapshot\b|snapshot\.assert_match",
    "snapshottest": r"\bsnapshottest\b",
    "approvaltests": r"\bapprovaltests\b",
    "pytest-golden": r"pytest[-_]golden\b",
    "pytest-drift": r"pytest[-_]drift\b",
}
PLOTS = {"pytest-mpl": r"mpl_image_compare|pytest[-_]mpl"}
RX = {k: re.compile(v) for k, v in {**NUMBERS, **PLOTS}.items()}
# an AI agent read the match: it is something else
NOT_IT = {("scikit-survival", "pytest-regressions"): "its own function, called data_regression"}
# projects that do use one, to show the scan finds them
KNOWN = {"tesseract-core": "pasteurlabs/tesseract-core", "reproject": "astropy/reproject", "sail": "lakehq/sail",
         "CMIP-GHG": "climate-resource/CMIP-GHG-Concentration-Generation"}


def scan(item):
    name, repo = item
    found, files = {}, 0
    curl = subprocess.Popen(["curl", "-sfL", "-m", "200", f"https://codeload.github.com/{repo}/tar.gz/HEAD"], stdout=subprocess.PIPE)
    with tarfile.open(fileobj=curl.stdout, mode="r|gz") as tar:
        for m in tar:
            if not m.isfile() or m.size > 2_000_000 or not m.name.endswith((".py", ".toml", ".cfg", ".txt", ".ini", ".yml", ".yaml")):
                continue
            text = tar.extractfile(m).read().decode("utf8", "ignore")
            files += 1
            for plugin, rx in RX.items():
                if rx.search(text):
                    found.setdefault(plugin, []).append(m.name.split("/", 1)[1])
    curl.stdout.close()
    curl.wait()
    assert files > 5, f"{name}: read only {files} files"
    return name, {"repo": repo, "files_read": files, "found": found}


def main():
    ran = [p["name"] for p in json.loads((HERE / "hundred-results.json").read_text()) if p["status"] == "ran"][:100]
    listed = {p["name"]: p["repo"] for p in json.loads((HERE / "packages.json").read_text())}
    with ThreadPoolExecutor(16) as pool:
        rows = dict(pool.map(scan, [(n, listed[n]) for n in ran]))
        known = dict(pool.map(scan, KNOWN.items()))
    uses = lambda kind: sorted(n for n, r in rows.items() if any(k in kind and (n, k) not in NOT_IT for k in r["found"]))
    out = {"packages": len(rows), "files_read": sum(r["files_read"] for r in rows.values()),
           "use_one_for_numbers": uses(NUMBERS), "use_one_for_plots": uses(PLOTS),
           "not_it": {f"{n}: {k}": why for (n, k), why in NOT_IT.items()},
           "looked_for": list(RX), "found": {n: r["found"] for n, r in rows.items() if r["found"]},
           "known_users_found": {n: sorted(r["found"]) for n, r in known.items()}}
    json.dump(out, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
