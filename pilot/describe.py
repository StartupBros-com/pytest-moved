"""Print what each planted change did, original line and changed line. python describe.py WORKDIR PACKAGE [outcome,...]"""
import json
import pathlib
import random
import sys

import mutate


def main():
    work, name = pathlib.Path(sys.argv[1]).resolve(), sys.argv[2]
    want = sys.argv[3].split(",") if len(sys.argv) > 3 else ["numbers", "nothing"]
    d = work / name
    where = next((d / "old/lib").glob("python*/site-packages")) / mutate.IMPORT.get(name, name.replace("-", "_"))
    pool = []
    for f, info in sorted(json.loads((d / "cov.json").read_text())["files"].items()):
        p = d / f
        rel = str(p.resolve()).split(f"/site-packages/{where.name}/", 1)[-1]
        if any(s in rel.lower() for s in mutate.SKIP_FILE) or not (where / rel).exists():
            continue
        pool += [(rel, s) for s in mutate.sites(where / rel, set(info["executed_lines"]))[1]]
    chosen = random.Random(20261224).sample(pool, min(40, len(pool)))
    for i, (rel, (kind, line, a, b, new)) in enumerate(chosen):
        rec = d / "mutants" / f"{i}.json"
        if rec.exists() and (r := json.loads(rec.read_text()))["outcome"] in want:
            raw = (where / rel).read_bytes()
            now = raw[:a] + new.encode() + raw[b:]
            print(f"{r['outcome']:8}{rel}:{line}\n    was {raw.decode().splitlines()[line - 1].strip()}\n    now {now.decode().splitlines()[line - 1].strip()}")


if __name__ == "__main__":
    main()
