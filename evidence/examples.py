"""Run the examples in a project's documentation and keep every number they show or assign.

    python examples.py SOURCE PACKAGE OUT.jsonl [--shard 0/3]

SOURCE is a checkout: its docstrings, .rst and .md pages with `>>>`, notebooks and example scripts are the examples. PACKAGE is imported
from the environment this runs in, so the same examples can be run against two versions of the package. An example that fails is noted
and the next one runs. If the process dies, run it again: it goes on after the example that killed it.
"""
import argparse
import ast
import contextlib
import doctest
import importlib
import io
import json
import os
import pathlib
import random
import signal
import sys
import warnings

os.environ.setdefault("MPLBACKEND", "agg")
import numpy as np

from pytest_moved import _flat, _NUMBER

SKIP = {"tests", "test", "testing", ".git", "build", "_build", "node_modules", "benchmarks", "asv_bench", "tools", "conftest.py", "setup.py", "conf.py"}
ALIASES = {"np": "numpy", "pd": "pandas", "nx": "networkx", "plt": "matplotlib.pyplot", "pg": "pingouin", "sm": "statsmodels.api", "smf": "statsmodels.formula.api", "sp": "scikit_posthocs", "xr": "xarray", "scipy": "scipy"}
PER_DOCUMENT = 120  # seconds


def documents(src, name):
    """(name, module or None, [code of each step]) for every example in the checkout."""
    top = next((p for p in (src / "src" / name, src / name) if p.exists()), None)
    parse = doctest.DocTestParser()
    for f in sorted(src.rglob("*")):
        rel = f.relative_to(src)
        if not f.is_file() or SKIP & set(rel.parts) or any(p.startswith(".") for p in rel.parts):
            continue
        try:
            if f.suffix == ".py" and top in f.parents:
                module = ".".join(f.relative_to(top.parent).with_suffix("").parts).removesuffix(".__init__")
                tree = ast.parse(f.read_text())

                def walk(node, path):
                    if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)):
                        doc = ast.get_docstring(node)
                        steps = [e.source for e in parse.get_examples(doc)] if doc and ">>>" in doc else []
                        if steps:
                            yield f"{rel}::{'.'.join(path)}", module, steps
                    for c in ast.iter_child_nodes(node):
                        if isinstance(c, (ast.ClassDef, ast.FunctionDef)):
                            yield from walk(c, [*path, c.name])
                yield from walk(tree, [])
            elif f.suffix in (".rst", ".md", ".txt") and ">>>" in (text := f.read_text()):
                steps = [e.source for e in parse.get_examples(text)]
                if steps:
                    yield str(rel), None, steps
            elif f.suffix == ".ipynb":
                cells = [c for c in json.loads(f.read_text())["cells"] if c["cell_type"] == "code"]
                steps = ["".join(ln for ln in "".join(c["source"]).splitlines(True) if not ln.lstrip().startswith(("%", "!"))) for c in cells]
                if any(steps):
                    yield str(rel), None, steps
            elif f.suffix == ".py" and top not in f.parents and {"examples", "example", "gallery"} & set(rel.parts):
                text = f.read_text()
                yield str(rel), None, [ast.get_source_segment(text, n) or "" for n in ast.parse(text).body]
        except (SyntaxError, ValueError, KeyError, UnicodeDecodeError):
            continue


def numbers(x):
    """The numbers in a value, or the ones in its text when it is some other object."""
    try:
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            a = _flat(x)
    except Exception:
        a = None
    return None if a is None else a[np.linspace(0, a.size - 1, min(a.size, 4096)).astype(int)].tolist()


def in_text(text):
    return [float(t) for t in _NUMBER.findall(text)][:4096]


class TooLong(BaseException):
    pass


def run(module, steps):
    space = {"__name__": "__example__"}
    for short, full in ALIASES.items():
        with contextlib.suppress(Exception):
            space[short] = importlib.import_module(full)
    if module:
        with contextlib.suppress(Exception):
            space.update({k: v for k, v in vars(importlib.import_module(module)).items() if not k.startswith("__")})
    kept, failed = {}, 0
    np.random.seed(0)
    random.seed(0)
    for i, code in enumerate(steps):
        out, shown = io.StringIO(), []
        try:
            tree = ast.parse(code)
            last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                exec(compile(tree, "<example>", "exec"), space)
                if last is not None:
                    shown.append(eval(compile(ast.Expression(last.value), "<example>", "eval"), space))
        except TooLong:
            raise
        except BaseException as e:
            failed += 1
            kept[f"{i} error"] = type(e).__name__
        for v in shown:
            if v is not None and not callable(v):
                a = numbers(v)
                with contextlib.suppress(Exception):
                    a = a if a is not None else in_text(repr(v))
                if a:
                    kept[f"{i} shown"] = a
        if (a := in_text(out.getvalue())):
            kept[f"{i} printed"] = a
        with contextlib.suppress(SyntaxError):
            for n in ast.walk(ast.parse(code)):
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id in space:
                    if (a := numbers(space[n.id])):
                        kept[f"{i} {n.id}"] = a
    return kept, failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=pathlib.Path)
    ap.add_argument("package")
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    a.src, a.out = a.src.resolve(), a.out.resolve()
    k, of = map(int, a.shard.split("/"))
    seen = {json.loads(ln)["doc"] for ln in a.out.read_text().splitlines()} if a.out.exists() else set()

    def late(*_):
        raise TooLong
    signal.signal(signal.SIGALRM, late)
    for full in [*ALIASES.values(), a.package]:  # the first import in a fresh environment can take minutes on a Mac, and is no example's fault
        with contextlib.suppress(Exception):
            importlib.import_module(full)
    warnings.simplefilter("ignore")
    with a.out.open("a") as fh:
        def write(**row):
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        for i, (doc, module, steps) in enumerate(list(documents(a.src, a.package))):
            if i % of != k or doc in seen:
                continue
            write(doc=doc, started=True)
            os.chdir((a.src / doc.split("::")[0]).parent)
            signal.alarm(PER_DOCUMENT)
            try:
                kept, failed = run(module, steps)
                signal.alarm(0)
                write(doc=doc, steps=len(steps), failed=failed, kept=kept)
            except TooLong:
                write(doc=doc, steps=len(steps), late=True)
            finally:
                signal.alarm(0)
                if "matplotlib.pyplot" in sys.modules:
                    sys.modules["matplotlib.pyplot"].close("all")


if __name__ == "__main__":
    main()
