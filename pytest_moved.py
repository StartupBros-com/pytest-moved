"""pytest plugin: keep the numbers your tests already compute, so two runs can be compared.

    pytest -o enable_assertion_pass_hook=true --moved-out before.npz     # then change something: a dependency, the code
    pytest -o enable_assertion_pass_hook=true --moved-out after.npz
    python moved.py before.npz after.npz

`--moved-seed 1`, `2`, `3`... runs the same tests with other random draws, so `moved` can tell a random answer from a moved one.

No change to the tests. The plugin wraps the comparison helpers tests already use (numpy.testing, numpy.allclose and
isclose, pytest.approx, pandas.testing, math.isclose) and stores both sides of each comparison. It also stores the
numbers in plain `assert` lines, read from the text pytest makes for them. Tolerances play no part, so a test that stays
green can still show a number that moved. Whatever could not be kept is counted, and `moved` prints the count.

The file holds four arrays: `keys` (JSON as bytes: test, the text of the line that compares, kind, which time, side), `lengths`,
`values` (all sides end to end) and `about` (JSON as bytes: how each test ended, where each line was, and what was not kept).
Lines go by their text and not their number, so a line added above a test doesn't change what is compared with what.
"""
import ast
import contextlib
import copyreg
import functools
import hashlib
import importlib
import inspect
import json
import linecache
import math
import os
import random
import re
import sys
import types
import warnings

import numpy as np
import pytest

LONGEST = 4096  # numbers kept from one array; a longer one is sampled evenly
LOOP = 200  # comparisons kept from one line of one test
_state = {"node": None, "files": (), "count": {}, "data": {}, "outcome": {}, "lines": {}, "busy": False, "seed": 0, "kept": 0, "not_kept": {"sampled": 0, "in_long_loops": 0, "shortened_asserts": 0}}
_QUOTED = re.compile(r"'[^']*'|\"[^\"]*\"")
_WRAPPED = re.compile(r"\b(approx|isclose|allclose)\s*\(")  # these keep their own numbers
_NUMBER = re.compile(r"(?<![\w.])[-+]?(?:(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?|inf|nan)(?![\w.])")


def _flat(x):
    """The numbers in x as one row of floats, or None if it holds none."""
    if isinstance(x, (str, bytes)) or x is None:
        return None
    if type(x).__module__.startswith("pandas") and hasattr(x, "select_dtypes"):
        x = x.select_dtypes("number")
    if isinstance(x, dict):
        x = list(x.values())
    for attr in ("magnitude", "value"):  # pint and astropy quantities
        if hasattr(x, attr) and not isinstance(x, np.ndarray) and not callable(getattr(x, attr)):
            x = getattr(x, attr)
    if isinstance(x, np.ma.MaskedArray):  # what sits under a mask is not part of the answer
        x = np.ma.filled(x.astype(complex if x.dtype.kind == "c" else float), np.nan)
    a = np.asarray(x)
    if a.dtype.kind == "O":
        a = a.astype(float)
    if a.dtype.kind not in "fiuc" or a.size == 0:
        return None
    a = a.ravel()
    if a.dtype.kind == "c":  # a real answer stored as complex is the same answer
        a = np.concatenate([a.real, a.imag]) if np.any(a.imag) else a.real
    return a.astype(np.float64)


@contextlib.contextmanager
def _quiet():
    """No warnings from reading the numbers. Not `warnings.catch_warnings`, which makes Python forget the ones it has already shown."""
    show = warnings._showwarnmsg
    warnings._showwarnmsg = lambda message: None
    try:
        with np.errstate(all="ignore"):
            yield
    finally:
        warnings._showwarnmsg = show


def _keep(kind, where, **sides):
    """Store one comparison. Nothing that goes wrong in here may reach the test."""
    node = _state["node"]
    if node is None:
        return
    line = (node, where, kind)
    n = _state["count"][line] = _state["count"].get(line, 0) + 1
    if n > LOOP:
        _state["not_kept"]["in_long_loops"] += 1
        return
    with _quiet():
        for side, value in sides.items():
            try:
                a = _flat(value)
            except Exception:  # not numbers after all
                continue
            if a is None:
                continue
            size = a.size
            if size > LONGEST:
                a = a[np.linspace(0, a.size - 1, LONGEST).astype(int)]
                _state["not_kept"]["sampled"] += 1
                _state["data"][(*line, n, f"{side} size")] = np.array([float(size)])
            _state["data"][(*line, n, side)] = a.copy()


def _is_test_file(name):
    base = name.rsplit("/", 1)[-1]
    return base.startswith(("test_", "conftest")) or base.endswith("_test.py") or "/tests/" in name


def _caller(depth=2):
    """Who asked for this comparison: the nearest file, and the text of the line to file it under.

    The line is the running test's own when it is on the stack, because a line inside a helper library moves when that library
    is updated. None when pytest itself is comparing again to write its message.
    """
    f, near = sys._getframe(depth), None
    while f is not None:
        name = f.f_code.co_filename.replace("\\", "/")
        if "/pluggy/" in name:
            break
        if name in _state["files"]:
            return near or name, _line(name, f.f_lineno)
        if "pytest_moved" not in name and "contextlib" not in name and "/_pytest/" not in name and "numpy/testing" not in name and near is None:
            near, line = name, f.f_lineno
        f = f.f_back
    return (near, _line(near, line)) if near else (None, None)


@functools.lru_cache(maxsize=None)
def _statements(name):
    """{line: (first, last)} for a file: the lines of the innermost statement each one belongs to."""
    where = {}

    def walk(node):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.stmt):
                inside = getattr(child, "body", None)  # of a `with` or an `if`, only its own first lines
                last = max(child.lineno, inside[0].lineno - 1) if inside else child.end_lineno
                for n in range(child.lineno, child.end_lineno + 1):
                    where[n] = (child.lineno, last) if n <= last else (n, n)
            walk(child)
    try:
        walk(ast.parse("".join(linecache.getlines(name))))
    except (SyntaxError, ValueError, RecursionError):
        pass
    return where


@functools.lru_cache(maxsize=None)
def _source(name, number):
    """The statement on a line of a file, however many lines it takes up."""
    first, last = _statements(name).get(number, (number, number))
    return "".join(linecache.getline(name, n) for n in range(first, last + 1))


def _line(name, number, text=None):
    """The text of a statement, and a note of where it stands."""
    short = name.rsplit("/", 1)[-1]
    text = " ".join((text or _source(name, number)).split()) or f"line {number}"
    if len(text) > 300:
        text = f"{text[:280]} ... {hashlib.sha256(text.encode()).hexdigest()[:10]}"
    text = f"{short}: {text}"
    _state["lines"].setdefault(f"{_state['node']}|{text}", number)
    return text


class _Swap:
    """Takes the place of a function, and passes for it.

    Libraries such as astropy, unyt and numba look numpy's functions up in a dict of their own, so this has to be equal to the
    function it stands for, with the same hash. It also has to act the same as a class attribute and when it is pickled.
    """

    def __init__(self, original, instead):
        functools.update_wrapper(self, original)
        self._instead = instead

    def __call__(self, *args, **kwargs):
        return self._instead(*args, **kwargs)

    def __eq__(self, other):
        return other is self or other is self.__wrapped__ or (isinstance(other, _Swap) and other.__wrapped__ is self.__wrapped__)

    def __hash__(self):
        return hash(self.__wrapped__)

    def __getattr__(self, name):
        if name == "__wrapped__":
            raise AttributeError(name)
        return getattr(self.__wrapped__, name)

    def __get__(self, obj, owner=None):
        return self if obj is None or not hasattr(type(self.__wrapped__), "__get__") else types.MethodType(self, obj)

    def __reduce__(self):
        return _by_name, (self.__module__, self.__name__)


class _StandIn(_Swap):
    """The swap for a comparison function: keep both sides, then compare as before."""

    def __init__(self, original, sides, tests_only):
        super().__init__(original, None)
        self._sides, self._tests_only = sides, tests_only

    def __call__(self, *args, **kwargs):
        original = self.__wrapped__
        if _state["busy"] or _state["node"] is None:
            return original(*args, **kwargs)
        _state["busy"] = True
        try:
            path, line = _caller()
            if path and (not self._tests_only or _is_test_file(path)):
                got = [args[i] if len(args) > i else kwargs.get(s) for i, s in enumerate(self._sides)]
                _keep(self.__name__, line, left=got[0], right=got[1])
            return original(*args, **kwargs)
        finally:
            _state["busy"] = False


def _by_name(module, name):
    return getattr(importlib.import_module(module), name)


def _wrap(owner, name, sides, tests_only=False):
    original = getattr(owner, name, None)
    if original is not None and not isinstance(original, _StandIn):
        setattr(owner, name, _StandIn(original, sides, tests_only))


def _wrap_approx():
    for example in (1.0, [1.0], {"a": 1.0}, np.array([1.0])):
        c = type(pytest.approx(example))
        if "__eq__" not in c.__dict__ or hasattr(c, "_moved"):
            continue
        c._moved = True
        original = c.__dict__["__eq__"]

        def eq(self, actual, _original=original):
            if not _state["busy"] and _state["node"] is not None:
                path, line = _caller()
                if path:
                    _keep("approx", line, left=actual, right=getattr(self, "expected", None))
            busy, _state["busy"] = _state["busy"], True
            try:
                return _original(self, actual)
            finally:
                _state["busy"] = busy

        c.__eq__ = eq


def pytest_addoption(parser):
    parser.addoption("--moved-out", default=None, help="write the numbers the tests compare to this .npz file")
    parser.addoption("--moved-only", default=None, metavar="FILE", help="run only the tests named in this file, one per line, as `moved --rerun FILE` writes them")
    parser.addoption("--moved-no-seed", action="store_true", help="do not reseed the global random generators before each test")
    parser.addoption("--moved-seed", type=int, default=0, metavar="N", help="shift every fixed random seed by N, to see how far random answers spread (default 0: change none)")


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    only = config.getoption("--moved-only")
    if not only:
        return
    with open(only) as fh:
        want = set(fh.read().split("\n")) - {""}
    config.hook.pytest_deselected(items=[i for i in items if i.nodeid not in want])
    items[:] = [i for i in items if i.nodeid in want]
    _state["not_found"] = len(want) - len({i.nodeid for i in items})


def _shifted(seed, lists=False):
    """The seed to use for a whole number the code asked for. Anything else (None, a generator, a bad seed) is left alone."""
    n = _state["seed"]
    whole = isinstance(seed, (int, np.integer)) and not isinstance(seed, (bool, np.bool_)) and seed >= 0
    if n and whole:
        return (int(seed) + 7919 * n) % 2**32 if seed < 2**32 else int(seed) + 7919 * n
    if n and lists and isinstance(seed, (list, tuple, np.ndarray)) and len(np.shape(seed)) == 1 and len(seed) and all(isinstance(x, (int, np.integer)) for x in seed):
        return [*map(int, seed), 7919 * n]
    return seed


class _Passes(type):
    """For a class that stands for another: the real one, and everything made by it, still count as this one."""

    def __instancecheck__(cls, x):
        return isinstance(x, cls.stands_for) if "stands_for" in cls.__dict__ else type.__instancecheck__(cls, x)

    def __subclasscheck__(cls, c):
        return issubclass(c, cls.stands_for) if "stands_for" in cls.__dict__ else type.__subclasscheck__(cls, c)


def _reduce(x):
    """How to pickle one of these: as usual, but with the class by name, because the name now leads to the stand-in."""
    make, args, *rest = x.__reduce_ex__(2)
    return _rebuild, tuple(("class", v.__module__, v.__name__) if isinstance(v, type) else ("", v, None) for v in (make, *args)), *rest


def _rebuild(*parts):
    make, *args = (getattr(_by_name(a, b), "stands_for", _by_name(a, b)) if what else a for what, a, b in parts)
    return make(*args)


def _seeded_class(real, lists):
    """`real`, with the seed it is given shifted. What comes out is a plain `real`, so it can be pickled and compared as before."""
    class Seeded(real, metaclass=_Passes):
        stands_for = real

        def __new__(cls, *args, **kwargs):
            if cls is Seeded:
                return real(*args and (_shifted(args[0], lists), *args[1:]), **{k: _shifted(v, lists) if k in ("seed", "entropy", "x") else v for k, v in kwargs.items()})
            return super().__new__(cls, *args, **kwargs)

        def __init__(self, *args, **kwargs):  # only a class built on this one gets here
            super().__init__(*args and (_shifted(args[0], lists), *args[1:]), **{k: _shifted(v, lists) if k in ("seed", "entropy", "x") else v for k, v in kwargs.items()})
    copyreg.pickle(real, _reduce)
    Seeded.__name__, Seeded.__qualname__, Seeded.__module__, Seeded.__doc__ = real.__name__, real.__qualname__, real.__module__, real.__doc__
    return Seeded


def _shift_seeds(n):
    """Every whole-number seed given to numpy or to Python's `random` from here on is moved by n, those in the libraries included.

    A test that says `random_state=42` gives the same draw each time, which looks like a fixed answer. It isn't one: a library
    update can change the draw and leave the method as good as it was. Out of reach: seeds used inside compiled code, a generator
    that is seeded again later with its own `.seed()`, and other libraries' generators, such as torch's and jax's.
    """
    _state["seed"] = n
    if not n:
        return

    def takes_seed(original, lists):
        def f(*args, **kwargs):
            if args:
                args = (_shifted(args[0], lists), *args[1:])
            return original(*args, **{k: _shifted(v, lists) if k in ("seed", "a") else v for k, v in kwargs.items()})
        return f
    for owner, names, lists in ((np.random, ("seed", "default_rng"), True), (random, ("seed",), False)):
        for name in names:
            original = getattr(owner, name)
            setattr(owner, name, _Swap(original, takes_seed(original, lists)))
    for name in ("RandomState", "SeedSequence", "PCG64", "PCG64DXSM", "MT19937", "Philox", "SFC64"):
        setattr(np.random, name, _seeded_class(getattr(np.random, name), True))
    random.Random = _seeded_class(random.Random, False)


@pytest.hookimpl(tryfirst=True)
def pytest_load_initial_conftests(early_config):
    # Before any conftest.py is imported, because `from numpy.random import default_rng` keeps the function it finds.
    if getattr(early_config.known_args_namespace, "moved_out", None):
        _shift_seeds(early_config.known_args_namespace.moved_seed)


def _seed(config):
    # Without this a test that fails or is skipped uses a different share of the global random stream, and every
    # later test that draws from it would look as if its numbers had moved.
    if config.getoption("--moved-out") and not config.getoption("--moved-no-seed"):
        random.seed(0)  # with --moved-seed these two are shifted like any other
        np.random.seed(0)


def pytest_configure(config):
    if not config.getoption("--moved-out"):
        return
    if _state["seed"] != config.getoption("--moved-seed"):  # the plugin was named too late, in a conftest.py
        _shift_seeds(config.getoption("--moved-seed"))
    _seed(config)
    if not hasattr(config, "workerinput") and os.path.isdir(os.path.dirname(os.path.abspath(config.getoption("--moved-out")))):
        for path in _parts(config.getoption("--moved-out")):  # left behind by a run that was cut off
            os.remove(path)
    import numpy.testing as nt
    for name in ("assert_allclose", "assert_almost_equal", "assert_array_almost_equal", "assert_approx_equal",
                 "assert_equal", "assert_array_equal", "assert_array_less", "assert_array_almost_equal_nulp"):
        _wrap(nt, name, ("actual", "desired"))
    for name in ("allclose", "isclose", "array_equal"):
        _wrap(np, name, ("a", "b"), tests_only=True)
    _wrap(math, "isclose", ("a", "b"), tests_only=True)
    _wrap_approx()
    try:
        import pandas.testing as pt
        import pandas._testing as pt2
    except ImportError:
        return
    for owner in (pt, pt2):
        for name in ("assert_series_equal", "assert_frame_equal", "assert_almost_equal"):
            _wrap(owner, name, ("left", "right"))


def pytest_make_collect_report(collector):
    _seed(collector.config)  # test files that draw random inputs while being imported


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    _seed(item.config)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    _state["node"] = item.nodeid
    code = getattr(inspect.unwrap(getattr(item, "function", None)), "__code__", None)
    # A test inherited from a class in another file runs that file's lines.
    _state["files"] = {str(f).replace("\\", "/") for f in (item.path, code and code.co_filename) if f}
    yield
    _state["node"] = None


def pytest_assertion_pass(item, lineno, orig, expl):
    _state["asserts_seen"] = True
    text = expl.split("\n")[0][:2000]
    if "..." in text:  # pytest shortened it, so which numbers are left is arbitrary
        _state["not_kept"]["shortened_asserts"] += 1
        return
    numbers = [float(x) for x in _NUMBER.findall(_QUOTED.sub("", text))]
    if "{" in text:  # sets print in any order
        numbers.sort()
    if numbers and not _WRAPPED.search(orig):
        _state["node"] = _state["node"] or item.nodeid
        _keep("assert", _line(str(item.path).replace("\\", "/"), lineno, f"assert {orig}"), left=numbers)


def pytest_terminal_summary(terminalreporter, config):
    out = config.getoption("--moved-out")
    if out:
        terminalreporter.write_line(f"moved: {_state['kept']} comparisons kept in {out}")
        if _state.get("not_found"):
            terminalreporter.write_line(f"moved: {_state['not_found']} of the tests in {config.getoption('--moved-only')} are not here. A test with random numbers in its name gets another name with other seeds.")
        if not _state.get("asserts_seen") and "passed" in _state["outcome"].values():
            terminalreporter.write_line("moved: pytest passed on no plain `assert` lines. If your tests have any, add -o enable_assertion_pass_hook=true and delete the __pycache__ folders in your tests.")


def pytest_runtest_logreport(report):
    if report.when == "call" or report.outcome != "passed":
        if _state["outcome"].get(report.nodeid) != "failed":
            _state["outcome"][report.nodeid] = report.outcome


def _text(x):
    return np.frombuffer(json.dumps(x).encode(), dtype=np.uint8)


def _parts(out):
    """The files that the processes of pytest-xdist write beside this one."""
    folder, name = os.path.split(os.path.abspath(out))
    return sorted(os.path.join(folder, f) for f in os.listdir(folder) if re.fullmatch(re.escape(name) + r"\.gw\d+", f))


def _collect_from_workers(out):
    """With pytest-xdist each process writes a file of its own. Put them together."""
    for path in _parts(out):
        at = 0
        with np.load(path) as z:
            keys, about = json.loads(z["keys"].tobytes()), json.loads(z["about"].tobytes())
            lengths, values = z["lengths"], z["values"]
        os.remove(path)
        for key, size in zip(keys, lengths):
            _state["data"][tuple(key)] = values[at:at + size]
            at += size
        _state["lines"].update(about["lines"])
        _state["asserts_seen"] = _state.get("asserts_seen") or about["asserts_seen"]
        for k, v in about["not_kept"].items():
            _state["not_kept"][k] += v


@pytest.hookimpl(trylast=True)  # after pytest-xdist has waited for its processes
def pytest_sessionfinish(session):
    config = session.config
    out = config.getoption("--moved-out")
    if not out:
        return
    worker = getattr(config, "workerinput", None)
    if worker:
        out = f"{out}.{worker['workerid']}"
    elif config.pluginmanager.hasplugin("dsession"):  # pytest-xdist is on
        _collect_from_workers(out)
    data = _state["data"]
    _state["kept"] = len({k[:-1] for k in data})
    about = {"outcome": _state["outcome"], "not_kept": _state["not_kept"], "lines": _state["lines"], "asserts_seen": bool(_state.get("asserts_seen"))}
    with open(out, "wb") as fh:  # an open file, so that numpy adds no ending to the name
        np.savez_compressed(fh, keys=_text(list(data)), lengths=np.array([a.size for a in data.values()], dtype=np.int64), values=np.concatenate([*data.values(), np.empty(0)]), about=_text(about))
