"""Inputs for scikit-bio, written by an AI agent. No expected answers: pytest-moved keeps what comes back, to compare between versions."""
import random

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _same_draws():
    random.seed(0)
    np.random.seed(0)


def keep(value):
    """Hand every number that comes back to the plugin. It can't fail because an answer is wrong."""
    if hasattr(value, "select_dtypes"):
        value = value.select_dtypes(["number", "bool"]).to_numpy(dtype=float)
    value = np.ma.filled(value, np.nan) if isinstance(value, np.ma.MaskedArray) else np.asarray(value)
    value = value if value.dtype.kind == "c" else value.astype(float)
    np.testing.assert_array_equal(value, value)


import io
import pickle

from skbio.tree import BPTree, TreeNode
from skbio.tree.bp import parse_jplace, parse_newick, write_jplace, write_newick

NWK = "((a:1,b:2)c:3,(d:4,(e:5,f:6)g:7,h:8)i:9,j:10)root;"
CHAIN = "((((a:1)b:2)c:3,((d:4,e:5)f:6)g:7)h:8)root;"


def bp_of(newick):
    return BPTree.from_treenode(TreeNode.read([newick]))


def random_bp(n_tips, seed):
    rng = np.random.default_rng(seed)
    parts = ["t%d:%.3f" % (i, rng.random()) for i in range(n_tips)]
    k = 0
    while len(parts) > 1:
        size = min(len(parts), int(rng.integers(1, 5)))
        idx = sorted(rng.choice(len(parts), size=size, replace=False).tolist(), reverse=True)
        kids = [parts.pop(i) for i in idx]
        parts.append("(%s)n%d:%.3f" % (",".join(kids), k, rng.random()))
        k += 1
    return bp_of(parts[0] + ";")


def opens(bp):
    return [int(i) for i in np.flatnonzero(bp.data)]


def keep_names(names):
    keep([-1 if n is None else sum((k + 1) * ord(c) for k, c in enumerate(n)) for n in names])


def keep_tree(bp):
    keep(bp.data)
    keep([bp.length(i) for i in opens(bp)])
    keep([bp.edge(i) for i in opens(bp)])
    keep_names([bp.name(i) for i in opens(bp)])


def keep_navigation(bp, pos):
    for f in ("close", "depth", "parent", "first_child", "last_child", "next_sibling",
              "previous_sibling", "preorder_rank", "postorder_rank", "level_next",
              "deepest_node", "height", "count"):
        keep([getattr(bp, f)(i) for i in pos])
    keep([bp.count(i, tips=True) for i in pos])
    keep([bp.level_ancestor(i, d) for i in pos for d in (-1, 0, 1, 2, 3)])


def test_navigation_on_ten_node_tree_opening_positions():
    bp = bp_of(NWK)
    pos = opens(bp)
    keep_navigation(bp, pos)
    keep([bp.is_tip(i) for i in pos])
    keep([bp.preorder_select(k) for k in range(len(bp))])
    keep([bp.postorder_select(k) for k in range(1, len(bp) + 1)])


def test_navigation_on_ten_node_tree_closing_positions():
    bp = bp_of(NWK)
    pos = [int(i) for i in np.flatnonzero(bp.data == 0)]
    for f in ("close", "depth", "parent", "first_child", "last_child", "next_sibling",
              "previous_sibling", "preorder_rank", "postorder_rank", "count",
              "deepest_node", "height"):
        keep([getattr(bp, f)(i) for i in pos])
    keep([bp.level_ancestor(i, 1) for i in pos])


def test_lca_every_pair_of_opening_positions_including_self():
    bp = bp_of(NWK)
    keep([[bp.lca(i, j) for j in opens(bp)] for i in opens(bp)])


def test_lca_every_pair_of_positions_including_closing():
    bp = bp_of(NWK)
    n = bp.data.size
    keep([[bp.lca(i, j) for j in range(n)] for i in range(n)])


def test_is_ancestor_every_pair_of_positions():
    bp = bp_of(NWK)
    n = bp.data.size
    keep([[bp.is_ancestor(i, j) for j in range(n)] for i in range(n)])


def test_rmq_rMq_mincount_every_range():
    bp = bp_of(NWK)
    n = bp.data.size
    for f in (bp.rmq, bp.rMq):
        keep([f(i, j) for i in range(n) for j in range(n)])
    keep([bp.mincount(i, j) for i in range(n) for j in range(i, n)])


def test_minselect_with_q_from_one_to_beyond():
    bp = bp_of(NWK)
    n = bp.data.size
    for i, j in [(0, n - 1), (1, 8), (3, 3), (2, 12)]:
        for q in (1, 2, 3, 20):
            r = bp.minselect(i, j, q)
            keep(-99 if r is None else r)


@pytest.mark.parametrize("which", ["close_depth_parent", "lca_and_ranges", "search"])
def test_four_parenthesis_tree(which):
    bp = BPTree(np.array([1, 1, 0, 0], dtype=np.uint8))
    if which == "close_depth_parent":
        for f in ("close", "depth", "parent", "preorder_rank", "postorder_rank", "count"):
            keep([getattr(bp, f)(i) for i in range(4)])
        keep([bp.first_child(i) for i in (0, 1)])
        keep([bp.last_child(i) for i in (0, 1)])
    elif which == "lca_and_ranges":
        keep([[bp.lca(i, j) for j in range(4)] for i in range(4)])
        keep([[bp.is_ancestor(i, j) for j in range(4)] for i in range(4)])
        keep([[bp.rmq(i, j) for j in range(4)] for i in range(4)])
        keep([[bp.rMq(i, j) for j in range(4)] for i in range(4)])
    else:
        keep([bp.previous_sibling(i) for i in range(4)])
        keep([bp.next_sibling(i) for i in range(4)])
        keep([bp.level_ancestor(1, d) for d in (1, 2)])
        keep([bp.deepest_node(0), bp.height(0), bp.level_next(0), bp.level_next(1)])


def test_navigation_on_random_tree_of_300_tips():
    bp = random_bp(300, 1)
    pos = opens(bp)
    keep_navigation(bp, pos[::3])
    rng = np.random.default_rng(2)
    pairs = rng.integers(0, bp.data.size, size=(1500, 2))
    keep([bp.lca(int(i), int(j)) for i, j in pairs])
    keep([bp.rmq(int(min(p)), int(max(p))) for p in pairs])
    keep([bp.rMq(int(min(p)), int(max(p))) for p in pairs])


def test_BPTree_from_column_of_2d_array_noncontiguous():
    base = bp_of(NWK).data
    two = np.stack([base, base], axis=1)
    bp = BPTree(two[:, 0])
    pos = [int(i) for i in np.flatnonzero(base)]
    keep(len(bp))
    keep([bp.is_tip(i) for i in pos])
    keep([bp.depth(i) for i in pos])
    keep([bp.preorder_rank(i) for i in pos])
    keep([bp.first_child(i) for i in pos])


def test_shear_with_noncontiguous_lengths_array():
    ref = bp_of(NWK)
    lengths = np.arange(2 * ref.data.size, dtype=np.float64)[::2].copy()
    two = np.stack([lengths, -lengths - 100], axis=1)
    names = np.array([ref.name(i) if ref.data[i] else None for i in range(ref.data.size)], dtype=object)
    bp = BPTree(ref.data.copy(), lengths=two[:, 0], names=names)
    keep([bp.length(i) for i in opens(bp)])
    keep_tree(bp.shear({"a", "e", "j"}))
    keep_tree(bp.collapse())


def test_shear_then_collapse_on_nested_tree():
    bp = bp_of(NWK)
    for tips in ({"a"}, {"e", "f"}, {"a", "f", "j", "zz"}):
        s = bp.shear(tips)
        keep_tree(s)
        keep_tree(s.collapse())
    keep_tree(random_bp(100, 5).shear({"t%d" % i for i in range(0, 100, 7)}).collapse())


def test_collapse_single_child_chains():
    bp = bp_of(CHAIN)
    keep_tree(bp.collapse())
    keep_tree(bp_of("((a:1)b:2)r;").collapse())


def test_to_array_and_TreeNode_from_bptree():
    bp = random_bp(60, 3)
    arr = bp.to_array()
    keep(arr["child_index"])
    keep(arr["length"])
    keep_names(arr["name"])
    keep([[k, v.id, v.is_tip()] for k, v in sorted(arr["id_index"].items())])
    tree = TreeNode.from_bptree(bp)
    keep([n.length or 0.0 for n in tree.preorder()])
    keep_names([n.name for n in tree.preorder()])


def test_read_write_newick_with_edge_numbers_and_quotes():
    text = "(('a b':1.5{0},c_d:2{1})x:3{2},[comment]e:1e-3{3})r{4};\n"
    bp = BPTree.read([text])
    keep_tree(bp)
    keep([bp.edge_from_number(n) for n in range(6)])
    out = io.StringIO()
    bp.write(out)
    keep([ord(c) for c in out.getvalue()])
    out = io.StringIO()
    write_newick(parse_newick("((a:1{0},b:2{1})c:3{2},d:4{3});", False), out, True)
    keep([ord(c) for c in out.getvalue()])


def test_parse_and_write_jplace():
    doc = ('{"tree": "((a:1{0},b:2{1})c:3{2},d:4{3})r{4};", '
           '"placements": [{"p": [[1, -10.5, 0.9, 0.1, 0.2], [0, -12, 0.1, 0.3, 0.4]], "n": ["q1"]}], '
           '"fields": ["edge_num", "likelihood", "like_weight_ratio", "distal_length", "pendant_length"], '
           '"version": 3, "metadata": {}}')
    df, tree = parse_jplace(doc)
    keep(df)
    keep_tree(tree)
    out = io.StringIO()
    write_jplace(tree, out)
    keep([ord(c) for c in out.getvalue()])


def test_pickle_npz_and_setters():
    bp = bp_of(NWK)
    bp2 = pickle.loads(pickle.dumps(bp))
    keep_tree(bp2)
    buf = io.BytesIO()
    bp.to_npz(buf)
    buf.seek(0)
    keep_tree(BPTree.from_npz(buf))
    bp.set_lengths(np.arange(bp.data.size, dtype=np.float64))
    bp.set_edges(np.arange(bp.data.size, dtype=np.int32)[::-1].copy())
    keep_tree(bp)
    keep([bp.edge_from_number(n) for n in range(bp.data.size)])
    keep(len(bp))
    keep([ord(c) for c in repr(bp)])
