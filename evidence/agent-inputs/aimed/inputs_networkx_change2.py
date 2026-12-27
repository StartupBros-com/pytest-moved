"""Inputs for networkx, written by an AI agent. No expected answers: pytest-moved keeps what comes back, to compare between versions."""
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


import networkx as nx


def gbc(G, C, **kw):
    keep(nx.group_betweenness_centrality(G, C, **kw))


def both(G, C, **kw):
    gbc(G, C, normalized=True, **kw)
    gbc(G, C, normalized=False, **kw)


# The old code raises KeyError when one group node reaches another but not back,
# so directed groups here are single nodes, mutually reachable nodes, or unconnected ones.


def singles(G, nodes, **kw):
    for n in nodes:
        both(G, [n], **kw)


def test_gbc_directed_path_single_groups():
    G = nx.path_graph(6, create_using=nx.DiGraph)
    singles(G, range(6))
    both(G, [[0], [2], [5]])


def test_gbc_directed_out_star_and_in_star():
    G = nx.DiGraph([(0, i) for i in range(1, 6)])
    singles(G, [0, 1])
    both(G, [1, 2, 3])
    singles(G.reverse(), [0, 1])
    both(G.reverse(), [1, 2])


def test_gbc_directed_two_cycles_joined_one_way():
    G = nx.DiGraph([(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5), (5, 3)])
    for C in ([0], [2], [3], [5], [0, 1], [0, 2], [3, 5], [3, 4, 5]):
        both(G, C)


def test_gbc_directed_random_not_strongly_connected():
    for seed in range(6):
        G = nx.gnp_random_graph(15, 0.1, seed=seed, directed=True)
        singles(G, [0, 4, 9])
        big = sorted(max(nx.strongly_connected_components(G), key=len))[:3]
        both(G, big)


def test_gbc_directed_dag_singles_and_antichain():
    G = nx.DiGraph([(0, 2), (1, 2), (2, 3), (2, 4), (3, 5), (4, 5)])
    singles(G, [2, 3, 5])
    both(G, [3, 4])
    both(G, [0, 1])


def test_gbc_directed_weighted_not_strongly_connected():
    rng = np.random.default_rng(3)
    G = nx.gnp_random_graph(12, 0.14, seed=4, directed=True)
    for u, v in G.edges:
        G[u][v]["weight"] = int(rng.integers(1, 4))
    singles(G, [0, 1, 5, 7], weight="weight")
    big = sorted(max(nx.strongly_connected_components(G), key=len))[:3]
    both(G, big, weight="weight")


def test_gbc_directed_with_isolated_nodes():
    G = nx.cycle_graph(5, create_using=nx.DiGraph)
    G.add_nodes_from([5, 6])
    both(G, [0])
    both(G, [0, 5])
    both(G, [5])


def test_gbc_directed_not_strongly_connected_endpoints_true():
    G = nx.gnp_random_graph(12, 0.12, seed=1, directed=True)
    both(G, [0], endpoints=True)
    both(G, [3], endpoints=True)


def test_gbc_directed_strongly_connected_ordinary():
    G = nx.cycle_graph(8, create_using=nx.DiGraph)
    G.add_edges_from([(0, 4), (5, 1)])
    both(G, [0])
    both(G, [1, 4, 6])


def test_gbc_undirected_disconnected():
    G = nx.disjoint_union(nx.path_graph(5), nx.cycle_graph(4))
    for C in ([2], [2, 6], [0, 1, 2], [[1], [5, 7]]):
        both(G, C)


def test_gbc_undirected_with_isolate_in_group():
    G = nx.path_graph(4)
    G.add_node(4)
    both(G, [4])
    both(G, [1, 4])


def test_gbc_undirected_connected_karate():
    G = nx.karate_club_graph()
    both(G, [0, 33, 2], weight=None)
    both(G, [0, 33], weight="weight")


def test_gbc_empty_group_directed_path():
    both(nx.path_graph(5, create_using=nx.DiGraph), [[]])


def test_gbc_directed_group_leaves_two_outside():
    G = nx.DiGraph([(0, 1), (1, 2), (2, 0), (2, 3), (3, 4)])
    both(G, [0, 1, 2])


def test_gbc_multidigraph_not_strongly_connected():
    G = nx.MultiDiGraph([(0, 1), (0, 1), (1, 2), (2, 3), (3, 1), (3, 4)])
    both(G, [1])
    both(G, [1, 3])
    both(G, [0])
    both(G, [4])
