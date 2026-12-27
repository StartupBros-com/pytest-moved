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


def weighted(G, seed, high=4):
    rng = np.random.default_rng(seed)
    for u, v in G.edges:
        G[u][v]["weight"] = int(rng.integers(1, high))
    return G


def grid(a, b):
    return nx.convert_node_labels_to_integers(nx.grid_2d_graph(a, b), ordering="sorted")


def test_gbc_grid_3x3_three_and_four_nodes():
    both(grid(3, 3), [1, 4, 7])
    both(grid(3, 3), [0, 4, 8])
    both(grid(3, 3), [1, 3, 5, 7])


def test_gbc_grid_4x5_groups_of_3_to_6():
    G = grid(4, 5)
    for C in ([0, 6, 12], [1, 7, 13, 19], [5, 6, 7, 11, 12], [0, 2, 6, 8, 10, 12]):
        both(G, C)


def test_gbc_hypercube_q4_groups():
    G = nx.convert_node_labels_to_integers(nx.hypercube_graph(4), ordering="sorted")
    for C in ([0, 1, 3], [0, 3, 5, 6], [0, 1, 3, 7, 15]):
        both(G, C)


def test_gbc_cycle_even_and_path_groups():
    both(nx.cycle_graph(10), [0, 2, 5])
    both(nx.cycle_graph(8), [0, 1, 4, 6])
    both(nx.path_graph(9), [2, 4, 6])


def test_gbc_karate_club_unweighted():
    G = nx.karate_club_graph()
    for C in ([0, 33, 2], [0, 1, 2, 3], [5, 8, 13, 19, 31, 32]):
        both(G, C, weight=None)


def test_gbc_karate_club_weighted():
    G = nx.karate_club_graph()
    for C in ([0, 33, 2], [0, 1, 2, 3, 8]):
        both(G, C, weight="weight")


def test_gbc_complete_bipartite_groups():
    both(nx.complete_bipartite_graph(3, 4), [0, 1, 3])
    both(nx.complete_bipartite_graph(4, 4), [0, 4, 1, 5])


def test_gbc_random_gnp_several_seeds_group_of_4():
    for seed in range(8):
        G = nx.gnp_random_graph(16, 0.22, seed=seed)
        both(G, [0, 3, 7, 11])


def test_gbc_random_gnp_endpoints_true():
    for seed in range(4):
        G = nx.gnp_random_graph(14, 0.25, seed=seed)
        both(G, [1, 2, 5, 9], endpoints=True)


def scc_group(G, k):
    """Old code needs directed group nodes to reach each other, so take them from one strong component."""
    return sorted(max(nx.strongly_connected_components(G), key=len))[:k]


def test_gbc_directed_random_graphs():
    for seed in range(6):
        G = nx.gnp_random_graph(14, 0.22, seed=seed, directed=True)
        both(G, scc_group(G, 4))


def test_gbc_directed_bidirected_grid_and_oriented_torus():
    both(grid(4, 4).to_directed(), [1, 5, 10, 6])
    T = nx.grid_2d_graph(4, 4, periodic=True, create_using=nx.DiGraph)
    T = nx.convert_node_labels_to_integers(T, ordering="sorted")
    both(T, [1, 5, 10])
    both(T, [0, 2, 5, 7, 8])


def test_gbc_weighted_grid_integer_weights():
    for seed in range(4):
        G = weighted(grid(4, 4), seed, high=3)
        both(G, [1, 5, 6, 10], weight="weight")


def test_gbc_weighted_directed_random():
    for seed in range(4):
        G = weighted(nx.gnp_random_graph(13, 0.3, seed=seed, directed=True), seed, high=3)
        both(G, scc_group(G, 4), weight="weight")


def test_gbc_list_of_groups_on_grid():
    both(grid(4, 4), [[5], [5, 6], [1, 5, 9], [0, 5, 10, 15]])


def test_gbc_disconnected_two_grids_group_across():
    G = nx.disjoint_union(grid(3, 3), grid(3, 3))
    both(G, [1, 4, 7, 13])


def test_gbc_barabasi_albert_large_group():
    G = nx.barabasi_albert_graph(30, 3, seed=2)
    both(G, [0, 1, 2, 3, 4, 5, 6, 7])


def test_gbc_single_and_pair_groups_grid():
    both(grid(4, 4), [5])
    both(grid(4, 4), [5, 10])


def test_prominent_group_grid_k3():
    G = grid(3, 4)
    for greedy in (False, True):
        value, group = nx.prominent_group(G, 3, greedy=greedy)
        keep(value)
        keep(sorted(group))
        gbc(G, sorted(group))
