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




import itertools
import math
from numbers import Number

import networkx as nx
from networkx.algorithms import approximation as apx
from networkx.algorithms import bipartite
from networkx.algorithms import community as cm
from networkx.algorithms import threshold
from networkx.algorithms.isomorphism import ISMAGS, DiGraphMatcher, GraphMatcher


def flat(x, out):
    """Turn a result into a list of numbers, in an order that does not depend on hashing."""
    if isinstance(x, nx.Graph):
        out += [x.number_of_nodes(), x.number_of_edges(), int(x.is_directed()), int(x.is_multigraph())]
        flat(sorted(x.nodes, key=repr), out)
        edges = [((e[0], e[1]) if x.is_directed() else tuple(sorted(e[:2], key=repr)), e[2]) for e in x.edges(data=True)]
        for ends, data in sorted(edges, key=lambda t: (repr(t[0]), repr(sorted(t[1].items(), key=repr)))):
            flat(ends, out)
            flat({k: v for k, v in data.items()}, out)
    elif isinstance(x, dict):
        for key in sorted(x, key=repr):
            flat(key, out)
            flat(x[key], out)
    elif isinstance(x, (set, frozenset)):
        items = [sorted(i, key=repr) if isinstance(i, (set, frozenset)) else i for i in x]
        out.append(len(items))
        for i in sorted(items, key=repr):
            flat(i, out)
    elif isinstance(x, np.ndarray):
        out += list(np.ravel(x))
    elif hasattr(x, "toarray"):
        out += list(np.ravel(x.toarray()))
    elif isinstance(x, (Number, np.bool_)):
        out.append(x)
    elif x is None:
        out.append(-999)
    elif isinstance(x, str):
        out.append(sum((i + 1) * ord(c) for i, c in enumerate(x)))
    else:
        items = list(x)
        out.append(len(items))
        for i in items:
            flat(i, out)


def k(*results):
    for r in results:
        out = []
        flat(r, out)
        keep(np.array(out, dtype=complex if any(isinstance(v, (complex, np.complexfloating)) for v in out) else float))


def parts(p):
    return sorted(sorted(c) for c in p)


def kar():
    return nx.karate_club_graph()


def wg(n=14, p=0.3, seed=3, directed=False):
    G = nx.gnp_random_graph(n, p, seed=seed, directed=directed)
    rng = np.random.default_rng(seed)
    for u, v in G.edges:
        G[u][v]["weight"] = int(rng.integers(1, 10))
        G[u][v]["capacity"] = int(rng.integers(1, 12))
    return G


def dg():
    return wg(12, 0.22, 5, directed=True)


def dag():
    G = nx.DiGraph([(u, v) for u, v in dg().edges if u < v])
    for u, v in G.edges:
        G[u][v]["weight"] = (3 * u + v) % 7 - 1
    return G


def two_parts():
    G = nx.disjoint_union(nx.cycle_graph(5), nx.path_graph(4))
    G.add_node(20)
    return G


def mg():
    G = nx.MultiGraph()
    G.add_weighted_edges_from([(0, 1, 2), (0, 1, 5), (1, 2, 1), (2, 3, 4), (3, 0, 1), (2, 2, 3), (1, 3, 2)])
    return G


# ---- centrality ----
def test_betweenness_weighted_endpoints():
    G = wg()
    k(nx.betweenness_centrality(G, weight="weight", endpoints=True), nx.betweenness_centrality(G, normalized=False))


def test_betweenness_sampled_k_directed():
    k(nx.betweenness_centrality(dg(), k=5, seed=1), nx.betweenness_centrality(dg(), k=5, seed=1, endpoints=True, normalized=False))


def test_edge_betweenness_multigraph_and_sampled():
    k(nx.edge_betweenness_centrality(mg(), weight="weight"), nx.edge_betweenness_centrality(kar(), k=7, seed=2))


def test_betweenness_subsets():
    G = dg()
    k(nx.betweenness_centrality_subset(G, [0, 1, 2], [3, 4, 5], normalized=True))
    k(nx.edge_betweenness_centrality_subset(wg(), [0, 1], [5, 6, 0], weight="weight"))


def test_closeness_directed_disconnected_incremental():
    G = two_parts()
    k(nx.closeness_centrality(G), nx.closeness_centrality(G, wf_improved=False), nx.closeness_centrality(dg(), distance="weight"))
    H = nx.path_graph(6)
    k(nx.incremental_closeness_centrality(H, (0, 5), nx.closeness_centrality(H)))


def test_current_flow_betweenness_solvers():
    G = wg(10, 0.5, 1)
    for solver in ["full", "lu", "cg"]:
        k(nx.current_flow_betweenness_centrality(G, weight="weight", solver=solver))


def test_edge_current_flow_and_subset():
    G = wg(9, 0.5, 2)
    k(nx.edge_current_flow_betweenness_centrality(G, weight="weight", normalized=False))
    k(nx.current_flow_betweenness_centrality_subset(G, [0, 1], [5, 6]))
    k(nx.edge_current_flow_betweenness_centrality_subset(G, [0], [7, 8], weight="weight"))


def test_approximate_current_flow_and_closeness():
    G = wg(12, 0.45, 4)
    k(nx.approximate_current_flow_betweenness_centrality(G, epsilon=0.6, seed=3))
    k(nx.current_flow_closeness_centrality(G, weight="weight"))


def test_degree_centralities_and_single_node():
    k(nx.degree_centrality(mg()), nx.in_degree_centrality(dg()), nx.out_degree_centrality(dg()), nx.degree_centrality(nx.empty_graph(1)))


def test_dispersion_options():
    G = kar()
    k(nx.dispersion(G, 0, 33), nx.dispersion(G, 0, alpha=0.6, b=1.0, c=2.0), nx.dispersion(G, 0, 1, normalized=False))


def test_eigenvector_weighted_and_numpy():
    G = wg()
    k(nx.eigenvector_centrality(G, weight="weight", max_iter=1000), nx.eigenvector_centrality_numpy(G, weight="weight"))
    k(nx.eigenvector_centrality(kar(), nstart={n: n + 1 for n in kar()}))


def test_katz_beta_dict():
    G = dg()
    beta = {n: 1 + n / 10 for n in G}
    k(nx.katz_centrality(G, alpha=0.05, beta=beta, weight="weight", max_iter=5000), nx.katz_centrality_numpy(G, alpha=0.02, beta=beta, normalized=False))


def test_group_betweenness_lists():
    G = kar()
    k(nx.group_betweenness_centrality(G, [0, 33, 2]), nx.group_betweenness_centrality(G, [[0, 1], [5, 6]], endpoints=True, normalized=False))
    k(nx.group_betweenness_centrality(wg(), [1, 4], weight="weight"))


def test_prominent_group_modes():
    for greedy in [False, True]:
        val, group = nx.prominent_group(kar(), 3, greedy=greedy)
        k(val, sorted(group))


def test_group_closeness_and_degree():
    G = dg()
    k(nx.group_closeness_centrality(G, {0, 1}, weight="weight"), nx.group_degree_centrality(kar(), {0, 33}))
    k(nx.group_in_degree_centrality(G, {0, 1}), nx.group_out_degree_centrality(G, {0, 1}))


def test_harmonic_sources_nbunch_distance():
    G = dg()
    k(nx.harmonic_centrality(G, nbunch=[0, 1, 2], distance="weight"), nx.harmonic_centrality(G, sources=[3, 4]))


def test_laplacian_centrality_directed_types():
    k(nx.laplacian_centrality(wg()), nx.laplacian_centrality(kar(), normalized=False, nodelist=[0, 1, 2]))
    k(nx.laplacian_centrality(dg(), walk_type="pagerank", alpha=0.9))


def test_load_centrality_cutoff_weight():
    G = wg()
    k(nx.load_centrality(G, weight="weight"), nx.load_centrality(G, cutoff=2), nx.edge_load_centrality(kar()))


def test_percolation_centrality_states():
    G = wg()
    states = {n: (n % 5) / 4 for n in G}
    k(nx.percolation_centrality(G, states=states, weight="weight"), nx.percolation_centrality(dg(), states={n: 0.5 for n in dg()}))


def test_reaching_centrality():
    G = dg()
    k(nx.global_reaching_centrality(G), nx.global_reaching_centrality(G, weight="weight"), nx.local_reaching_centrality(G, 0, weight="weight", normalized=False))
    k(nx.global_reaching_centrality(kar(), weight="weight"))


def test_second_order_and_subgraph_centrality():
    G = kar()
    k(nx.second_order_centrality(G), nx.subgraph_centrality(G), nx.subgraph_centrality_exp(G), nx.subgraph_centrality(G, normalized=True), nx.estrada_index(G))
    k(nx.communicability_betweenness_centrality(wg(8, 0.6, 2)))


def test_trophic():
    G = nx.DiGraph([(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (4, 1), (4, 4)])
    nx.set_edge_attributes(G, 2.0, "weight")
    k(nx.trophic_levels(G), nx.trophic_differences(G), nx.trophic_incoherence_parameter(G), nx.trophic_incoherence_parameter(G, cannibalism=True))


def test_voterank():
    k(nx.voterank(kar()), nx.voterank(dg(), number_of_nodes=4))


def test_pagerank_personalized_dangling():
    G = dg()
    G.add_edge(0, 50, weight=2)
    k(nx.pagerank(G, personalization={0: 1, 1: 3}, dangling={2: 1}), nx.pagerank(G, alpha=0.5, weight=None, nstart={n: 1 for n in G}))
    k(nx.google_matrix(G, personalization={3: 1}))


def test_hits():
    h, a = nx.hits(dg())
    k(h, a)
    h, a = nx.hits(kar(), normalized=False)
    k(h, a)


def test_vitality_wiener_families():
    G = wg()
    k(nx.closeness_vitality(G, weight="weight"), nx.closeness_vitality(nx.path_graph(4), node=1))
    k(nx.wiener_index(G, weight="weight"), nx.wiener_index(dg()), nx.schultz_index(G, weight="weight"), nx.gutman_index(G), nx.hyper_wiener_index(kar()))


# ---- distances and linear algebra ----
def test_eccentricity_diameter_weighted():
    G = wg(16, 0.35, 8)
    k(nx.eccentricity(G, weight="weight"), nx.diameter(G, weight="weight"), nx.radius(G, weight="weight"))
    k(sorted(nx.periphery(G, weight="weight")), sorted(nx.center(G, weight="weight")))


def test_diameter_usebounds():
    G = nx.barbell_graph(6, 5)
    k(nx.diameter(G, usebounds=True), nx.radius(G, usebounds=True), sorted(nx.periphery(G, usebounds=True)), sorted(nx.center(G, usebounds=True)))


def test_harmonic_diameter_disconnected():
    k(nx.harmonic_diameter(two_parts()), nx.harmonic_diameter(dg(), weight="weight"))


def test_centroid_and_tree_center():
    T = nx.random_labeled_tree(25, seed=4)
    k(sorted(nx.centroid(T)), sorted(nx.center(T)), sorted(nx.tree.centroid(T)))
    for n in T:
        T.nodes[n]["m"] = n % 4
    k(sorted(nx.centroid(T, attr="m")))


def test_resistance_distance_forms():
    G = wg(9, 0.5, 6)
    k(nx.resistance_distance(G, 0, 3, weight="weight"), nx.resistance_distance(G, nodeA=1, weight="weight", invert_weight=False), nx.resistance_distance(G, nodeB=2))


def test_effective_resistance_and_kemeny():
    G = wg(9, 0.5, 6)
    k(nx.effective_graph_resistance(G, weight="weight"), nx.effective_graph_resistance(G, weight="weight", invert_weight=False))
    k(nx.kemeny_constant(G), nx.kemeny_constant(G, weight="weight"), nx.effective_graph_resistance(two_parts()))


def test_barycenter_and_efficiency():
    k(sorted(nx.barycenter(wg(16, 0.35, 8), weight="weight")), nx.global_efficiency(two_parts()), nx.local_efficiency(kar()), nx.efficiency(two_parts(), 0, 7))


def test_adjacency_incidence_matrices():
    G = mg()
    k(nx.adjacency_matrix(G, nodelist=[3, 1, 0]), nx.incidence_matrix(G, oriented=True, weight="weight"), nx.incidence_matrix(dg()))


def test_laplacian_variants():
    G = mg()
    k(nx.laplacian_matrix(G), nx.normalized_laplacian_matrix(G), nx.normalized_laplacian_matrix(two_parts()))


def test_directed_laplacians():
    G = nx.DiGraph([(0, 1), (1, 2), (2, 0), (2, 3), (3, 0), (1, 3)])
    for walk in ["random", "lazy", "pagerank"]:
        k(nx.directed_laplacian_matrix(G, walk_type=walk), nx.directed_combinatorial_laplacian_matrix(G, walk_type=walk))
    k(nx.directed_laplacian_matrix(dg()))


def test_magnetic_laplacian_and_spectrum():
    G = dg()
    k(nx.magnetic_laplacian_matrix(G, q=0.1, weight="weight"), nx.magnetic_laplacian_matrix(G, normalized=True))
    k(np.sort(nx.magnetic_spectrum(G, q=0.3)))


def test_modularity_matrices_and_bethe():
    k(nx.modularity_matrix(wg(), weight="weight"), nx.directed_modularity_matrix(dg(), weight="weight"), nx.bethe_hessian_matrix(kar()), nx.bethe_hessian_matrix(wg(), r=2.0))


def test_spectra():
    G = wg(8, 0.5, 2)
    for f in [nx.laplacian_spectrum, nx.normalized_laplacian_spectrum, nx.adjacency_spectrum, nx.modularity_spectrum, nx.bethe_hessian_spectrum]:
        k(np.sort(np.real(f(G))))


def test_algebraic_connectivity_methods():
    G = wg(16, 0.35, 8)
    for method in ["tracemin_pcg", "tracemin_lu", "lanczos", "lobpcg"]:
        k(nx.algebraic_connectivity(G, weight="weight", method=method, seed=1), nx.algebraic_connectivity(G, normalized=True, method=method, seed=1))


def test_fiedler_ordering_bisection():
    G = nx.barbell_graph(5, 2)
    v = nx.fiedler_vector(G, seed=2)
    k(v * np.sign(v[0]), sorted(sorted(s) for s in nx.spectral_bisection(G, seed=2)), nx.spectral_ordering(nx.path_graph(9), seed=2))


def test_attr_matrix():
    G = wg(8, 0.6, 2)
    for n in G:
        G.nodes[n]["c"] = n % 3
    k(nx.attr_matrix(G, edge_attr="weight", node_attr="c", rc_order=[0, 1, 2]), nx.attr_matrix(G, node_attr="c", normalized=True, rc_order=[2, 1, 0]))
    k(nx.attr_sparse_matrix(G, edge_attr="weight", rc_order=list(range(8))))


def test_to_from_numpy_scipy():
    G = mg()
    for agg in ["sum", "min", "max"]:
        w = {"sum": sum, "min": min, "max": max}[agg]
        k(nx.to_numpy_array(G, multigraph_weight=w, nonedge=-1.0))
    A = np.array([[0, 2, 0], [2, 1, 3], [0, 3, 0]])
    k(nx.from_numpy_array(A), nx.from_numpy_array(A, parallel_edges=True, create_using=nx.MultiGraph), nx.from_scipy_sparse_array(nx.to_scipy_sparse_array(dg()), create_using=nx.DiGraph))


# ---- clustering, assortativity, structure ----
def test_clustering_weighted_directed():
    G, D = wg(14, 0.45, 9), dg()
    k(nx.clustering(G, weight="weight"), nx.clustering(D), nx.clustering(D, weight="weight"), nx.clustering(G, nodes=3))


def test_triangles_transitivity_average():
    G = wg(14, 0.45, 9)
    G.add_edge(0, 0)
    k(nx.triangles(G), nx.transitivity(G), nx.average_clustering(G, count_zeros=False), nx.average_clustering(G, nodes=[0, 1, 2], weight="weight"))
    k(sorted(sorted(t) for t in nx.all_triangles(kar(), nbunch=[0, 33])))


def test_square_clustering_and_generalized_degree():
    G = nx.complete_bipartite_graph(3, 4)
    G.add_edges_from([(0, 1), (3, 4)])
    k(nx.square_clustering(G), nx.square_clustering(kar(), nodes=[0, 33]), nx.generalized_degree(kar(), nodes=[0, 1, 33]))


def test_degree_assortativity_directed_weighted():
    D = dg()
    for x, y in itertools.product(["in", "out"], repeat=2):
        k(nx.degree_assortativity_coefficient(D, x=x, y=y, weight="weight"))
    k(nx.degree_pearson_correlation_coefficient(kar(), weight="weight"))


def test_attribute_numeric_assortativity():
    G = kar()
    for n in G:
        G.nodes[n]["size"] = n % 5
    k(nx.attribute_assortativity_coefficient(G, "club"), nx.numeric_assortativity_coefficient(G, "size"), nx.attribute_assortativity_coefficient(G, "size", nodes=list(range(20))))
    k(nx.attribute_mixing_matrix(G, "size", normalized=False, mapping={i: i for i in range(5)}))


def test_mixing_and_neighbor_degree():
    D = dg()
    k(nx.degree_mixing_matrix(D, x="in", y="out"), nx.degree_mixing_dict(kar(), normalized=True))
    k(nx.average_neighbor_degree(D, source="in", target="in", weight="weight"), nx.average_neighbor_degree(D, source="in+out", target="in+out"))
    k(nx.average_degree_connectivity(D, source="in", target="out"), nx.average_degree_connectivity(wg(), weight="weight"), nx.node_degree_xy(mg()))


def test_structural_holes():
    G, D = wg(), dg()
    k(nx.constraint(G, weight="weight"), nx.effective_size(G), nx.effective_size(G, weight="weight"), nx.constraint(D), nx.effective_size(D, weight="weight"), nx.local_constraint(G, 0, next(iter(G[0]))))


def test_link_prediction_scores():
    G = kar()
    pairs = [(0, 33), (5, 16), (1, 1), (24, 25)]
    for f in [nx.resource_allocation_index, nx.jaccard_coefficient, nx.adamic_adar_index, nx.preferential_attachment]:
        k([p for *_, p in f(G, [(0, 33), (5, 16), (24, 25)])])
    k([p for *_, p in nx.common_neighbor_centrality(G, pairs[:2], alpha=0.3)], [p for *_, p in nx.common_neighbor_centrality(G, pairs[:2], alpha=1)])


def test_link_prediction_community():
    G = kar()
    for n in G:
        G.nodes[n]["community"] = int(n > 16)
    pairs = [(0, 1), (5, 16), (24, 25), (0, 33)]
    for f in [nx.cn_soundarajan_hopcroft, nx.ra_index_soundarajan_hopcroft, nx.within_inter_cluster]:
        k([p for *_, p in f(G, pairs)])


def test_cores():
    G = kar()
    k(nx.core_number(G), nx.core_number(dg()), nx.k_core(G), nx.k_shell(G, 2), nx.k_crust(G, 2), nx.k_corona(G, 1), nx.k_truss(G, 4), nx.onion_layers(G))


def test_rich_club_s_metric_smallworld():
    G = kar()
    k(nx.rich_club_coefficient(G, normalized=False), nx.rich_club_coefficient(G, Q=2, seed=3), nx.s_metric(G))
    k(nx.sigma(G, niter=1, nrand=2, seed=1), nx.omega(G, niter=1, nrand=2, seed=1))


def test_reciprocity_density_non_randomness():
    D = dg()
    D.add_edges_from([(1, 0), (0, 1)])
    k(nx.reciprocity(D), nx.reciprocity(D, nodes=[0, 1, 2]), nx.overall_reciprocity(D), nx.density(D), nx.density(mg()))
    k(nx.non_randomness(kar(), k=2, weight=None), nx.flow_hierarchy(D), nx.flow_hierarchy(D, weight="weight"))


def test_basic_functions():
    D = dg()
    k(nx.degree_histogram(D), nx.number_of_selfloops(mg()), nx.is_negatively_weighted(dag()), nx.path_weight(mg(), [0, 1, 2, 3], "weight"), nx.is_path(D, [0, 1, 2]), sorted(nx.non_neighbors(D, 0)), sorted(nx.common_neighbors(kar(), 0, 33)))


def test_chordal_and_treewidth():
    G = nx.Graph([(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (3, 4), (4, 5), (5, 3)])
    k(nx.is_chordal(G), sorted(sorted(c) for c in nx.chordal_graph_cliques(G)), nx.chordal_graph_treewidth(G))
    H, alpha = nx.complete_to_chordal_graph(nx.cycle_graph(7))
    k(H, alpha)
    for f in [apx.treewidth_min_degree, apx.treewidth_min_fill_in]:
        width, T = f(kar())
        k(width, T.number_of_nodes())


def test_distance_regular():
    G = nx.icosahedral_graph()
    b, c = nx.intersection_array(G)
    k(b, c, nx.global_parameters(b, c), nx.is_distance_regular(kar()), nx.is_strongly_regular(nx.petersen_graph()))


def test_d_separation_dominators_dominating_set():
    D = dag()
    nodes = sorted(D)
    k([nx.is_d_separator(D, {nodes[0]}, {nodes[-1]}, set(nodes[1:i])) for i in range(1, 6)])
    k(nx.immediate_dominators(dg(), 0), nx.dominance_frontiers(dg(), 0), sorted(nx.dominating_set(kar(), start_with=0)), nx.is_dominating_set(kar(), [0, 33]))


# ---- communities and cuts ----
def test_modularity_resolution_directed():
    G = kar()
    part = [set(range(17)), set(range(17, 34))]
    k(cm.modularity(G, part), cm.modularity(G, part, weight=None, resolution=2.5), cm.modularity(dg(), [set(range(6)), set(range(6, 12))]))
    k(cm.partition_quality(G, part))


def test_overlapping_modularity_and_cpm():
    G = kar()
    cover = [set(range(18)), set(range(15, 34))]
    k(cm.overlapping_modularity(G, cover), cm.overlapping_modularity(wg(12, 0.4, 5), [set(range(7)), set(range(5, 12))], weight=None, resolution=0.7))
    part = [set(range(17)), set(range(17, 34))]
    k(cm.constant_potts_model(G, part, resolution=0.2), cm.constant_potts_model(dg(), [set(range(6)), set(range(6, 12))], weight="weight", resolution=0.5))


def test_louvain_options():
    G = kar()
    k(parts(cm.louvain_communities(G, seed=1)), parts(cm.louvain_communities(G, weight=None, resolution=2, seed=4)), parts(cm.louvain_communities(dg(), seed=2)))
    k([parts(p) for p in cm.louvain_partitions(nx.ring_of_cliques(12, 4), seed=3)])


def test_leiden():
    k(parts(cm.leiden_communities(kar(), seed=1)), parts(cm.leiden_communities(dg(), seed=2, resolution=1.5)))
    k([parts(p) for p in cm.leiden_partitions(nx.ring_of_cliques(10, 4), seed=3)])


def test_leiden_cpm_metric():
    k(parts(cm.leiden_communities(kar(), seed=5, metric="cpm", resolution=0.1)), parts(cm.leiden_communities(dg(), seed=5, metric="cpm", resolution=0.3, weight=None)))


def test_greedy_modularity():
    G = kar()
    k(parts(cm.greedy_modularity_communities(G, weight="weight")), parts(cm.greedy_modularity_communities(G, resolution=0.5, cutoff=4, best_n=5)), parts(cm.greedy_modularity_communities(dg())))
    k(parts(cm.naive_greedy_modularity_communities(wg())))


def test_label_propagation():
    k(parts(cm.label_propagation_communities(kar())), parts(cm.asyn_lpa_communities(wg(), weight="weight", seed=2)), parts(cm.fast_label_propagation_communities(dg(), weight="weight", seed=3)))


def test_fluid_girvan_kclique():
    k(parts(cm.asyn_fluidc(kar(), 3, seed=2)))
    k([parts(p) for p in itertools.islice(cm.girvan_newman(kar()), 3)])
    k(parts(cm.k_clique_communities(kar(), 3)))


def test_bipartitions():
    G = kar()
    k(parts(cm.kernighan_lin_bisection(G, seed=1)), parts(cm.kernighan_lin_bisection(G, weight=None, max_iter=2, seed=4, partition=(set(range(10)), set(range(10, 34))))))
    k(parts(cm.spectral_modularity_bipartition(G)), parts(cm.greedy_node_swap_bipartition(G, init_split=(set(range(17)), set(range(17, 34))))))


def test_edge_betweenness_partition_lukes():
    k(parts(cm.edge_betweenness_partition(kar(), 4)), parts(cm.edge_current_flow_betweenness_partition(kar(), 3, weight="weight")))
    T = nx.random_labeled_tree(15, seed=2)
    nx.set_edge_attributes(T, {e: (e[0] + e[1]) % 5 + 1 for e in T.edges}, "weight")
    k(parts(nx.community.lukes_partitioning(T, 4, edge_weight="weight")))


def test_cut_measures():
    G, D = wg(), dg()
    S, T = {0, 1, 2, 3}, {4, 5, 6}
    for f in [nx.cut_size, nx.normalized_cut_size, nx.edge_expansion, nx.mixing_expansion, nx.conductance]:
        k(f(G, S, T, weight="weight"), f(G, S), f(D, S, T, weight="weight"))
    k(nx.volume(D, S, weight="weight"), nx.node_expansion(G, S), nx.boundary_expansion(G, S))


# ---- paths and traversal ----
def test_dijkstra_family_cutoff_target():
    G = wg(16, 0.25, 11)
    k(nx.single_source_dijkstra(G, 0, cutoff=9), nx.multi_source_dijkstra_path_length(G, [0, 7]), nx.bidirectional_dijkstra(kar(), 0, 26), nx.dijkstra_path_length(kar(), 16, 26))


def test_weight_function_hides_edges():
    D = dg()
    k(nx.single_source_dijkstra_path_length(D, 0, weight=lambda u, v, d: None if d["weight"] > 7 else d["weight"]))


def test_bellman_ford_negative_weights():
    D = dag()
    s = min(D)
    pred, dist = nx.bellman_ford_predecessor_and_distance(D, s, heuristic=True)
    k(pred, dist, nx.single_source_bellman_ford(D, s), nx.goldberg_radzik(D, s))


def test_negative_cycle():
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, 1), (1, 2, -3), (2, 0, 1), (2, 3, 2)])
    k(nx.negative_edge_cycle(G), nx.find_negative_cycle(G, 0))


def test_johnson_floyd():
    D = dag()
    k(nx.johnson(D), nx.floyd_warshall_numpy(D), nx.floyd_warshall_numpy(mg(), nodelist=[3, 2, 1, 0]))
    pred, dist = nx.floyd_warshall_predecessor_and_distance(wg(10, 0.4, 2))
    k({a: dict(v) for a, v in pred.items()}, {a: dict(v) for a, v in dist.items()})


def test_floyd_warshall_tree_variant():
    D = dag()
    pred, dist = nx.floyd_warshall_predecessor_and_distance(D)
    k({a: dict(v) for a, v in dist.items()}, nx.reconstruct_path(min(D), max(n for n in nx.descendants(D, min(D))), pred))


def test_astar_heuristic():
    G = nx.grid_2d_graph(6, 7)
    G = nx.convert_node_labels_to_integers(G, ordering="sorted")
    h = lambda a, b: abs(a // 7 - b // 7) + abs(a % 7 - b % 7)
    k(nx.astar_path(G, 0, 41, heuristic=h), nx.astar_path_length(G, 0, 41, heuristic=h, cutoff=100), nx.astar_path(wg(), 0, 9))


def test_shortest_path_generic():
    G = wg(16, 0.25, 11)
    k(nx.shortest_path(G, target=3, weight="weight"), nx.shortest_path_length(G, source=3, method="bellman-ford", weight="weight"), nx.average_shortest_path_length(kar(), weight="weight", method="floyd-warshall"))
    k(sorted(nx.all_shortest_paths(nx.hypercube_graph(3), (0, 0, 0), (1, 1, 1))))


def test_all_pairs_and_single_source_all_paths():
    G = nx.cycle_graph(6)
    G.add_edge(0, 3)
    k(dict(nx.all_pairs_all_shortest_paths(G)), dict(nx.single_source_all_shortest_paths(G, 1)))


def test_unweighted_bfs():
    D = dg()
    k(nx.single_source_shortest_path_length(D, 0, cutoff=2), nx.single_target_shortest_path_length(D, 3), nx.bidirectional_shortest_path(D, 0, 5), nx.predecessor(D, 0, return_seen=True))


def test_simple_paths():
    G = wg(9, 0.4, 4)
    k(sorted(nx.all_simple_paths(G, 0, {5, 6}, cutoff=4)), list(itertools.islice(nx.shortest_simple_paths(G, 0, 8, weight="weight"), 5)))
    k(sorted(nx.all_simple_edge_paths(mg(), 0, 3)), nx.is_simple_path(G, [0, 1, 0]))


def test_k_shortest_directed_unweighted():
    D = dg()
    k([len(p) for p in itertools.islice(nx.shortest_simple_paths(D, 0, 5), 6)])


def test_traversals():
    D = dg()
    k(list(nx.dfs_edges(D, 0, depth_limit=3)), list(nx.dfs_postorder_nodes(D)), nx.dfs_predecessors(D, 0), list(nx.bfs_layers(D, [0, 1])), list(nx.bfs_labeled_edges(D, 0)))
    k(list(nx.edge_bfs(D, 0, orientation="reverse")), list(nx.edge_dfs(mg(), 0)), list(nx.bfs_beam_edges(kar(), 0, lambda n: kar().degree(n), width=2)))


def test_cycles():
    D = dg()
    D.add_edges_from([(1, 0), (2, 2)])
    k(sorted(nx.simple_cycles(D, length_bound=4)), sorted(sorted(c) for c in nx.simple_cycles(kar(), length_bound=3)))
    k(sorted(sorted(c) for c in nx.chordless_cycles(wg(), length_bound=6)), nx.girth(kar()), nx.girth(nx.path_graph(4)))


def test_cycle_basis_and_minimum():
    G = wg(10, 0.4, 2)
    k(sorted(sorted(c) for c in nx.cycle_basis(G)), sorted(len(c) for c in nx.minimum_cycle_basis(G, weight="weight")), nx.find_cycle(dg(), orientation="original"))
    k(sorted(sum(G[c[i - 1]][c[i]]["weight"] for i in range(len(c))) for c in nx.minimum_cycle_basis(G, weight="weight")))


def test_recursive_simple_cycles():
    k(sorted(nx.recursive_simple_cycles(nx.complete_graph(4, nx.DiGraph))))


def test_dag_functions():
    D = dag()
    k(nx.dag_longest_path(D), nx.dag_longest_path_length(D), list(nx.lexicographical_topological_sort(D, key=lambda n: -n)), list(nx.topological_generations(D)), nx.transitive_reduction(D))
    k(nx.transitive_closure(D, reflexive=True), sorted(map(sorted, nx.antichains(nx.path_graph(4, nx.DiGraph)))), nx.is_aperiodic(nx.DiGraph([(0, 1), (1, 2), (2, 0), (2, 3), (3, 0)])))


def test_dag_branching_and_closure_cyclic():
    D = nx.DiGraph([(0, 1), (1, 2), (2, 0), (2, 3)])
    k(nx.transitive_closure(D, reflexive=None), nx.transitive_closure(D, reflexive=False), nx.dag_to_branching(nx.DiGraph([(0, 1), (0, 2), (1, 3), (2, 3)])).number_of_nodes())
    k(nx.transitive_closure_dag(dag()), sorted(nx.ancestors(dag(), 8)), sorted(nx.dag.v_structures(dag())), sorted(nx.dag.colliders(dag())))


def test_lowest_common_ancestor():
    D = dag()
    k(sorted(nx.all_pairs_lowest_common_ancestor(D, pairs=[(5, 8), (3, 9), (7, 7)])), nx.lowest_common_ancestor(D, 8, 9, default=-1))


def test_similarity_edit_distance():
    G, H = nx.cycle_graph(5), nx.wheel_graph(5)
    k(nx.graph_edit_distance(G, H), nx.graph_edit_distance(G, H, roots=(0, 0)), nx.graph_edit_distance(G, H, edge_del_cost=lambda a: 3, node_ins_cost=lambda a: 2))
    k(list(nx.optimize_graph_edit_distance(nx.path_graph(4), nx.star_graph(4))), nx.optimal_edit_paths(nx.path_graph(3), nx.path_graph(4))[1])


def test_simrank():
    D = dg()
    k(nx.simrank_similarity(D, source=0), nx.simrank_similarity(D, source=0, target=3, importance_factor=0.6), nx.simrank_similarity(nx.path_graph(5)))


def test_panther_and_random_paths():
    G = wg(12, 0.4, 3)
    k(nx.panther_similarity(G, 0, k=4, seed=2), nx.panther_vector_similarity(G, 0, k=3, D=4, seed=2))
    k(list(nx.generate_random_paths(G, 5, path_length=4, seed=5)), list(nx.generate_random_paths(G, 3, path_length=3, weight=None, source=2, seed=5)))


# ---- flow, connectivity, matching, trees ----
def test_max_flow_algorithms():
    from networkx.algorithms import flow

    D = wg(14, 0.3, 12, directed=True)
    for f in [flow.edmonds_karp, flow.shortest_augmenting_path, flow.preflow_push, flow.dinitz, flow.boykov_kolmogorov]:
        k(nx.maximum_flow_value(D, 0, 13, flow_func=f), nx.minimum_cut(D, 0, 13, flow_func=f)[0])
    k(nx.maximum_flow(D, 0, 13)[0])


def test_min_cost_flow():
    D = nx.DiGraph()
    D.add_node(0, demand=-6)
    D.add_node(3, demand=6)
    D.add_weighted_edges_from([(0, 1, 2), (0, 2, 5), (1, 3, 4), (2, 3, 1), (1, 2, -1)])
    nx.set_edge_attributes(D, 5, "capacity")
    k(nx.min_cost_flow_cost(D), nx.network_simplex(D)[0], nx.capacity_scaling(D)[0], nx.cost_of_flow(D, nx.min_cost_flow(D)))
    k(nx.cost_of_flow(D, nx.max_flow_min_cost(D, 0, 3)))


def test_gomory_hu():
    G = wg(10, 0.4, 6)
    T = nx.gomory_hu_tree(G)
    k(sorted(d["weight"] for *_, d in T.edges(data=True)))


def test_connectivity_and_cuts():
    G, D = kar(), dg()
    k(nx.node_connectivity(G), nx.edge_connectivity(G), nx.node_connectivity(G, 0, 33), nx.edge_connectivity(D, 0, 5), nx.average_node_connectivity(nx.petersen_graph()), nx.all_pairs_node_connectivity(G, nbunch=[0, 1, 33]))
    k(len(nx.minimum_node_cut(G)), len(nx.minimum_edge_cut(G)), nx.stoer_wagner(wg(16, 0.35, 8))[0])


def test_disjoint_paths_and_k_components():
    G = kar()
    k(sorted(len(p) for p in nx.node_disjoint_paths(G, 0, 33)), len(list(nx.edge_disjoint_paths(G, 0, 33, cutoff=3))))
    k({a: sorted(map(sorted, v)) for a, v in nx.k_components(G).items()}, sorted(map(sorted, nx.k_edge_components(G, 3))), sorted(map(sorted, nx.k_edge_subgraphs(G, 2))), sorted(map(sorted, nx.all_node_cuts(nx.grid_graph([3, 3])))))


def test_edge_augmentation():
    G = two_parts()
    k(len(list(nx.k_edge_augmentation(G, 1))), len(list(nx.k_edge_augmentation(G, 2))), nx.is_k_edge_connected(kar(), 1))
    k(list(nx.k_edge_augmentation(nx.path_graph(5), 2, avail=[(0, 4, 10), (0, 2, 2), (2, 4, 3), (1, 3, 1)])))


def test_components():
    G, D = two_parts(), dg()
    k(sorted(map(sorted, nx.connected_components(G))), sorted(map(sorted, nx.strongly_connected_components(D))), sorted(map(sorted, nx.weakly_connected_components(D))), sorted(map(sorted, nx.attracting_components(D))))
    k(sorted(map(sorted, nx.biconnected_components(kar()))), sorted(nx.articulation_points(kar())), sorted(sorted(e) for e in nx.bridges(kar())), nx.condensation(D).number_of_edges(), nx.is_semiconnected(D))


def test_matching():
    G = wg()
    norm = lambda m: sorted(sorted(e) for e in m)
    k(norm(nx.max_weight_matching(G)), norm(nx.max_weight_matching(G, maxcardinality=True)), norm(nx.min_weight_matching(G)), norm(nx.maximal_matching(G)))
    k(norm(nx.min_edge_cover(kar())), nx.is_perfect_matching(nx.path_graph(4), {(0, 1), (2, 3)}))


def test_spanning_trees():
    G = wg(16, 0.35, 8)
    for algorithm in ["kruskal", "prim", "boruvka"]:
        k(nx.minimum_spanning_tree(G, algorithm=algorithm).size("weight"), nx.maximum_spanning_tree(G, algorithm=algorithm).size("weight"))
    k(nx.number_of_spanning_trees(G), nx.number_of_spanning_trees(G, weight="weight"), nx.number_of_spanning_trees(dg(), root=0))


def test_spanning_tree_iterator_partition():
    G = wg(7, 0.6, 2)
    k([T.size("weight") for T in itertools.islice(nx.SpanningTreeIterator(G), 6)], [T.size("weight") for T in itertools.islice(nx.SpanningTreeIterator(G, minimum=False), 4)])
    k(nx.random_spanning_tree(G, weight="weight", seed=3), nx.partition_spanning_tree(G))


def test_branchings():
    D = wg(9, 0.5, 4, directed=True)
    k(nx.maximum_branching(D).size("weight"), nx.minimum_branching(D).size("weight"), nx.maximum_spanning_arborescence(D).size("weight"), nx.minimum_spanning_arborescence(D).size("weight"))
    k(nx.minimum_spanning_arborescence(D, preserve_attrs=True))


def test_tree_coding():
    T = nx.random_labeled_tree(12, seed=9)
    seq = nx.to_prufer_sequence(T)
    k(seq, nx.from_prufer_sequence(seq))
    R = nx.random_labeled_rooted_tree(9, seed=1)
    nested = nx.to_nested_tuple(nx.Graph(R.edges), R.graph["root"], canonical_form=True)
    k(nx.from_nested_tuple(nested, sensible_relabeling=True))


def test_clique_functions():
    G = kar()
    k(sorted(map(sorted, nx.find_cliques(G))), sorted(map(sorted, nx.find_cliques(G, nodes=[0, 1]))), [len(c) for c in nx.enumerate_all_cliques(G)][-10:])
    k(nx.node_clique_number(G), nx.number_of_cliques(G), nx.max_weight_clique(G, weight=None)[1])
    for n in G:
        G.nodes[n]["w"] = n % 7 + 1
    k(nx.max_weight_clique(G, weight="w"), nx.make_max_clique_graph(nx.barbell_graph(4, 1)))


def test_coloring_strategies():
    G = kar()
    for s in ["largest_first", "smallest_last", "independent_set", "connected_sequential_bfs", "connected_sequential_dfs", "saturation_largest_first"]:
        k(nx.greedy_color(G, strategy=s))
    k(nx.greedy_color(G, strategy="largest_first", interchange=True), nx.equitable_color(G, 18))


def test_euler():
    G = nx.complete_graph(5)
    k(list(nx.eulerian_circuit(G, source=2)), list(nx.eulerian_path(nx.path_graph(5, nx.DiGraph))), nx.eulerize(nx.path_graph(5)).number_of_edges(), nx.has_eulerian_path(mg()), nx.is_semieulerian(nx.path_graph(4)))


def test_hamiltonian_tournament():
    T = nx.tournament.random_tournament(9, seed=4)
    k(nx.tournament.hamiltonian_path(T), nx.tournament.score_sequence(T), nx.tournament.is_strongly_connected(T), nx.tournament.is_reachable(T, 0, 5))


def test_triads():
    D = dg()
    D.add_edges_from([(1, 0), (5, 2)])
    k(nx.triadic_census(D), nx.triadic_census(D, nodelist=[0, 1]), {a: len(b) for a, b in nx.triads_by_type(D).items()})


def test_planarity():
    G = nx.grid_graph([3, 4])
    G = nx.convert_node_labels_to_integers(G)
    ok, emb = nx.check_planarity(G)
    k(ok, emb.get_data(), nx.combinatorial_embedding_to_pos(emb))
    ok, cert = nx.check_planarity(nx.complete_graph(6), counterexample=True)
    k(ok, cert)


def test_isomorphism_vf2():
    G, H = nx.cycle_graph(4), nx.wheel_graph(6)
    k(sorted(sorted(m.items()) for m in GraphMatcher(H, G).subgraph_isomorphisms_iter()), sum(1 for _ in GraphMatcher(H, G).subgraph_monomorphisms_iter()))
    k(DiGraphMatcher(dg(), dg()).is_isomorphic(), nx.vf2pp_isomorphism(kar(), nx.relabel_nodes(kar(), {n: (n * 7) % 34 for n in range(34)}), node_label="club") is not None)


def test_isomorphism_ismags_and_hashes():
    k(sorted(sorted(m.items()) for m in ISMAGS(nx.complete_graph(5), nx.complete_graph(3)).find_isomorphisms(symmetry=True)))
    k(sorted(sorted(m.items()) for m in ISMAGS(nx.path_graph(3), nx.cycle_graph(4)).largest_common_subgraph()))
    k(nx.could_be_isomorphic(kar(), kar()), nx.faster_could_be_isomorphic(nx.path_graph(4), nx.star_graph(3)))
    k(nx.weisfeiler_lehman_graph_hash(kar(), node_attr="club", iterations=2), nx.weisfeiler_lehman_subgraph_hashes(nx.path_graph(4), iterations=2, include_initial_labels=True))


def test_approximation_values():
    G = kar()
    k(apx.average_clustering(G, trials=200, seed=1), apx.large_clique_size(G), len(apx.max_clique(G)), sorted(apx.maximum_independent_set(G)), sorted(apx.min_weighted_dominating_set(G)), sorted(apx.min_weighted_vertex_cover(G)))
    k(apx.node_connectivity(G, 0, 33), apx.local_node_connectivity(G, 1, 2), apx.diameter(dg().subgraph(max(nx.strongly_connected_components(dg()), key=len)), seed=2), apx.diameter(G, seed=1))


def test_approximation_tsp_steiner_density():
    G = nx.complete_graph(9)
    for u, v in G.edges:
        G[u][v]["weight"] = int(10 * math.hypot(u % 3 - v % 3, u // 3 - v // 3)) + 1
    tsp = apx.traveling_salesman_problem
    length = lambda c: sum(G[a][b]["weight"] for a, b in zip(c, c[1:]))
    k(length(tsp(G)), length(apx.greedy_tsp(G, source=0)), length(apx.simulated_annealing_tsp(G, "greedy", seed=1)), length(apx.threshold_accepting_tsp(G, "greedy", seed=1)))
    for method in ["kou", "mehlhorn"]:
        k(apx.steiner_tree(wg(16, 0.35, 8), [0, 5, 9, 13], method=method).size("weight"))
    for method in ["greedy++", "fista"]:
        d, S = apx.densest_subgraph(kar(), iterations=20, method=method)
        k(d, sorted(S))


def test_approximation_partition_ramsey_maxcut():
    k(apx.one_exchange(wg(), weight="weight", seed=3)[0], apx.randomized_partitioning(wg(), seed=3, weight="weight")[0], apx.ramsey_R2(kar()))
    k(sorted(sorted(e) for e in apx.min_edge_dominating_set(kar())), apx.clique_removal(kar()))


# ---- bipartite ----
def bip():
    return nx.bipartite.random_graph(6, 8, 0.45, seed=7)


def test_bipartite_matching_and_cover():
    B = bip()
    top = range(6)
    m = bipartite.hopcroft_karp_matching(B, top_nodes=top)
    k(len(m), len(bipartite.eppstein_matching(B, top_nodes=top)), len(bipartite.to_vertex_cover(B, m, top_nodes=top)))
    for u, v in B.edges:
        B[u][v]["weight"] = (u * 5 + v * 3) % 11
    w = bipartite.minimum_weight_full_matching(B, top_nodes=top)
    k(sum(B[u][w[u]]["weight"] for u in top))


def test_bipartite_measures():
    B = bip()
    for mode in ["dot", "min", "max"]:
        k(bipartite.clustering(B, mode=mode))
    k(bipartite.average_clustering(B, nodes=range(6)), bipartite.latapy_clustering(B, nodes=[0, 1]), bipartite.robins_alexander_clustering(B), bipartite.density(B, range(6)), bipartite.degrees(B, range(6), weight=None), bipartite.color(B))
    k(bipartite.node_redundancy(nx.complete_bipartite_graph(3, 4)), bipartite.spectral_bipartivity(kar()), bipartite.spectral_bipartivity(B, nodes=[0, 1]))


def test_bipartite_centrality():
    B = bip()
    k(bipartite.degree_centrality(B, range(6)), bipartite.betweenness_centrality(B, range(6)), bipartite.closeness_centrality(B, range(6)), bipartite.closeness_centrality(B, range(6), normalized=False))
    k(bipartite.birank(B, range(6)), bipartite.birank(B, range(6), alpha=0.6, beta=1.0, top_personalization={0: 2, 1: 1}))


def test_bipartite_projections():
    B = bip()
    top = list(range(6))
    for f in [bipartite.projected_graph, bipartite.weighted_projected_graph, bipartite.collaboration_weighted_projected_graph, bipartite.overlap_weighted_projected_graph, bipartite.generic_weighted_projected_graph]:
        k(f(B, top))
    k(bipartite.weighted_projected_graph(B, top, ratio=True), bipartite.overlap_weighted_projected_graph(B, top, jaccard=False))


def test_bipartite_matrix_edgelist_generators():
    B = bip()
    A = bipartite.biadjacency_matrix(B, list(range(6)))
    k(A, bipartite.from_biadjacency_matrix(A))
    k(bipartite.configuration_model([3, 2, 1], [2, 2, 2], seed=1), bipartite.havel_hakimi_graph([3, 3, 2], [2, 2, 2, 2]), bipartite.reverse_havel_hakimi_graph([3, 3, 2], [2, 2, 2, 2]), bipartite.alternating_havel_hakimi_graph([3, 3, 2], [2, 2, 2, 2]))
    k(bipartite.preferential_attachment_graph([3, 2, 3], 0.4, seed=2), bipartite.gnmk_random_graph(4, 5, 9, seed=3), bipartite.maximal_extendability(nx.complete_bipartite_graph(3, 3)))


# ---- generators, operators, conversion ----
def test_random_graph_generators():
    k(nx.fast_gnp_random_graph(20, 0.15, seed=1, directed=True), nx.gnm_random_graph(12, 20, seed=2), nx.newman_watts_strogatz_graph(12, 4, 0.3, seed=3), nx.connected_watts_strogatz_graph(14, 4, 0.5, seed=4))
    k(nx.barabasi_albert_graph(15, 3, seed=5), nx.dual_barabasi_albert_graph(15, 3, 1, 0.4, seed=5), nx.extended_barabasi_albert_graph(15, 2, 0.2, 0.2, seed=5), nx.powerlaw_cluster_graph(15, 2, 0.7, seed=6), nx.random_regular_graph(3, 10, seed=7), nx.random_lobster_graph(10, 0.6, 0.4, seed=8), nx.random_shell_graph([(8, 12, 0.7), (10, 14, 0.5)], seed=9))


def test_degree_sequence_generators():
    seq = [3, 3, 2, 2, 2, 1, 1]
    k(nx.configuration_model(seq, seed=1), nx.havel_hakimi_graph(seq), nx.expected_degree_graph(seq, seed=2, selfloops=False), nx.degree_sequence_tree([3, 2, 2, 1, 1, 1]), nx.random_degree_sequence_graph(seq, seed=3))
    k(nx.directed_havel_hakimi_graph([1, 2, 0, 1], [1, 1, 2, 0]), nx.directed_configuration_model([1, 2, 0, 1], [1, 1, 2, 0], seed=4), nx.is_graphical(seq, method="hh"), nx.is_digraphical([1, 0], [0, 1]), nx.is_multigraphical([4, 2, 2]), nx.is_pseudographical([3, 3]))


def test_joint_degree_and_duplication():
    G = kar()
    jd = nx.degree_mixing_dict(G)
    joint = {a: dict(d) for a, d in jd.items()}
    k(nx.is_valid_joint_degree(joint), nx.joint_degree_graph(joint, seed=1))
    k(nx.duplication_divergence_graph(20, 0.4, seed=2), nx.partial_duplication_graph(15, 4, 0.5, 0.3, seed=3))


def test_community_generators():
    k(nx.stochastic_block_model([4, 5, 3], [[0.8, 0.1, 0], [0.1, 0.7, 0.2], [0, 0.2, 0.9]], seed=1), nx.planted_partition_graph(3, 5, 0.8, 0.1, seed=2, directed=True))
    k(nx.random_partition_graph([3, 6], 0.7, 0.2, seed=3), nx.gaussian_random_partition_graph(25, 6, 3, 0.6, 0.1, seed=4), nx.relaxed_caveman_graph(3, 5, 0.3, seed=5), nx.windmill_graph(3, 4))
    G = nx.LFR_benchmark_graph(250, 3, 1.5, 0.1, average_degree=5, min_community=20, seed=10)
    k(G.number_of_edges(), parts({frozenset(G.nodes[v]["community"]) for v in G}))


def test_geometric_generators():
    for G in [nx.random_geometric_graph(15, 0.35, seed=1, p=1), nx.soft_random_geometric_graph(15, 0.4, seed=2), nx.waxman_graph(15, 0.6, 0.2, seed=3), nx.thresholded_random_geometric_graph(15, 0.4, 0.5, seed=4), nx.geographical_threshold_graph(15, 20, seed=5), nx.navigable_small_world_graph(4, seed=6)]:
        k(nx.number_of_edges(G), [d for _, d in G.degree()])
    H = nx.empty_graph(12)
    nx.set_node_attributes(H, {i: (i % 4, i // 4) for i in H}, "xy")
    k(sorted(nx.geometric_edges(H, 1.5, pos_name="xy")), sorted(nx.geometric_edges(H, 1, p=float("inf"), pos_name="xy")))


def test_directed_random_and_internet():
    k(nx.scale_free_graph(30, seed=1), nx.gn_graph(15, seed=2), nx.gnr_graph(15, 0.4, seed=3), nx.gnc_graph(12, seed=4), nx.random_k_out_graph(10, 2, 1.5, seed=5, self_loops=False), nx.generators.directed.random_uniform_k_out_graph(10, 3, seed=6, with_replacement=False))
    G = nx.random_internet_as_graph(60, seed=7)
    k(G.number_of_edges(), [d for _, d in G.degree()])


def test_classic_and_lattice_generators():
    for G in [nx.turan_graph(9, 4), nx.kneser_graph(5, 2), nx.lollipop_graph(4, 3), nx.tadpole_graph(5, 2), nx.circulant_graph(9, [1, 3]), nx.full_rary_tree(3, 11), nx.binomial_tree(4), nx.dorogovtsev_goltsev_mendes_graph(3)]:
        k(G.number_of_nodes(), sorted(sorted(e) for e in G.edges))
    for G in [nx.triangular_lattice_graph(3, 4, periodic=False), nx.hexagonal_lattice_graph(3, 4, periodic=True), nx.grid_2d_graph(3, 4, periodic=True)]:
        k(sorted(d for _, d in G.degree()), G.number_of_edges())


def test_small_social_expander_graphs():
    for G in [nx.LCF_graph(14, [5, -5], 7), nx.chvatal_graph(), nx.margulis_gabber_galil_graph(4), nx.chordal_cycle_graph(11), nx.paley_graph(13), nx.mycielski_graph(4), nx.sudoku_graph(2), nx.interval_graph([(1, 3), (2, 4), (5, 7), (3, 6)])]:
        k(G.number_of_nodes(), G.number_of_edges(), sorted(d for _, d in G.degree()))
    k(nx.davis_southern_women_graph().number_of_edges(), nx.les_miserables_graph().size("weight"), nx.is_regular_expander(nx.petersen_graph()))


def test_line_cograph_intersection_time_series():
    G = nx.Graph([(0, 1), (1, 2), (2, 0), (2, 3)])
    L = nx.line_graph(G)
    k(sorted(sorted(map(sorted, e)) for e in L.edges), nx.inverse_line_graph(L).number_of_edges(), nx.mycielskian(G), nx.ego_graph(kar(), 0, radius=1, center=False), nx.stochastic_graph(dg()))
    k(nx.visibility_graph([4, 2, 5, 1, 3, 6, 2]), nx.random_cograph(3, seed=1).number_of_edges())


def test_operators():
    A, B = nx.path_graph(3), nx.cycle_graph(4)
    for f in [nx.cartesian_product, nx.tensor_product, nx.strong_product, nx.lexicographic_product, nx.rooted_product]:
        G = f(A, B, 0) if f is nx.rooted_product else f(A, B)
        k(G)
    k(nx.corona_product(A, B).number_of_edges(), nx.modular_product(A, B), nx.power(B, 2), nx.complement(A), nx.compose(A, B), nx.symmetric_difference(wg(6, 0.5, 1), wg(6, 0.5, 2)), nx.full_join(A, B, rename=("a", "b")).number_of_edges())


def test_contraction_quotient():
    G = wg(8, 0.6, 2)
    k(nx.contracted_nodes(G, 0, 1, self_loops=False), nx.contracted_edge(G, next(iter(G.edges))))
    Q = nx.quotient_graph(G, [{0, 1, 2}, {3, 4}, {5, 6, 7}], relabel=True, weight="weight")
    k([(d["nnodes"], d["nedges"], d["density"]) for _, d in Q.nodes(data=True)], sorted((u, v, d["weight"]) for u, v, d in Q.edges(data=True)))


def test_swaps_and_sparsifiers():
    G = kar()
    k(nx.double_edge_swap(G.copy(), nswap=5, max_tries=200, seed=1), nx.connected_double_edge_swap(G.copy(), nswap=5, seed=2))
    H = nx.spanner(wg(16, 0.6, 8), 3, weight="weight", seed=3)
    k(H, nx.spectral_graph_forge(G, 0.3, seed=4))


def test_summarization():
    G = kar()
    S = nx.snap_aggregation(G, node_attributes=("club",))
    k(S.number_of_nodes(), S.number_of_edges())
    H, C = nx.dedensify(G, threshold=4)
    k(H.number_of_edges(), len(C))


def test_graph_measures_misc():
    G = kar()
    k(nx.moral_graph(dag()), nx.is_regular(G), nx.k_factor(nx.complete_graph(6), 3).number_of_edges(), sorted(nx.isolates(two_parts())), threshold.is_threshold_graph(nx.star_graph(4)), nx.is_at_free(G))
    k(nx.lattice_reference(wg(10, 0.5, 1), niter=1, seed=2).number_of_edges(), nx.random_reference(wg(10, 0.5, 1), niter=1, seed=2))


# ---- layouts ----
def test_layout_circular_shell_spiral():
    G = nx.path_graph(9)
    k(nx.circular_layout(G, scale=2, center=(1, 1)), nx.shell_layout(G, nlist=[[0], [1, 2, 3], [4, 5, 6, 7, 8]], rotate=0.3), nx.spiral_layout(G), nx.spiral_layout(G, equidistant=True), nx.circular_layout(G, dim=3))


def test_layout_spring():
    G = wg()
    k(nx.spring_layout(G, seed=1), nx.spring_layout(G, seed=1, weight="weight", fixed=[0, 1], pos={0: (0, 0), 1: (1, 1)}, k=0.5, iterations=20), nx.spring_layout(G, seed=2, method="energy", gravity=0.5, dim=3))


def test_layout_kamada_spectral_planar():
    G = kar()
    k(nx.kamada_kawai_layout(G), nx.spectral_layout(G), nx.spectral_layout(dg()), nx.planar_layout(nx.grid_graph([3, 3])))


def test_layout_forceatlas_and_others():
    G = wg()
    k(nx.forceatlas2_layout(G, seed=1, max_iter=20), nx.forceatlas2_layout(G, seed=1, max_iter=10, linlog=True, strong_gravity=True, distributed_action=True, weight="weight"))
    k(nx.bipartite_layout(bip(), range(6), align="horizontal"), nx.multipartite_layout(nx.complete_multipartite_graph(2, 3, 2)), nx.bfs_layout(G, 0), nx.arf_layout(G, seed=3, max_iter=50), nx.random_layout(G, seed=4, dim=3))


# ---- conversion and text formats ----
def test_read_write_roundtrips():
    G = wg(8, 0.5, 2)
    k(nx.parse_edgelist(nx.generate_edgelist(G), nodetype=int), nx.parse_adjlist(nx.generate_adjlist(G), nodetype=int), nx.parse_gml("\n".join(nx.generate_gml(G)), destringizer=int))
    k(nx.parse_graphml("\n".join(nx.generate_graphml(mg())), node_type=int), nx.node_link_graph(nx.node_link_data(mg(), edges="edges"), edges="edges"), nx.from_graph6_bytes(nx.to_graph6_bytes(G, header=False).strip()), nx.from_sparse6_bytes(nx.to_sparse6_bytes(mg(), header=False).strip()))


def test_graph_views_and_report():
    G = mg()
    k(G.degree(weight="weight"), G.size("weight"), G.to_directed().in_degree(), G.number_of_edges(0, 1), nx.subgraph_view(G, filter_node=lambda n: n != 2), nx.reverse_view(dg()).out_degree(weight="weight"), nx.restricted_view(G, [3], [(0, 1, 0)]))
    k(nx.relabel_nodes(G, {0: 1}), nx.convert_node_labels_to_integers(G, ordering="decreasing degree"), nx.to_dict_of_lists(G))


def test_threshold_graph_functions():
    t = threshold
    seq = "diidiid"
    G = t.threshold_graph(seq)
    k(G, t.find_threshold_graph(kar()).number_of_nodes(), t.betweenness_sequence(seq), t.shortest_path_length(seq, 1), t.degree_sequence(seq), t.density(seq), t.triangles(seq), t.cluster_sequence(seq))
    k(t.eigenvalues(seq), t.uncompact(t.make_compact(seq)), t.random_threshold_sequence(12, 0.4, seed=3))


def test_nonisomorphic_trees_and_counts():
    k([sorted(d for _, d in T.degree()) for T in nx.nonisomorphic_trees(7)], nx.number_of_nonisomorphic_trees(12))


def test_tree_isomorphism_and_recognition():
    T = nx.random_labeled_tree(10, seed=3)
    U = nx.relabel_nodes(T, {n: (n + 3) % 10 for n in T})
    k(len(nx.isomorphism.tree_isomorphism(T, U)), nx.is_tree(T), nx.is_forest(dg()), nx.is_arborescence(dag()), nx.is_branching(nx.path_graph(4, nx.DiGraph)))


def test_broadcasting_and_dag_counts():
    k(nx.tree_broadcast_time(nx.balanced_tree(2, 3)), nx.tree_broadcast_time(nx.star_graph(6), node=2), nx.number_of_walks(dg(), 3), list(nx.all_topological_sorts(nx.DiGraph([(0, 1), (0, 2), (3, 2)]))))


def test_all_pairs_bellman_ford_and_dijkstra():
    D = dag()
    k(dict(nx.all_pairs_bellman_ford_path_length(D)), dict(nx.all_pairs_dijkstra_path_length(wg(), cutoff=8)))


def test_communicability():
    G = wg(8, 0.6, 2)
    k(nx.communicability(G), nx.communicability_exp(G))


def test_asteroidal_triple_and_induced_nodes():
    k(nx.find_asteroidal_triple(nx.cycle_graph(7)), nx.find_induced_nodes(nx.complete_to_chordal_graph(nx.cycle_graph(6))[0], 0, 3))


def test_boundaries_and_isolates():
    D = dg()
    k(sorted(nx.edge_boundary(D, [0, 1], data="weight")), sorted(nx.node_boundary(D, [0, 1], [2, 3, 4, 5])), nx.number_of_isolates(two_parts()), sorted(map(sorted, nx.equivalence_classes(range(9), lambda a, b: a % 3 == b % 3))))


def test_operators_on_lists_of_graphs():
    A, B = nx.path_graph(3), nx.cycle_graph(4)
    k(nx.compose_all([A, B]), nx.union_all([A, B], rename=("a", "b")).number_of_edges(), nx.disjoint_union_all([A, B]), nx.intersection_all([A, B]), nx.difference(B, nx.path_graph(4)))
