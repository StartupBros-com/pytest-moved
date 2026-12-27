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



# Shared makers. Imports sit inside helpers or at top; every input is built from fixed numbers.
import io

import pandas as pd

import skbio
from skbio import DNA, RNA, DistanceMatrix, Protein, Sequence, TabularMSA, TreeNode
from skbio import alignment as aln
from skbio import diversity as div
from skbio.diversity import alpha as A
from skbio.sequence import distance as sd
from skbio.stats import composition as comp
from skbio.stats import distance as dist
from skbio.stats import ordination as ordi

COUNTS = [5, 0, 1, 1, 2, 2, 8, 13, 1, 30, 0, 4, 11]
IDS = ["s%d" % i for i in range(12)]
GROUPS = ["a"] * 4 + ["b"] * 5 + ["c"] * 3
NEWICK = "(((O1:0.5,O2:0.3):0.2,O3:1.1):0.4,((O4:0.2,O5:0.7):0.6,(O6:0.25,O7:0.1):0.0):0.3)root;"
TAXA = ["O%d" % i for i in range(1, 8)]


def rng(n=1):
    return np.random.default_rng(n)


def tree(text=NEWICK):
    return TreeNode.read([text])


def table(n=12, m=7, seed=3, lam=6):
    return rng(seed).poisson(lam, (n, m)) + (np.arange(m) == 0)


def comps(n=6, m=5, seed=4):
    return rng(seed).gamma(2.0, 1.0, (n, m)) + 0.01


def dm(n=12, seed=5, dim=3, ids=None):
    pts = rng(seed).normal(size=(n, dim))
    pts[n // 2 :] += 0.8
    d = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1))
    return DistanceMatrix(d, ids or ["s%d" % i for i in range(n)])


def nonmetric(n=8, seed=9):
    d = rng(seed).uniform(0.1, 5, (n, n))
    d = (d + d.T) / 2
    np.fill_diagonal(d, 0)
    return DistanceMatrix(d, ["s%d" % i for i in range(n)])


def keep_ord(res):
    keep(res.eigvals)
    for name in ("samples", "features", "biplot_scores", "sample_constraints", "proportion_explained"):
        value = getattr(res, name)
        if value is not None:
            keep(np.asarray(value, dtype=float))


def keep_stat(res):
    keep([res["sample size"], res["number of groups"], res["test statistic"], res["p-value"], res["number of permutations"]])


def keep_tree(t):
    keep(t.count())
    keep(t.count(tips=True))
    keep([0.0 if n.length is None else n.length for n in t.postorder()])
    tips = sorted(n.name for n in t.tips())
    keep(t.cophenet(endpoints=tips).data)


# ---- alpha diversity

def _all_alpha(counts, names):
    for name in names:
        keep(getattr(A, name)(counts))


RICH = ["sobs", "observed_features", "singles", "doubles", "osd", "margalef", "menhinick", "robbins", "goods_coverage", "esty_ci"]
EVEN = ["berger_parker_d", "brillouin_d", "dominance", "simpson", "simpson_d", "simpson_e", "inv_simpson", "enspie",
        "mcintosh_d", "mcintosh_e", "heip_e", "pielou_e", "shannon", "hill", "renyi", "tsallis", "strong", "fisher_alpha", "gini_index"]


def test_alpha_richness_ordinary():
    _all_alpha(COUNTS, RICH)


def test_alpha_evenness_ordinary():
    _all_alpha(COUNTS, EVEN)


def test_alpha_metrics_all_zero_counts():
    _all_alpha([0, 0, 0], RICH)
    _all_alpha([0, 0, 0], [n for n in EVEN if n != "gini_index"])


def test_alpha_metrics_single_taxon():
    _all_alpha([1], RICH)
    _all_alpha([1], EVEN)
    _all_alpha([0, 17], EVEN)


def test_alpha_all_singletons():
    _all_alpha([1] * 9, RICH + EVEN)


def test_alpha_float_proportions():
    _all_alpha([0.1, 0.2, 0.3, 0.4], ["dominance", "shannon", "simpson_e", "hill", "renyi", "tsallis", "gini_index", "berger_parker_d", "sobs"])


def test_alpha_huge_counts():
    _all_alpha([10**9, 3 * 10**9, 7, 1], ["dominance", "shannon", "mcintosh_d", "mcintosh_e", "brillouin_d", "fisher_alpha", "esty_ci"])


def test_dominance_family_finite():
    for f in (A.dominance, A.simpson, A.simpson_d, A.inv_simpson, A.enspie):
        keep(f(COUNTS, finite=True))
    keep(A.dominance([1, 1, 1], finite=True))


def test_shannon_base_and_exp():
    keep(A.shannon(COUNTS, base=2))
    keep(A.shannon(COUNTS, base=10))
    keep(A.shannon(COUNTS, exp=True))
    keep(A.pielou_e(COUNTS, base=2))


def test_hill_orders():
    for q in (0, 0.5, 1, 2, 3.5, np.inf, -1):
        keep(A.hill(COUNTS, order=q))


def test_renyi_orders_and_base():
    for q in (0, 0.5, 1, 2, np.inf):
        keep(A.renyi(COUNTS, order=q))
        keep(A.renyi(COUNTS, order=q, base=2))


def test_tsallis_orders():
    for q in (0, 0.5, 1, 2, 3, np.inf):
        keep(A.tsallis(COUNTS, order=q))


def test_ace_thresholds():
    for t in (2, 5, 10, 40):
        keep(A.ace([3, 1, 2, 2, 8, 13, 1, 30, 4, 11, 5], rare_threshold=t))


def test_ace_no_rare_and_low_gamma():
    keep(A.ace([20, 30, 40]))
    keep(A.ace([2, 2, 2, 2, 1]))


def test_chao1_variants():
    for c in (COUNTS, [1, 1, 1, 5], [2, 2, 3], [4, 5, 6], [1, 1, 2, 2, 2]):
        keep(A.chao1(c))
        keep(A.chao1(c, bias_corrected=False))


def test_chao1_ci_all_branches():
    keep(A.chao1_ci(COUNTS))
    keep(A.chao1_ci(COUNTS, bias_corrected=False))
    keep(A.chao1_ci(COUNTS, zscore=2.576))
    keep(A.chao1_ci([1, 1, 1, 5, 9]))
    keep(A.chao1_ci([1, 1, 1, 5, 9], bias_corrected=False))
    keep(A.chao1_ci([4, 5, 6, 2]))
    keep(A.chao1_ci([1, 7, 9]))


def test_kempton_taylor_q_quantiles():
    c = np.arange(1, 24) ** 2
    keep(A.kempton_taylor_q(c))
    keep(A.kempton_taylor_q(c, lower_quantile=0.1, upper_quantile=0.9))
    keep(A.kempton_taylor_q(COUNTS))


def test_michaelis_menten_fit():
    keep(A.michaelis_menten_fit([5, 1, 1, 2, 8, 3]))
    keep(A.michaelis_menten_fit([22]))
    keep(A.michaelis_menten_fit([5, 1, 1, 2, 8, 3], num_repeats=3, params_guess=(10, 4)))


def test_gini_trapezoids():
    keep(A.gini_index(COUNTS, method="trapezoids"))
    keep(A.gini_index([0.5, 2.5, 7.0], method="trapezoids"))
    keep(A.gini_index([4, 4, 4, 4]))


def test_lladser_pe():
    c = rng(2).integers(0, 6, 60)
    keep(A.lladser_pe(c, seed=1))
    keep(A.lladser_pe(c, r=3, seed=2))
    keep(A.lladser_pe([3, 1], seed=1))


def test_lladser_ci_types_alpha_f_short_sample():
    c = rng(2).integers(0, 6, 80)
    for kind in ("ULCL", "ULCU", "U", "L"):
        keep(A.lladser_ci(c, r=10, ci_type=kind, seed=3))
    c = rng(2).integers(0, 6, 80)
    keep(A.lladser_ci(c, r=4, alpha=0.95, seed=1))
    keep(A.lladser_ci(c, r=6, alpha=0.99, seed=1))
    keep(A.lladser_ci(c, r=14, f=3, seed=1))
    keep(A.lladser_ci([2, 1], r=10, seed=1))


def test_faith_pd():
    keep(A.faith_pd([1, 0, 0, 4, 2, 0, 0], TAXA, tree()))
    keep(A.faith_pd([0, 0, 0, 0, 0, 0, 0], TAXA, tree()))
    keep(A.faith_pd([3, 2], ["O6", "O7"], tree()))


def test_phydiv_rooted_unrooted_weighted():
    for c in ([1, 0, 0, 4, 2, 0, 0], [0, 0, 0, 4, 2, 0, 0], [0] * 7):
        for rooted in (None, True, False):
            for weight in (False, True, 0.25):
                keep(A.phydiv(c, TAXA, tree(), rooted=rooted, weight=weight))


def test_phydiv_on_unrooted_tree():
    t = tree("((O1:1,O2:2):3,O3:4,O4:5);")
    for weight in (False, True, 0.5):
        keep(A.phydiv([2, 0, 5, 1], TAXA[:4], t, weight=weight))


# ---- diversity drivers

def test_alpha_diversity_several_metrics():
    t = table(5)
    for m in ("sobs", "shannon", "chao1", "osd", A.simpson):
        keep(np.array(list(div.alpha_diversity(m, t, ids=IDS[:5]))))


def test_alpha_diversity_phylogenetic():
    t = table(5, lam=1)
    keep(div.alpha_diversity("faith_pd", t, taxa=TAXA, tree=tree()))
    keep(div.alpha_diversity("phydiv", t, taxa=TAXA, tree=tree()))
    keep(div.alpha_diversity("phydiv", t, taxa=TAXA, tree=tree(), weight=True, rooted=False))


def test_alpha_diversity_dataframe_input_with_kwargs():
    df = pd.DataFrame(table(4), columns=TAXA, index=["w", "x", "y", "z"])
    keep(div.alpha_diversity("hill", df, order=1))
    keep(div.alpha_diversity("faith_pd", df, tree=tree()))


def test_beta_diversity_scipy_metrics():
    t = table(5, lam=2)
    for m in ("braycurtis", "jaccard", "euclidean", "manhattan", "canberra", "cosine", "correlation", "jensenshannon"):
        keep(div.beta_diversity(m, t).data)
    t = table(5, lam=1)
    for m in ("dice", "matching", "rogerstanimoto", "russellrao", "sokalsneath", "yule", "hamming"):
        keep(div.beta_diversity(m, t).data)


def test_beta_diversity_mahalanobis_minkowski():
    t = table(12, 4)
    keep(div.beta_diversity("mahalanobis", t).data)
    keep(div.beta_diversity("minkowski", t, p=3).data)
    keep(div.beta_diversity("seuclidean", t).data)


def test_beta_diversity_unifrac():
    t = table(5, lam=1)
    keep(div.beta_diversity("unweighted_unifrac", t, taxa=TAXA, tree=tree()).data)
    keep(div.beta_diversity("weighted_unifrac", t, taxa=TAXA, tree=tree()).data)
    keep(div.beta_diversity("weighted_unifrac", t, taxa=TAXA, tree=tree(), normalized=True).data)


def test_beta_diversity_unifrac_empty_samples():
    t = [[0] * 7, [0] * 7, [1, 0, 2, 0, 0, 0, 3]]
    keep(div.beta_diversity("unweighted_unifrac", t, taxa=TAXA, tree=tree()).data)
    keep(div.beta_diversity("weighted_unifrac", t, taxa=TAXA, tree=tree()).data)
    keep(div.beta_diversity("weighted_unifrac", t, taxa=TAXA, tree=tree(), normalized=True).data)


def test_beta_diversity_callable_metric():
    t = table(5)
    keep(div.beta_diversity(lambda u, v: np.abs(u - v).max(), t).data)


def test_partial_and_block_beta_diversity():
    t = table(7, lam=2)
    ids = IDS[:7]
    keep(div.partial_beta_diversity("unweighted_unifrac", t, ids, [("s0", "s3"), ("s5", "s1")], taxa=TAXA, tree=tree()).data)
    keep(div.block_beta_diversity("unweighted_unifrac", t, ids, k=3, taxa=TAXA, tree=tree()).data)
    keep(div.block_beta_diversity("weighted_unifrac", t, ids, k=2, taxa=TAXA, tree=tree()).data)


def test_unifrac_pair_functions():
    from skbio.diversity.beta import unweighted_unifrac, weighted_unifrac

    u, v = [1, 0, 3, 0, 2, 0, 0], [0, 2, 3, 4, 0, 0, 1]
    keep(unweighted_unifrac(u, v, TAXA, tree()))
    keep(weighted_unifrac(u, v, TAXA, tree()))
    keep(weighted_unifrac(u, v, TAXA, tree(), normalized=True))
    keep(unweighted_unifrac([0] * 7, v, TAXA, tree()))
    keep(weighted_unifrac([0] * 7, v, TAXA, tree(), normalized=True))


def test_vectorize_counts_and_tree():
    by_node, index, lengths = div.vectorize_counts_and_tree(table(3), TAXA, tree())
    keep(by_node)
    keep(lengths)
    keep(index["id"])


# ---- distance matrices and statistics

def test_distance_matrix_condensed_and_access():
    d = dm(6)
    keep(d.condensed_form())
    keep(d.redundant_form())
    keep(d["s2"])
    keep(d["s1", "s4"])
    keep(list(d.shape) + [d.size, d.index("s3")])


def test_distance_matrix_filter_within_permute_transpose():
    d = dm(6)
    keep(d.filter(["s4", "s0", "s2"]).data)
    keep(d.filter(["s1", "zz", "s5"], strict=False).data)
    keep(d.within(["s0", "s1", "s2"]))
    keep(d.between(["s0", "s1"], ["s3", "s4"]))
    keep(d.to_series())
    d = dm(6)
    keep(d.permute(seed=2).data)
    keep(d.permute(condensed=True, seed=2))
    keep(d.transpose().data)
    keep(d.to_data_frame())


def test_distance_matrix_from_iterable_and_read():
    d = DistanceMatrix.from_iterable([1.0, 4.0, 9.5], metric=lambda a, b: abs(a - b), keys=["a", "b", "c"])
    keep(d.data)
    text = "\ta\tb\tc\na\t0\t1.5\t2\nb\t1.5\t0\t3e-3\nc\t2\t3e-3\t0\n"
    keep(DistanceMatrix.read([line + "\n" for line in text.splitlines()]).data)


def test_symmetric_pairwise_randdm():
    s = dist.SymmetricMatrix([1.0, 2.0, 3.0], ids=["a", "b", "c"], diagonal=[4.0, 5.0, 6.0])
    keep(s.redundant_form())
    keep(s.condensed_form())
    keep(s.diagonal)
    keep(s["a", "a"])
    keep(s.within(["a", "c"]))
    p = dist.PairwiseMatrix([[1.0, 2.0], [3.0, 4.0]])
    keep(p.T.data)
    keep(dist.randdm(4, random_fn=rng(1).random).data)


def test_anosim():
    keep_stat(dist.anosim(dm(), GROUPS, permutations=99, seed=1))
    keep_stat(dist.anosim(dm(), GROUPS, permutations=0))


def test_anosim_tied_distances_dataframe():
    d = DistanceMatrix(np.round(dm().data), IDS)
    md = pd.DataFrame({"g": GROUPS[::-1]}, index=IDS[::-1])
    keep_stat(dist.anosim(d, md, column="g", permutations=99, seed=2))


def test_permanova():
    keep_stat(dist.permanova(dm(), GROUPS, permutations=99, seed=1))
    keep_stat(dist.permanova(dm(), GROUPS, permutations=0))


def test_permanova_condensed_and_odd_size():
    full = dm(9)
    d = DistanceMatrix(full.condensed_form(), full.ids, condensed=True)
    keep_stat(dist.permanova(d, list("aaaabbbbb"), permutations=49, seed=3))
    keep_stat(dist.permanova(full, list("aaaabbbbb"), permutations=49, seed=3))


def test_permdisp_median_and_centroid():
    keep_stat(dist.permdisp(dm(), GROUPS, permutations=99, seed=1))
    keep_stat(dist.permdisp(dm(), GROUPS, test="centroid", permutations=99, seed=1))


def test_permdisp_few_dimensions_and_ordination_input():
    keep_stat(dist.permdisp(dm(), GROUPS, dimensions=2, permutations=49, seed=1))
    keep_stat(dist.permdisp(ordi.pcoa(dm(), dimensions=3), GROUPS, permutations=49, seed=1))
    keep_stat(dist.permdisp(nonmetric(), list("aaaabbbb"), dimensions=8, permutations=19, seed=1, warn_neg_eigval=False))


def test_mantel_pearson_alternatives_and_arrays():
    for alt in ("two-sided", "greater", "less"):
        keep(dist.mantel(dm(), dm(seed=8), permutations=99, alternative=alt, seed=4))
    keep(dist.mantel(dm(5).data, dm(5, seed=8).data, permutations=0))


def test_mantel_spearman_and_kendall():
    keep(dist.mantel(dm(), dm(seed=8), method="spearman", permutations=99, seed=4))
    keep(dist.mantel(dm(8), dm(8, seed=8), method="kendalltau", permutations=29, seed=4))



def test_mantel_constant_matrix():
    c = DistanceMatrix(1 - np.eye(5), IDS[:5])
    for method in ("pearson", "spearman"):
        r = dist.mantel(c, dm(5), method=method, permutations=9, seed=1)
        keep(np.nan_to_num(np.asarray(r, dtype=float), nan=-99))


def test_mantel_non_strict_and_lookup():
    x = dm(8)
    y = dm(7, seed=8, ids=["s%d" % i for i in (7, 6, 5, 3, 2, 1, 9)])
    keep(dist.mantel(x, y, strict=False, permutations=49, seed=1))
    z = dm(8, seed=8, ids=["t%d" % i for i in range(8)])
    look = {**{"s%d" % i: "k%d" % i for i in range(8)}, **{"t%d" % i: "k%d" % i for i in range(8)}}
    keep(dist.mantel(x, z, lookup=look, permutations=49, seed=1))


def test_pwmantel():
    keep(dist.pwmantel([dm(8), dm(8, seed=8), dm(8, seed=11)], labels=["x", "y", "z"], permutations=49, seed=1))
    keep(dist.pwmantel([dm(8), dm(8, seed=8)], method="spearman", alternative="less", permutations=0))


def test_bioenv():
    md = pd.DataFrame(rng(6).normal(size=(12, 3)), index=IDS, columns=["p", "q", "r"])
    md["p"] += np.arange(12)
    keep(dist.bioenv(dm(), md))
    res = dist.bioenv(dm(), md.iloc[::-1], columns=["r", "q"])
    keep(res)


# ---- ordination

def test_pcoa_euclidean():
    keep_ord(ordi.pcoa(dm(8)))


def test_pcoa_integer_and_fractional_dimensions():
    keep_ord(ordi.pcoa(dm(8), dimensions=2))
    keep_ord(ordi.pcoa(dm(12, dim=6), dimensions=0.8))


def test_pcoa_negative_eigenvalues():
    keep_ord(ordi.pcoa(nonmetric()))
    keep_ord(ordi.pcoa(nonmetric(), dimensions=3))


def test_pcoa_fsvd():
    keep_ord(ordi.pcoa(dm(12), method="fsvd", dimensions=3, seed=1))
    keep_ord(ordi.pcoa(nonmetric(), method="fsvd", dimensions=4, seed=1, warn_neg_eigval=False))


def test_pcoa_biplot():
    o = ordi.pcoa(dm(8), dimensions=3)
    y = pd.DataFrame(rng(2).normal(size=(8, 4)), index=IDS[:8][::-1])
    keep(ordi.pcoa_biplot(o, y).features)


def test_pca_eigh_and_svd_shapes():
    x = rng(1).normal(size=(8, 4)) * [1, 3, 0.5, 2]
    keep_ord(ordi.pca(x))
    keep_ord(ordi.pca(x, method="svd", dimensions=2))
    keep_ord(ordi.pca(x[:4], dimensions=2))
    x = rng(1).normal(size=(4, 7))
    keep_ord(ordi.pca(x, method="svd", dimensions=3))
    keep_ord(ordi.pca(x, dimensions=3))


def test_pca_iterative():
    # ARPACK starts from its own random vector: signs and last digits differ from run to run.
    x = rng(1).normal(size=(10, 6)) * [1, 3, 0.5, 2, 5, 1]
    for res in (ordi.pca(x[:6], iterative=True, dimensions=2), ordi.pca(x, method="svd", iterative=True, dimensions=2)):
        keep(np.round(np.asarray(res.eigvals), 8))
        keep(np.round(np.abs(np.asarray(res.samples)), 6))
        keep(np.round(np.abs(np.asarray(res.features)), 6))
        keep(np.round(np.asarray(res.proportion_explained), 8))


def test_ca_scalings():
    x = table(7, 5)
    keep_ord(ordi.ca(x))
    keep_ord(ordi.ca(x, scaling=2))


def test_cca_scalings():
    y = table(9, 5)
    x = rng(8).normal(size=(9, 2))
    keep_ord(ordi.cca(y, x))
    keep_ord(ordi.cca(y, x, scaling=2))


def test_rda_scalings_and_scale_y():
    y = rng(7).normal(size=(9, 4)) * [1, 5, 2, 0.1]
    x = rng(8).normal(size=(9, 2))
    keep_ord(ordi.rda(y, x))
    keep_ord(ordi.rda(y, x, scaling=2, scale_Y=True))


def test_rda_collinear_constraints():
    y = rng(7).normal(size=(8, 3))
    x = rng(8).normal(size=(8, 1))
    keep_ord(ordi.rda(y, np.hstack([x, 2 * x])))


def test_ordination_utils_and_centering():
    a = rng(1).normal(size=(6, 3)) * [1, 4, 0]
    w = np.arange(1, 7)
    keep(ordi.scale(a))
    keep(ordi.scale(a, weights=w, ddof=1))
    keep(ordi.scale(a, with_std=False))
    for part in ordi.mean_and_std(a, axis=0, weights=w, ddof=1):
        keep(part)
    keep(ordi.corr(a[:, :2]))
    keep(ordi.corr(a[:, :2], rng(2).normal(size=(6, 2))))
    keep(ordi.svd_rank((6, 3), np.array([3.0, 1e-3, 1e-18])))
    d = dm(5).data
    e = ordi.e_matrix(d)
    keep(e)
    keep(ordi.f_matrix(e))
    keep(ordi.center_distance_matrix(d.copy()))


def test_ordination_results_rename_and_str():
    o = ordi.pcoa(dm(5), dimensions=2)
    o.rename({"s0": "z"}, strict=False)
    keep(len(str(o)))


def _mm():
    x = table(10, 4, seed=1, lam=3)
    y = table(10, 5, seed=2, lam=8)
    return x, y


def test_mmvec_lbfgs():
    x, y = _mm()
    r = ordi.mmvec(x, y, dimensions=2, max_iter=30, seed=1)
    keep(r.ranks)
    keep(r.probs)
    keep(r.score(x, y))


def test_mmvec_adam_batch_norm_variants():
    x, y = _mm()
    for bn in ("unbiased", "legacy"):
        r = ordi.mmvec(x, y, dimensions=2, optimizer="adam", max_iter=5, batch_size=7, learning_rate=0.1, batch_norm=bn, seed=1)
        keep(r.ranks)
        keep(r.convergence)


def test_mmvec_estimator_priors_predict():
    x, y = _mm()
    m = ordi.MMvec(n_components=3, max_iter=25, x_prior_mean=0.5, x_prior_scale=0.3, y_prior_scale=2.0, seed=2).fit(x, y)
    keep(m.predict(x[:3]))
    keep(m.ranks_)


def test_random_multimodal():
    from skbio.stats.ordination._mmvec import random_multimodal

    out = random_multimodal(n_features_x=4, n_features_y=5, n_samples=6, n_components=2, seed=3)
    for part in out:
        keep(part)


# ---- composition

def test_closure_and_centralize():
    keep(comp.closure([2, 2, 6]))
    keep(comp.closure(comps()))
    keep(comp.closure(comps(), axis=0))
    keep(comp.closure(comps(12, 2).reshape(2, 3, 4), axis=1))
    keep(comp.centralize(comps()))


def test_multi_replace():
    m = [[0.2, 0.4, 0.4, 0], [0, 0.5, 0.5, 0]]
    keep(comp.multi_replace(m))
    keep(comp.multi_replace(m, delta=0.01))
    keep(comp.multi_replace([3, 0, 7]))


def test_perturb_power_inner():
    x, y = comps(3, 4), comps(3, 4, seed=9)
    keep(comp.perturb(x, y))
    keep(comp.perturb(x, y[0]))
    keep(comp.perturb_inv(x, y))
    x, y = comps(3, 4), comps(2, 4, seed=9)
    keep(comp.power(x, 0.3))
    keep(comp.power(x[0], -2))
    keep(comp.inner(x, y))
    keep(comp.inner(x[0], y[0]))


def test_clr_and_inverse():
    x = comps()
    keep(comp.clr(x))
    keep(comp.clr(x, axis=0))
    keep(comp.clr_inv(comp.clr(x)))
    keep(comp.clr_inv([1.0, 2.0, 3.0]))
    keep(comp.clr_inv([1000.0, 0.0, -1000.0]))


def test_rclr_with_zeros_and_nans():
    m = [[1.0, 0.0, 4.0], [2.0, np.nan, 8.0]]
    keep(np.nan_to_num(comp.rclr(m), nan=-99))
    keep(np.nan_to_num(comp.rclr(m, axis=0), nan=-99))


def test_ilr_default_basis_and_inverse():
    x = comps()
    y = comp.ilr(x)
    keep(y)
    keep(comp.ilr_inv(y))
    keep(comp.ilr(x[0]))
    keep(comp.ilr(x.T, axis=0))


def test_ilr_with_sbp_basis():
    sbp = np.array([[1, 1, -1, -1], [1, -1, 0, 0], [0, 0, 1, -1]])
    basis = comp.sbp_basis(sbp)
    keep(basis)
    y = comp.ilr(comps(3, 4), basis=basis)
    keep(y)
    keep(comp.ilr_inv(y, basis=basis))


def test_alr_and_inverse_reference_choices():
    x = comps()
    for ref in (0, 2, -1):
        y = comp.alr(x, ref_idx=ref)
        keep(y)
        keep(comp.alr_inv(y, ref_idx=ref))
    keep(comp.alr(x, ref_idx=1, axis=0))



def test_vlr_and_robust():
    x, y = comps(1, 6)[0], comps(1, 6, seed=9)[0]
    keep(comp.vlr(x, y))
    keep(comp.vlr(x, y, ddof=0))
    x2 = x.copy()
    x2[2] = 0
    keep(comp.vlr(x2, y, robust=True))


def test_pairwise_vlr():
    x = comps(7, 4)
    keep(comp.pairwise_vlr(x, ids=list("abcd")).data)
    keep(comp.pairwise_vlr(x, ddof=0, validate=False).data)


def test_tree_basis():
    basis, names = comp.tree_basis(TreeNode.read(["((a,b)x,((c,d)y,e)z)r;"]))
    keep(basis.toarray())
    keep(len(names))


def _da():
    t = table(12, 6, seed=21, lam=9) + 1
    t[6:, 0] *= 8
    t[6:, 3] = t[6:, 3] // 4 + 1
    return pd.DataFrame(t, index=IDS, columns=["f%d" % i for i in range(6)])


TWO = pd.Series(["a"] * 6 + ["b"] * 6, index=IDS)
THREE = pd.Series(["a", "b", "c"] * 4, index=IDS)


def test_ancom_two_groups():
    res, pct = comp.ancom(_da(), TWO)
    keep(res)
    keep(pct)


def test_ancom_options():
    res, pct = comp.ancom(_da(), TWO, alpha=0.2, tau=0.1, theta=0.9, p_adjust="bh", sig_test="mannwhitneyu", percentiles=[10, 50])
    keep(res)
    keep(pct)
    res, pct = comp.ancom(_da(), THREE, p_adjust=None, sig_test="kruskal", percentiles=[])
    keep(res)


def test_dirmult_ttest():
    keep(comp.dirmult_ttest(_da(), TWO, draws=16, seed=1))
    keep(comp.dirmult_ttest(_da(), THREE, treatment="c", reference="a", draws=8, p_adjust="bh", pseudocount=1.0, seed=2))
    keep(comp.dirmult_ttest(_da(), THREE, treatment="b", draws=8, p_adjust=None, seed=2))


def test_dirmult_lme():
    md = pd.DataFrame({"time": [0, 1, 2] * 4, "subject": np.repeat(list("pqrs"), 3)}, index=IDS)
    res = comp.dirmult_lme(_da().iloc[:, :3], md, formula="time", grouping="subject", draws=2, seed=1)
    keep(res.drop(columns="Signif"))


def test_ancombc_two_groups():
    md = pd.DataFrame({"g": TWO}, index=IDS)
    keep(comp.ancombc(_da(), md, "g"))


def test_ancombc_global_and_continuous():
    md = pd.DataFrame({"g": THREE, "age": np.arange(12.0) ** 1.3}, index=IDS)
    res, glob = comp.ancombc(_da(), md, "g + age", grouping="g", p_adjust="bh", alpha=0.1)
    keep(res.drop(columns="Signif"))
    keep(glob.drop(columns="Signif"))


def test_struc_zero():
    t = _da()
    t.iloc[:6, 1] = 0
    t.iloc[6:11, 2] = 0
    md = pd.DataFrame({"g": TWO}, index=IDS)
    keep(comp.struc_zero(t, md, "g"))
    keep(comp.struc_zero(t, md, "g", neg_lb=True))


# ---- subsampling, power, gradient, cospeciation

def test_subsample_counts():
    keep(skbio.stats.subsample_counts(COUNTS, 20, seed=1))
    keep(skbio.stats.subsample_counts(COUNTS, 200, replace=True, seed=1))
    keep(skbio.stats.subsample_counts([2.7, 3.2, 4.9], 5, seed=1))
    keep(skbio.stats.subsample_counts([4, 0, 1], 0, seed=1))
    keep(skbio.stats.subsample_counts([9], 4, seed=1))


def test_isubsample_bins_and_minimum():
    items = list(range(40))
    out = list(skbio.stats.isubsample(items, 4, minimum=3, buf_size=7, bin_f=lambda x: x % 13 // 3, seed=2))
    keep(sorted(out))
    keep([v for _, v in skbio.stats.isubsample(items, 5, seed=2)])


def _pw(samples):
    from scipy.stats import ttest_ind

    return float(ttest_ind(*samples).pvalue)


def test_subsample_power_ind_and_matched():
    from skbio.stats.power import subsample_power

    s = [rng(1).normal(0, 1, 40), rng(2).normal(1, 1, 60)]
    for mode, ratio in (("ind", None), ("matched", None), ("ind", [1, 1.5])):
        args = [s[0], s[1][:40]] if mode == "matched" else s
        for part in subsample_power(_pw, args, draw_mode=mode, ratio=ratio, max_counts=30, counts_interval=10, num_iter=20, num_runs=2, seed=1):
            keep(part)


def _meta():
    return pd.DataFrame(
        {"grp": ["x", "y"] * 20, "sex": np.repeat(["f", "m"], 20), "age": np.tile(np.repeat([1, 2], 2), 10), "v": rng(3).normal(size=40)},
        index=["p%02d" % i for i in range(40)],
    )


def test_subsample_paired_power():
    from skbio.stats.power import subsample_paired_power

    md = _meta()

    def test(ids):
        return _pw([md.loc[i, "v"] for i in ids])

    for part in subsample_paired_power(test, md, "grp", ["sex", "age"], counts_interval=5, max_counts=20, num_iter=10, num_runs=2, seed=1):
        keep(part)


def test_paired_subsamples_and_confidence_bound():
    from skbio.stats.power import confidence_bound, paired_subsamples

    ids = paired_subsamples(_meta(), "grp", ["sex", "age"], seed=4)
    keep([[int(i[1:]) for i in g] for g in ids])
    v = rng(1).normal(size=(4, 5))
    v[1, 2] = np.nan
    keep(confidence_bound(v[0]))
    keep(confidence_bound(v))
    keep(confidence_bound(v, axis=0, alpha=0.1))
    keep(confidence_bound(v, axis=1, df=7))


def _gradient(cls, weighted=False, **kw):
    ids = IDS
    coords = pd.DataFrame(rng(12).normal(size=(12, 4)), index=ids)
    md = pd.DataFrame(
        {"subj": ["m"] * 5 + ["n"] * 4 + ["o"] * 2 + ["p"], "day": [str(d) for d in (1, 2, 4, 7, 11, 3, 2, 1, 9, 5, 6, 1)]},
        index=ids,
    )
    prop = np.array([0.5, 0.25, 0.15, 0.1])
    res = cls(coords, prop, md, trajectory_categories=["subj"], sort_category="day", weighted=weighted, **kw).get_trajectories()
    for c in res.categories:
        if c.probability is not None:
            keep(c.probability)
        for g in c.groups or []:
            keep(g.trajectory)
            keep(g.mean)
            for k in sorted(g.info):
                keep(g.info[k])


def test_gradient_average():
    from skbio.stats.gradient import AverageGradientANOVA

    _gradient(AverageGradientANOVA)


def test_gradient_trajectory_weighted():
    from skbio.stats.gradient import TrajectoryGradientANOVA

    _gradient(TrajectoryGradientANOVA, weighted=True, axes=0)


def test_gradient_first_difference():
    from skbio.stats.gradient import FirstDifferenceGradientANOVA

    _gradient(FirstDifferenceGradientANOVA)


def test_gradient_window_difference():
    from skbio.stats.gradient import WindowDifferenceGradientANOVA

    _gradient(WindowDifferenceGradientANOVA, window_size=2)
    _gradient(WindowDifferenceGradientANOVA, window_size=6, axes=2)


def test_hommola_cospeciation():
    from skbio.stats.evolve import hommola_cospeciation

    links = np.array([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 1, 1, 0], [0, 0, 0, 0, 1]])
    for part in hommola_cospeciation(dm(5), dm(4, seed=8), links, permutations=49, seed=1):
        keep(part)


# ---- sequences and sequence distances

S1 = "ACGTACGTAGCTAGCTAACGGATCCGATAGCATG"
S2 = "ACGTGCGTAGCTTGCTAACAGATCCGATGGCTTG"


def test_hamming_pdist_kmer_distance():
    a, b = DNA("ACG-TNAC"), DNA("ACCTTAAG")
    keep(sd.hamming(a, b))
    keep(sd.hamming(a, b, proportion=False))
    keep(sd.pdist(a, b))
    keep(sd.pdist(DNA(S1), DNA(S2)))
    keep(sd.pdist(Protein("MKVLAX*BW"), Protein("MRVLSAWDW")))
    a, b = DNA(S1), DNA(S2)
    keep(sd.kmer_distance(a, b, 3))
    keep(sd.kmer_distance(a, b, 4, overlap=False))
    keep(sd.kmer_distance(Sequence("abc"), Sequence("xbcd"), 2))


def test_jc69_and_k2p_gamma():
    for f in (sd.jc69, sd.k2p):
        keep(f(DNA(S1), DNA(S2)))
        keep(f(DNA(S1), DNA(S2), gamma=0.5))
        keep(f(RNA("ACGU-ACGUN"), RNA("GCGUAACGAA")))


def test_substitution_distances_saturated():
    a, b = DNA("AAAACCCC"), DNA("GGGGTTAA")
    for f in (sd.jc69, sd.k2p, sd.f81, sd.f84, sd.tn93):
        keep(np.nan_to_num(f(a, b), nan=-99))


def test_f81_f84_tn93_estimated_freqs():
    a, b = DNA(S1), DNA(S2)
    keep(sd.f81(a, b))
    keep(sd.f81(a, b, gamma=1.5))
    keep(sd.f84(a, b))
    keep(sd.tn93(a, b))
    keep(sd.tn93(a, b, gamma=0.7))


def test_f81_f84_tn93_given_freqs():
    a, b = DNA(S1), DNA(S2)
    freqs = [0.4, 0.1, 0.2, 0.3]
    for f in (sd.f81, sd.f84, sd.tn93):
        keep(f(a, b, freqs=freqs))


def test_jc69_correct():
    keep(np.nan_to_num(sd.jc69_correct([0.0, 0.1, 0.74, 0.75, 0.9]), nan=-99))
    keep(sd.jc69_correct(0.3, chars=20))
    keep(sd.jc69_correct(np.array([[0.0, 0.2], [0.2, 0.0]]), chars=2))


def test_logdet_and_paralin():
    a, b = DNA(S1), DNA(S2)
    for f in (sd.logdet, sd.paralin):
        keep(f(a, b))
        keep(f(a, b, pseudocount=0.5))
        keep(f(a, a))



def test_sequence_count_index_matches():
    a, b = DNA("GATTACAGATTACA"), DNA("GACTATAGATCACA")
    keep([a.count("A"), a.count("TT", start=4), a.count("A", end=5), a.index("TAC")])
    keep(a.matches(b))
    keep(a.mismatches(b))
    keep([a.match_frequency(b), a.match_frequency(b, relative=True), a.mismatch_frequency(b, relative=True)])
    keep(a.distance(b))


def test_sequence_frequencies_and_kmers():
    a = DNA("GATTACAGATTACA-N")
    keep([v for _, v in sorted(a.frequencies(chars=set("ACGTN")).items())])
    keep(sorted(a.frequencies(relative=True).values()))
    keep(sorted(a.kmer_frequencies(3).values()))
    keep(sorted(a.kmer_frequencies(3, overlap=False, relative=True).values()))
    keep(a.frequencies(chars="G")["G"])


def test_sequence_search_and_to_indices():
    a = DNA("GA--TTNACAGAT..TACA")
    for s in a.find_with_regex("(GA)", ignore=a.gaps()):
        keep([s.start, s.stop])
    for kind in ("purine-run", "pyrimidine-run"):
        for s in a.find_motifs(kind, min_length=2, ignore=a.gaps()):
            keep([s.start, s.stop])
    for s in a.iter_contiguous(a.definites(), min_length=2):
        keep(len(s))
    keep(a.to_indices(alphabet="ACGTN", mask_gaps=True).filled(-1))
    idx, codes = Sequence("hello").to_indices()
    keep(idx)
    keep(len(codes))


def test_nucleotide_gc_and_masks():
    a = DNA("GGSC-NWAT.RY")
    keep(a.gc_content())
    keep(a.gc_frequency())
    keep(a.gc_frequency(relative=True))
    keep(a.gaps())
    keep(a.degenerates())
    keep(a.definites())
    keep(len(a.degap()))


def test_degenerates_expand_and_complement():
    a = DNA("ARNT")
    keep(len(list(a.expand_degenerates())))
    keep(a.reverse_complement().values.view(np.uint8))
    keep(a.to_definites(degenerate="wild", noncanonical=False).values.view(np.uint8))
    keep(a.is_reverse_complement(DNA("ANYT")))


def test_genetic_code_translate_and_six_frames():
    seq = DNA("CCATGGCTTGGTGAAATGAAAGG")
    gc = skbio.GeneticCode.from_ncbi(1)
    for frame in (1, 2, 3, -1, -2, -3):
        keep(gc.translate(seq.transcribe(), reading_frame=frame).values.view(np.uint8))
    keep(gc.translate(seq.transcribe(), start="optional", stop="optional").values.view(np.uint8))
    keep(gc.translate(seq.transcribe(), start="require").values.view(np.uint8))
    keep(seq.translate(1, reading_frame=2, stop="require").values.view(np.uint8))
    seq = DNA("ATGGCCTGAAGATAGTTGA")
    for p in seq.translate_six_frames(genetic_code=2):
        keep(p.values.view(np.uint8))
    keep(seq.transcribe().values.view(np.uint8))
    keep(Protein("MA*K").stops())


def test_substitution_matrix():
    for name in ("BLOSUM62", "BLOSUM50", "PAM250", "NUC.4.4"):
        m = skbio.SubstitutionMatrix.by_name(name)
        keep(m.scores)
    m = skbio.SubstitutionMatrix.identity("ACGT", 2, -3)
    keep(m.scores)
    keep(skbio.SubstitutionMatrix.from_dict(m.to_dict())["A", "G"])


# ---- alignment

def keep_align(res):
    keep(res.score)
    for p in res.paths or []:
        keep(p.lengths)
        keep(p.states)
        keep(p.starts)


def test_pair_align_default_nucl_prot():
    keep_align(aln.pair_align(DNA(S1), DNA(S2[3:])))
    keep_align(aln.pair_align_nucl(DNA(S1), DNA(S2[5:25])))
    keep_align(aln.pair_align_prot(Protein("HEAGAWGHEE"), Protein("PAWHEAE")))


def test_pair_align_global_affine_all_paths():
    keep_align(aln.pair_align("GATTACA", "GCATGCT", free_ends=False, max_paths=None))
    keep_align(aln.pair_align("AAACCCGGG", "AAAGGG", free_ends=False, gap_cost=(3, 0.5), max_paths=None))


def test_pair_align_local_and_no_hit():
    keep_align(aln.pair_align(Protein("MKRTLKGHFVQWC"), Protein("MQMLKTHYAQTRN"), mode="local", sub_score="BLOSUM62", gap_cost=(11, 1)))
    keep_align(aln.pair_align("AAAA", "TTTT", mode="local"))


def test_pair_align_semiglobal_trim_multiple():
    keep_align(aln.pair_align("ACCGT", "AAACGCTACCGTCCGTAGACCGTGACCGTGCG", sub_score=(1, -2), gap_cost=2.5, free_ends=(True, False), trim_ends=True, max_paths=None))


def test_pair_align_four_free_ends_and_matrices():
    res = aln.pair_align("CCCGATTACA", "GATTACAGGG", free_ends=(False, True, True, False), keep_matrices=True)
    keep_align(res)
    keep(res.matrices[0])


def test_pair_align_infinite_penalties_and_words():
    keep(aln.pair_align("ABCBDAB", "BDCABA", mode="local", sub_score=(1, -np.inf), gap_cost=0).score)
    keep(aln.pair_align("ABCBDAB", "BDCABA", mode="local", sub_score=(1, -np.inf), gap_cost=np.inf).score)
    keep(aln.pair_align("the quick brown fox".split(), "the slow fox".split(), sub_score=(0, -1), gap_cost=1, free_ends=False, max_paths=0).score)



def test_align_score():
    msa = [DNA("--ACGT-ACGT"), DNA("TTACG--ACCT")]
    keep(aln.align_score(msa))
    keep(aln.align_score(msa, free_ends=False))
    keep(aln.align_score(msa, gap_cost=(5, 2), sub_score=(2, -3), free_ends=False))
    keep(aln.align_score(msa + [DNA("TTACGGGAC--")], gap_cost=(5, 2)))


def _msa():
    return TabularMSA([DNA("ACGT-ACGTAAN"), DNA("ACGTTACG-AAT"), DNA("ACCT-AGG-AAT"), DNA("ATCT-AGG-CA-")], index=list("abcd"))


def test_align_dists():
    for m in ("hamming", "pdist", "jc69", "k2p", "f84", "tn93", "logdet", "paralin"):
        kw = {"pseudocount": 0.5} if m in ("logdet", "paralin") else {}
        keep(np.asarray(aln.align_dists(_msa(), m, **kw).data))


def test_align_dists_pairwise_deletion():
    for m in ("pdist", "jc69", "k2p"):
        keep(aln.align_dists(_msa(), m, shared_by_all=False).data)
    keep(aln.align_dists(_msa(), sd.hamming, proportion=False).data)


def test_legacy_pairwise_align():
    a, b = DNA("GACCTTGACCAGGT"), DNA("GACTTGTCCAGG")
    for f in (aln.global_pairwise_align_nucleotide, aln.local_pairwise_align_nucleotide):
        msa, score, pos = f(a, b)
        keep(score)
        keep(pos)
        keep(msa.shape)
    msa, score, pos = aln.global_pairwise_align_protein(Protein("HEAGAWGHEE"), Protein("PAWHEAE"), penalize_terminal_gaps=True)
    keep(score)
    keep(msa.shape)


def test_tabular_msa_consensus_gaps():
    m = _msa()
    keep(m.consensus().values.view(np.uint8))
    keep(m.gap_frequencies())
    keep(m.gap_frequencies(axis="position", relative=True))


def test_tabular_msa_conservation_modes():
    m = _msa()
    for gap in ("nan", "ignore", "include"):
        keep(np.nan_to_num(m.conservation(gap_mode=gap, degenerate_mode="nan"), nan=-99))


def test_tabular_msa_join():
    a = TabularMSA([DNA("AC", positional_metadata={"q": [1, 2]}), DNA("GT", positional_metadata={"q": [3, 4]})], index=["x", "y"])
    b = TabularMSA([DNA("TT"), DNA("CC")], index=["y", "z"])
    for how in ("inner", "left", "right", "outer"):
        keep(a.join(b, how=how).shape)


def test_align_path_conversions():
    p = aln.AlignPath.from_aligned(["CGGTCGTAACGCGTA---CA", "CAG--GTAAG-CATACCTCA", "CGGTCGTCAC-TGTACACTA"])
    keep(p.lengths)
    keep(p.states)
    keep(p.shape)
    keep(p.to_bits())
    idx = p.to_indices()
    keep(idx)
    keep(p.to_coordinates())
    keep(aln.AlignPath.from_indices(idx).lengths)
    keep(aln.AlignPath.from_coordinates(p.to_coordinates()).ranges)


def test_pair_align_path_cigar():
    p = aln.PairAlignPath.from_cigar("3M2I4M1D2M", starts=[2, 5])
    keep(p.lengths)
    keep(p.states)
    keep(p.ranges)
    keep(p.stops)
    keep(len(p.to_cigar(seqs=["TTACGACGTGCATGG", "GGGGGACGCGTAAAA"])))


# ---- trees

def _tdm():
    d = [[0, 5, 9, 9, 8], [5, 0, 10, 10, 9], [9, 10, 0, 8, 7], [9, 10, 8, 0, 3], [8, 9, 7, 3, 0]]
    return DistanceMatrix(d, list("abcde"))


def test_nj():
    keep_tree(skbio.nj(_tdm()))
    keep_tree(skbio.nj(dm(9)))


def test_nj_negative_branches():
    d = nonmetric(7)
    keep_tree(skbio.nj(d))
    keep_tree(skbio.nj(d, neg_as_zero=False))


def test_upgma_and_wpgma():
    from skbio.tree import upgma

    keep_tree(upgma(dm(9)))
    keep_tree(upgma(dm(9), weighted=True))


def test_gme_and_bme():
    from skbio.tree import bme, gme

    for f in (gme, bme):
        keep_tree(f(dm(10)))
        keep_tree(f(nonmetric(7), neg_as_zero=False))


def test_nni():
    from skbio.tree import nni

    start = TreeNode.read(["(((a,d),b),(c,e));"])
    keep_tree(nni(start, _tdm()))
    keep_tree(nni(start, _tdm(), balanced=False))


def _trees():
    return [tree(), tree("(((O1:1,O4:1):1,O3:1):1,((O2:1,O5:1):1,(O6:1,O7:1):1):1);"), tree("((O1:2,O2:1):1,(O3:1,O4:1):2,O5:1);")]


def test_rf_dists():
    from skbio.tree import rf_dists

    for kw in ({}, {"proportion": True}, {"rooted": True}, {"shared_by_all": False}):
        keep(rf_dists(_trees(), **kw).data)


def test_wrf_dists():
    from skbio.tree import wrf_dists

    for kw in ({}, {"metric": "euclidean"}, {"metric": "unitcorr"}, {"rooted": True}, {"include_tips": False}, {"shared_by_all": False}):
        keep(wrf_dists(_trees(), **kw).data)


def test_path_dists():
    from skbio.tree import path_dists

    for kw in ({}, {"use_length": False}, {"metric": "unitcorr"}, {"sample": 4, "shuffler": 3}, {"shared_by_all": False}):
        keep(path_dists(_trees(), **kw).data)


def test_compare_methods():
    a, b, c = _trees()
    keep(a.compare_rfd(b))
    keep(a.compare_rfd(c, proportion=True))
    keep(a.compare_wrfd(b))
    keep(a.compare_wrfd(c, rooted=True))
    keep(a.compare_cophenet(b))
    keep(a.compare_cophenet(c, sample=3, shuffler=1, metric="euclidean"))
    keep(a.compare_subsets(b))
    keep(a.compare_subsets(c, shared_only=True, proportion=False))
    keep(a.compare_biparts(b, proportion=False))


def test_majority_rule():
    from skbio.tree import majority_rule

    ts = [tree(), tree(), _trees()[1]]
    for kw in ({}, {"weights": [1, 1, 5]}, {"cutoff": 0.9}):
        for t in majority_rule(ts, **kw):
            keep(t.count())
            keep(sorted(n.support for n in t.postorder()))
            keep(sorted(0.0 if n.length is None else n.length for n in t.postorder()))


def test_tree_measures():
    t = tree()
    keep([t.count(), t.count(tips=True), t.total_length(), t.total_length(["O1", "O2"]), t.total_length(["O1", "O2"], include_stem=True)])
    n = t.find("O1")
    keep([n.depth(), n.depth(use_length=False), n.distance(t.find("O6")), n.distance(t.find("O6"), use_length=False)])
    for h in (t.height(), t.height(use_length=False)):
        keep(h[0] if isinstance(h, tuple) else h)
    d, ends = t.maxdist()
    keep(d)
    keep(len(t.lca(["O1", "O3"]).subset()))


def test_tree_cophenet_and_missing_length():
    t = TreeNode.read(["((a:1,b),(c:2,d:3):4);"])
    keep(t.cophenet().data)
    keep(t.cophenet(use_length=False).data)
    keep(t.cophenet(endpoints=["d", "a"]).data)
    h = t.height(missing_as_zero=True)
    keep(h[0] if isinstance(h, tuple) else h)


def test_tree_root_at():
    t = tree()
    for node, above in (("O1", False), ("O4", True), ("O4", 0.05)):
        keep_tree(t.root_at(node, above=above))
    keep_tree(t.unrooted_copy())


def test_tree_root_midpoint_outgroup():
    t = tree()
    keep_tree(t.root_at_midpoint())
    keep_tree(t.root_by_outgroup(["O4", "O5"]))
    keep_tree(t.root_by_outgroup(["O1", "O2"], above=0.1))


def test_tree_shear_prune_bifurcate_unroot():
    t = tree()
    keep_tree(t.shear(["O1", "O3", "O4", "O7"]))
    u = TreeNode.read(["(a:1,b:2,c:3,(d:1):2);"])
    u.prune()
    keep_tree(u)
    u.bifurcate()
    keep_tree(u)
    u.unroot()
    keep_tree(u)


def test_tree_insert_unpack_shuffle():
    t = tree()
    t.find("O3").insert(TreeNode("mid"), distance=0.4)
    keep_tree(t)
    t = tree()
    t.unpack_by_func(lambda n: not n.is_tip() and n.length is not None and n.length < 0.25)
    keep_tree(t)
    for s in tree().shuffle(n=2, shuffler=5):
        keep(s.cophenet(endpoints=TAXA).data)


def test_tree_supports_array_constructors():
    t = TreeNode.read(["((a,b)0.9,(c,d)'80:x':2.5)root;"])
    t.assign_supports()
    keep([n.support for n in t.postorder() if n.support is not None])
    arr = tree().to_array()
    keep(np.nan_to_num(arr["length"], nan=-99))
    keep(arr["child_index"])
    keep(sorted(tree().observed_node_counts({"O1": 3, "O6": 2}).values()))
    keep([tree().is_bifurcating(), tree().is_bifurcating(strict=True)])
    keep_tree(TreeNode.from_linkage_matrix([[0, 1, 2.0, 2], [2, 3, 5.0, 3]], ["a", "b", "c"]))
    t = TreeNode.from_taxonomy({"1": ["k", "p1"], "2": ["k", "p2"], "3": ["k", "p2"]})
    keep([t.count(), t.count(tips=True), len(list(t.to_taxonomy()))])


# ---- tables, augmentation, metadata, embeddings, io

def test_mixup_and_aitchison():
    t = comp.closure(table(6))
    lab = np.array([0, 0, 0, 1, 1, 1])
    from skbio.table import aitchison_mixup, mixup

    for f in (mixup, aitchison_mixup):
        for part in f(t, 4, labels=lab, seed=1):
            keep(part)
        for part in f(t, 3, labels=lab, intra_class=True, append=True, alpha=0.5, seed=2):
            keep(part)


def test_compos_cutmix_and_phylomix():
    from skbio.table import compos_cutmix, phylomix

    t = table(6, lam=3)
    lab = np.array([0, 0, 0, 1, 1, 1])
    for part in compos_cutmix(t, 4, labels=lab, seed=1):
        keep(part)
    keep(compos_cutmix(t, 3, labels=lab, normalize=False, seed=1)[0])
    for part in phylomix(t, 4, tree=tree(), taxa=TAXA, labels=lab, seed=1):
        keep(part)


def test_table_object():
    from skbio import Table

    t = Table(table(3, 4).T, list("wxyz"), list("abc"))
    keep(div.alpha_diversity("shannon", t))
    keep(div.beta_diversity("braycurtis", t).data)
    keep(comp.closure(table(3, 4)))


def test_sample_metadata():
    df = pd.DataFrame({"n": [1.0, 2.0, np.nan, 4.0], "c": ["a", "b", "a", None]}, index=pd.Index(list("wxyz"), name="id"))
    md = skbio.SampleMetadata(df)
    keep([md.id_count, md.column_count, len(md.get_ids()), len(md.get_ids("c='a'"))])
    keep(md.to_dataframe())
    col = md.get_column("n")
    keep([col.has_missing_values(), col.drop_missing_values().id_count, len(col.get_ids(where_values_missing=True))])
    keep(np.nan_to_num(col.to_series().to_numpy(), nan=-99))
    keep(md.filter_columns(column_type="numeric").column_count)


def test_interval_metadata_query_and_merge():
    from skbio.metadata import IntervalMetadata

    im = IntervalMetadata(100)
    im.add([(1, 10), (20, 30)], metadata={"k": "g"})
    im.add([(5, 25)], metadata={"k": "h"})
    im.add([(50, 60)], fuzzy=[(True, False)])
    keep(len(list(im.query([(8, 9)]))))
    keep(len(list(im.query([(10, 20)]))))
    keep(len(list(im.query(metadata={"k": "g"}))))
    im.sort(ascending=False)
    keep([v.bounds[0] for v in im._intervals])
    seq = DNA("A" * 100, interval_metadata=im)
    sub = seq[5:55]
    keep([list(v.bounds[0]) for v in sub.interval_metadata.query()])
    rc = DNA("A" * 100, interval_metadata=im).reverse_complement()
    keep([list(v.bounds[0]) for v in rc.interval_metadata.query()])


def test_fastq_read_phred_variants():
    lines = ["@s d\n", "ACGTN\n", "+\n", "!5?II\n"]
    seq = skbio.read(lines, format="fastq", variant="sanger", into=DNA)
    keep(seq.positional_metadata["quality"])
    keep(skbio.read(["@s\n", "ACGT\n", "+\n", "@Jhh\n"], format="fastq", phred_offset=64, into=DNA).positional_metadata["quality"])


def test_newick_phylip_ordination_roundtrip():
    buf = io.StringIO()
    tree("((a:1e-7,b:123456.789):0.333333333333,c);").write(buf)
    buf.seek(0)
    keep([0.0 if n.length is None else n.length for n in TreeNode.read(buf).postorder()])
    buf = io.StringIO()
    dm(4).write(buf, format="phylip_dm")
    buf.seek(0)
    keep(DistanceMatrix.read(buf, format="phylip_dm").data)
    buf = io.StringIO()
    ordi.pcoa(dm(5), dimensions=3).write(buf)
    buf.seek(0)
    keep_ord(skbio.OrdinationResults.read(buf))


def test_embedding_conversions_and_clip():
    from skbio.embedding import ProteinVector, embed_vec_to_dataframe, embed_vec_to_distances, embed_vec_to_numpy, embed_vec_to_ordination

    r = rng(1)
    vecs = [ProteinVector(np.abs(r.normal(size=4)), s) for s in ("MKV", "MRV", "AAAA", "WWPQ", "GG")]
    keep(embed_vec_to_numpy(vecs))
    keep(embed_vec_to_distances(vecs).data)
    keep(embed_vec_to_distances(vecs, metric="cosine").data)
    keep_ord(embed_vec_to_ordination(vecs))
    keep(embed_vec_to_dataframe(vecs))
    from skbio.embedding import ProteinEmbedding

    e = ProteinEmbedding(rng(1).normal(size=(5, 3)), "MKV", clip_head=True, clip_tail=True)
    keep(e.embedding)
    keep(np.asarray(e.residues).view(np.uint8))