"""
theory.py - theoretical predictions for the experiments (Parts D and E).

Sources: binary memoryless sources B_p (paper p. 607): symbol 'a' has probability
p and symbol 'b' has probability 1 - p.  M_2 is B_p with p = 1/2.
All logarithms are natural logarithms (the paper's K(n) ~ 2n log n for QuickSort
is the classic 2n ln n).

What is provided
  * key_comparisons(alg, n)      exact mean number of key comparisons K(n)
                                 (sum of the paper's Table 1 pi(i, j), see Part C)
  * leading_term(alg, n, p)      paper, Table 3, dominant term of S(n)
  * second_order(alg, n, p, d)   paper, Theorem 10 / Table 3, dominant + subdominant
                                 terms (kappa_2 is not given in the paper -> omitted)
  * exact_symbol_comparisons(alg, n, p)
        exact mean S(n), by PREFIX DECOMPOSITION (our method, checked against the
        paper's exact formula, Prop. 7, in check_paper()):
        a comparison of two words costs gamma + 1 = number of prefixes w (including
        the empty one) that both words share.  So S = sum over prefixes w of the
        number of comparisons between two words that both start with w.  Those
        words form a block of consecutive ranks; for QuickSort and InsertionSort,
        pi(i, j) depends only on j - i, so the block behaves like a separate input
        of N_w ~ Binomial(n, p_w) words.  BubbleSort also depends on the number of
        words below the block, which is handled exactly as well.
  * paper_exact_formula(alg, n, p, head)   the paper's Prop. 7, exact rationals

Only numpy is needed (it comes with matplotlib).
"""

import math
from fractions import Fraction

import numpy as np

EULER_GAMMA = 0.5772156649015329
ALGS = ("quicksort", "insertion", "bubble")


# ---------------------------------------------------------------------------
# Source constants (paper p. 607, footnote 5, Theorem 10)
# ---------------------------------------------------------------------------
def source_constants(p):
    """Constants of the binary source B_p (p = probability of the smaller symbol)."""
    q = 1.0 - p
    h = -(p * math.log(p) + q * math.log(q))           # entropy h(B_p)
    c = 1.0 / (2.0 * p * q)                             # coincidence c(B_p) = Lambda(2)
    m2 = p * math.log(p) ** 2 + q * math.log(q) ** 2
    return {
        "p": p, "h": h, "c": c,
        # footnote 5 as printed: d(B_p) = (1/h)^2 (p log^2 p + (1-p) log^2(1-p))
        "d_printed": m2 / h ** 2,
        # constant term of Lambda(s) = 1/(1 - p^s - q^s) at s = 1, computed directly
        # from the paper's own definition of d(S) (footnote 5): m2 / (2 h^2)
        "d_definition": m2 / (2.0 * h ** 2),
    }


def kappa0(h, d):
    return 2.0 / h * (EULER_GAMMA - 2.0) + 2.0 * d       # Theorem 10


def kappa1(h, d):
    return (2.0 * EULER_GAMMA - 3.0) / (8.0 * h) + d / 4.0  # Theorem 10


def harmonic(n):
    """H_n as a float (exact sum for small n, asymptotic expansion for large n)."""
    if n < 1000:
        return math.fsum(1.0 / k for k in range(1, n + 1))
    return (math.log(n) + EULER_GAMMA + 1.0 / (2 * n) - 1.0 / (12.0 * n * n)
            + 1.0 / (120.0 * n ** 4))


# ---------------------------------------------------------------------------
# Key comparisons (exact means, Part C) and the paper's predictions for S(n)
# ---------------------------------------------------------------------------
def key_comparisons(alg, n):
    hn = harmonic(n)
    if alg == "quicksort":
        return 2.0 * (n + 1) * hn - 4.0 * n
    if alg == "insertion":
        return n * (n - 1) / 4.0 + n - hn
    if alg == "bubble":
        return n * (n - 1) / 2.0
    raise ValueError(alg)


def leading_term(alg, n, p):
    """Paper, Table 3, column 'Dom. term of S(n)'."""
    k = source_constants(p)
    ln = math.log(n)
    if alg == "quicksort":
        return n * ln * ln / k["h"]
    if alg == "insertion":
        return k["c"] / 4.0 * n * n
    if alg == "bubble":
        return n * n * ln / (4.0 * k["h"])
    raise ValueError(alg)


def second_order(alg, n, p, d_choice="d_printed"):
    """Paper, Table 3 + Theorem 10: dominant + subdominant terms (no kappa_2)."""
    k = source_constants(p)
    h, c, d = k["h"], k["c"], k[d_choice]
    ln = math.log(n)
    if alg == "quicksort":
        return n * ln * ln / h + kappa0(h, d) * n * ln
    if alg == "insertion":
        return c / 4.0 * n * n + n * ln / h + (kappa0(h, d) - c / 4.0) * n
    if alg == "bubble":
        return n * n * ln / (4.0 * h) + (kappa1(h, d) + c / 4.0) * n * n
    raise ValueError(alg)


def lower_bound_any_sort(n, p):
    """Paper, Discussion (c): S_0(n) ~ (1/(2h)) n log^2 n for ANY sorting algorithm."""
    return n * math.log(n) ** 2 / (2.0 * source_constants(p)["h"])


# ---------------------------------------------------------------------------
# Exact mean S(n) by prefix decomposition
# ---------------------------------------------------------------------------
class _Tables:
    """Per-block expected costs for a block of m = 0..n words."""

    def __init__(self, n):
        m = np.arange(n + 1, dtype=float)
        harm = np.concatenate([[0.0], np.cumsum(1.0 / np.arange(1, n + 1))])
        self.n = n
        # Expected comparisons inside a block of m words.  Quadratic parts that
        # have a closed form are added once at the end (see CLOSED_FORM_PAIRS)
        # instead of being summed numerically, to keep full precision.
        self.f = {
            # QuickSort on m keys: sum of 2/(j-i+1) = 2(m+1)H_m - 4m
            "quicksort": 2.0 * (m + 1.0) * harm - 4.0 * m,
            # InsertionSort on m keys: m(m-1)/4 + m - H_m; the m(m-1)/4 part
            # is added in closed form, so only m - H_m is summed here
            "insertion": m - harm,
            # BubbleSort: pi(i,j) also has 2(i-1)/((d+2)(d+1)d), i = global rank.
            # A block of m words with A words below it costs
            #   K_ins(m) + F3(m) + 2*A*G(m),  where K_ins(m) + F3(m) = m(m-1)/2
            #   (closed form, added at the end) and
            #   G(m) = sum_d (m-d)/(d(d+1)(d+2)) = (m-2)/4 + 1/(2(m+1))
            "bubble": np.zeros(n + 1),
        }
        g = np.where(m >= 1, (m - 2.0) / 4.0 + 1.0 / (2.0 * (m + 1.0)), 0.0)
        self.f["bubble_below"] = (n - m) * g     # times E[A | m] / (n - m)
        # only rank-neighbours compared, once each (InsertionSort and Timsort on
        # sorted input): a block of m words holds m - 1 neighbour pairs
        self.f["adjacent"] = np.maximum(m - 1.0, 0.0)
        self.logfact = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, n + 1)))])

    def expect(self, q, keys):
        """E[f(N)] for N ~ Binomial(n, q), for every f in keys."""
        n = self.n
        if q >= 1.0:
            return {key: float(self.f[key][n]) for key in keys}
        mu, sd = n * q, math.sqrt(n * q * (1.0 - q))
        lo, hi = max(0, int(mu - 12 * sd - 12)), min(n, int(mu + 12 * sd + 12))
        k = np.arange(lo, hi + 1)
        logp = (self.logfact[n] - self.logfact[k] - self.logfact[n - k]
                + k * math.log(q) + (n - k) * math.log1p(-q))
        w = np.exp(logp)
        return {key: float(np.dot(w, self.f[key][lo:hi + 1])) for key in keys}


# closed-form quadratic parts: block cost m(m-1)/4 (InsertionSort) and
# m(m-1)/2 (BubbleSort) summed over all prefixes
CLOSED_FORM_PAIRS = {"insertion": 0.25, "bubble": 0.5}


def exact_symbol_comparisons(n, p, algs=ALGS, rel_tol=1e-13):
    """Exact mean S(n) for each algorithm in algs (dict), binary source B_p."""
    tables = _Tables(n)
    q = 1.0 - p
    totals = {a: 0.0 for a in algs}
    sum_a = [0.0]          # sum_a[k] = sum of a_w over prefixes w with k symbols 'a'
    ell = 0
    while True:
        level = {a: 0.0 for a in algs}
        for k in range(ell + 1):
            pw = p ** k * q ** (ell - k)          # probability of each such prefix
            mult = math.comb(ell, k)              # how many such prefixes
            if mult * (n * pw) ** 2 < 1e-300:
                continue
            keys = [a for a in algs] + (["bubble_below"] if "bubble" in algs else [])
            e = tables.expect(pw, keys)
            for a in algs:
                level[a] += mult * e[a]
            if "bubble" in algs and pw < 1.0:
                # E[A | N_w = m] = (n - m) * a_w / (1 - p_w), summed over the group
                level["bubble"] += 2.0 * sum_a[k] / (1.0 - pw) * e["bubble_below"]
        for a in algs:
            totals[a] += level[a]
        if ell > 5 and all(level[a] <= rel_tol * max(totals[a], 1.0) for a in algs):
            # sum over all prefixes of E[N_w (N_w - 1)] = n(n-1) * sum_w p_w^2
            #                                          = n(n-1) * c(S)
            c = source_constants(p)["c"]
            for a, share in CLOSED_FORM_PAIRS.items():
                if a in totals:
                    totals[a] += share * n * (n - 1) * c
            return totals
        # children of a prefix w: w+'a' keeps a_w; w+'b' has a_w + p_w * p
        new = [0.0] * (ell + 2)
        for k in range(ell + 1):
            new[k + 1] += sum_a[k]
            new[k] += sum_a[k] + math.comb(ell, k) * p ** k * q ** (ell - k) * p
        sum_a = new
        ell += 1


def exact_adjacent_pairs(n, p):
    """Exact mean S when only the n-1 pairs of rank-neighbours are compared, once
    each (InsertionSort and Timsort on already sorted input)."""
    return exact_symbol_comparisons(n, p, algs=("adjacent",))["adjacent"]


def exact_every_pair_once(n, p):
    """Exact mean S when every pair of words is compared exactly once (QuickSort
    with first pivot on sorted/reverse input, InsertionSort and BubbleSort on
    reverse input): C(n,2) * c(S), since c(S) is the mean cost of comparing two
    random words (paper, Prop. 9 (ii))."""
    return n * (n - 1) / 2.0 * source_constants(p)["c"]


# ---------------------------------------------------------------------------
# The paper's exact formula (Proposition 7), exact rational arithmetic
# ---------------------------------------------------------------------------
def _lam(s, p):                         # Lambda(s) = sum_w p_w^s = 1/(1 - p^s - q^s)
    return 1 / (1 - p ** s - (1 - p) ** s)


def _lam_f0(s, p):                      # Lambda[F0](s) = sum_w a_w p_w^s = p q^s L(s+1) L(s)
    return p * (1 - p) ** s * _lam(s + 1, p) * _lam(s, p)


def paper_exact_formula(alg, n, p, head=Fraction(1, 2)):
    """Prop. 7 with Table 2.  p must be a Fraction.  For InsSort/BubSort (sigma0 = 2)
    the paper prints the first term as C(n,2) * Lambda(2)/2, i.e. head = 1/2."""
    if alg == "quicksort":
        return sum((-1) ** k * math.comb(n, k) * 2 * _lam(k, p) / (k * (k - 1))
                   for k in range(2, n + 1))
    first = math.comb(n, 2) * _lam(2, p) * head
    if alg == "insertion":
        return first + sum((-1) ** k * math.comb(n, k) * _lam(k, p) / k
                           for k in range(3, n + 1))
    if alg == "bubble":
        return first + sum((-1) ** k * math.comb(n, k) * (-_lam_f0(k - 1, p))
                           for k in range(3, n + 1))
    raise ValueError(alg)
