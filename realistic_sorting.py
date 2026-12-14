"""
realistic_sorting.py

Implementation of the three sorting algorithms analysed in

    J. Clement, T. H. Nguyen Thi, B. Vallee, "A general framework for the
    realistic analysis of sorting and searching algorithms. Application to some
    popular algorithms", STACS 2013, LIPIcs, pp. 598-609.

Paper -> code map
-----------------
* Keys are WORDS produced by a SOURCE (paper Sec. 1.2, Def. 1)
      -> MemorylessSource
* Words are compared symbol by symbol in lexicographic order. One comparison
  costs gamma + 1 symbol comparisons, where gamma (the "coincidence") is the
  length of the longest common prefix of the two words (paper Sec. 1.3, Def. 2)
      -> SymbolComparator.less
* K(n) = number of key comparisons, S(n) = number of symbol comparisons
  (paper Sec. 1.5)
      -> SymbolComparator.key_comparisons / .symbol_comparisons
* pi(i, j) = mean number of comparisons between the keys of ranks i < j
  (paper Table 1)
      -> table1_pi
* The paper gives no pseudocode: it refers to Sedgewick's book (its ref. [15]).
  quicksort, insertion_sort and bubble_sort below are those textbook versions.
  test_realistic_sorting.py checks, over all n! input orders, that each one
  compares every pair of keys exactly as often as Table 1 says.

Only the Python standard library is used (Python 3.8 or newer).
"""

import math
import platform
import random
from fractions import Fraction


# ---------------------------------------------------------------------------
# 1. Cost model (paper Def. 2)
# ---------------------------------------------------------------------------
class SymbolComparator:
    """Compares two words symbol by symbol and counts the cost.

    key_comparisons    : K, +1 per call of less()            (classical cost)
    symbol_comparisons : S, +(gamma + 1) per call             (paper's cost)
    exhausted          : calls that reached the end of a word without finding
                         a mismatch (equal words, or one word is a prefix of the
                         other). The paper's words are infinite, so this never
                         happens there; in our experiments it must stay 0.
    """

    def __init__(self):
        self.key_comparisons = 0
        self.symbol_comparisons = 0
        self.exhausted = 0

    def less(self, x, y):
        """Return True if word x comes before word y in lexicographic order."""
        self.key_comparisons += 1
        m = len(x) if len(x) < len(y) else len(y)
        g = 0                                    # g = gamma, the coincidence
        while g < m and x[g] == y[g]:            # one symbol comparison per step
            g += 1
        if g < m:                                # first mismatch at position g
            self.symbol_comparisons += g + 1     # g equal symbols + 1 deciding one
            return x[g] < y[g]
        self.symbol_comparisons += m             # all m symbols were equal
        self.exhausted += 1
        return len(x) < len(y)                   # a proper prefix is smaller


# ---------------------------------------------------------------------------
# 2. Source (paper Sec. 1.2): memoryless sources M_r and B_p (paper p. 607)
# ---------------------------------------------------------------------------
class MemorylessSource:
    """Emits symbols independently; symbol k has probability probs[k].

    Symbols are the letters 'a' < 'b' < ..., so Python's character order is the
    alphabet order of the source. Examples named in the paper (p. 607):
        unbiased r-ary source M_r : MemorylessSource([1 / r] * r)
        binary source B_p         : MemorylessSource([p, 1 - p])
    """

    def __init__(self, probs):
        if not 2 <= len(probs) <= 26:
            raise ValueError("need between 2 and 26 symbols")
        if min(probs) <= 0 or abs(sum(probs) - 1.0) > 1e-9:
            raise ValueError("probabilities must be positive and sum to 1")
        self.probs = list(probs)
        self.alphabet = [chr(ord("a") + k) for k in range(len(probs))]

    def words(self, n, length, rng):
        """n independent words; each is the first `length` symbols of an
        infinite word emitted by the source."""
        alphabet, probs = self.alphabet, self.probs
        return ["".join(rng.choices(alphabet, weights=probs, k=length))
                for _ in range(n)]


def safe_word_length(probs, n, eps=1e-6):
    """Word length L that lets finite words stand in for the paper's infinite words.

    Two random words agree on one symbol with probability q = sum(p_k^2), so they
    share a prefix of length L with probability q^L. Choosing C(n,2) * q^L <= eps
    makes it at most eps-likely (union bound) that ANY two of the n words are
    still tied after L symbols, i.e. that a comparison ever runs off the end.
    """
    q = sum(p * p for p in probs)
    pairs = max(1, n * (n - 1) // 2)
    return max(8, math.ceil(math.log(pairs / eps) / math.log(1.0 / q)))


# ---------------------------------------------------------------------------
# 3. The paper's sorting algorithms (textbook versions, Sedgewick [15]).
#    Each function sorts the list `a` in place, touching keys only through
#    cmp.less(x, y), and returns `a`.
# ---------------------------------------------------------------------------
def quicksort(a, cmp, pivot="first", rng=None):
    """QuickSort. Paper Table 1: pi(i, j) = 2 / (j - i + 1).

    The partition (Lomuto scheme) compares the pivot exactly once with every
    other key of the sub-array, so two keys are compared at most once: exactly
    when one of them is the first pivot chosen among the keys ranked between
    them (inclusive).
      pivot="first" : first key of the sub-array. Deterministic; matches the
                      paper's model, where the input order is random.
      pivot="random": uniformly random key. Same pi(i, j) for ANY input order.
    An explicit stack replaces recursion, so even sorted input cannot hit
    Python's recursion limit.
    """
    if pivot not in ("first", "random"):
        raise ValueError("pivot must be 'first' or 'random'")
    if pivot == "random" and rng is None:
        rng = random.Random()
    stack = [(0, len(a) - 1)]
    while stack:
        lo, hi = stack.pop()
        if lo >= hi:                             # 0 or 1 key: already sorted
            continue
        if pivot == "random":
            r = rng.randint(lo, hi)
            a[lo], a[r] = a[r], a[lo]
        p = a[lo]
        m = lo
        # loop invariant: a[lo+1 .. m] < p  and  a[m+1 .. k-1] >= p
        for k in range(lo + 1, hi + 1):
            if cmp.less(a[k], p):
                m += 1
                a[m], a[k] = a[k], a[m]
        a[lo], a[m] = a[m], a[lo]                # pivot lands in its final place
        # push the larger part first, so the smaller part is handled next
        if m - lo > hi - m:
            stack.append((lo, m - 1))
            stack.append((m + 1, hi))
        else:
            stack.append((m + 1, hi))
            stack.append((lo, m - 1))
    return a


def insertion_sort(a, cmp):
    """InsertionSort (no sentinel).
    Paper Table 1: pi(i, j) = 1/2 + 1/((j - i + 1)(j - i)).

    Key a[k] is compared with the sorted keys on its left, from right to left,
    until a key that is not larger is found or the front is reached.
    """
    for k in range(1, len(a)):
        x = a[k]
        j = k - 1
        # loop invariant: a[0 .. k-1] holds the first k keys in sorted order,
        # and every key moved right so far is larger than x
        while j >= 0 and cmp.less(x, a[j]):
            a[j + 1] = a[j]
            j -= 1
        a[j + 1] = x
    return a


def bubble_sort(a, cmp):
    """BubbleSort as in Sedgewick [15] (no early exit).
    Paper Table 1:
        pi(i, j) = 1/2 + 1/((j-i+1)(j-i)) + 2(i-1)/((j-i+2)(j-i+1)(j-i)).

    Pass i scans from the right end down to position i+1, swapping adjacent keys
    that are out of order, so the smallest remaining key moves left to position
    i. It always makes exactly n(n-1)/2 key comparisons.
    """
    n = len(a)
    for i in range(n - 1):
        # loop invariant: a[0 .. i-1] holds the i smallest keys, in order
        for j in range(n - 1, i, -1):
            if cmp.less(a[j], a[j - 1]):
                a[j - 1], a[j] = a[j], a[j - 1]
    return a


class _CountedWord:
    """Wraps a word so that Python's built-in sort goes through cmp.less."""
    __slots__ = ("word", "cmp")

    def __init__(self, word, cmp):
        self.word = word
        self.cmp = cmp

    def __lt__(self, other):
        return self.cmp.less(self.word, other.word)


def timsort(a, cmp):
    """Baseline (not in the paper): Python's built-in sort (Timsort), with
    every comparison routed through cmp.less so that K and S are counted too."""
    a[:] = [c.word for c in sorted(_CountedWord(w, cmp) for w in a)]
    return a


ALGORITHMS = {
    "quicksort": quicksort,
    "insertion": insertion_sort,
    "bubble": bubble_sort,
    "timsort": timsort,
}


# ---------------------------------------------------------------------------
# 4. Paper Table 1, column pi(i, j) (used by the tests)
# ---------------------------------------------------------------------------
def table1_pi(algorithm, i, j):
    """Mean number of comparisons between the keys of ranks i < j (Table 1)."""
    d = j - i
    if algorithm == "quicksort":
        return Fraction(2, d + 1)
    if algorithm == "insertion":
        return Fraction(1, 2) + Fraction(1, (d + 1) * d)
    if algorithm == "bubble":
        return (Fraction(1, 2) + Fraction(1, (d + 1) * d)
                + Fraction(2 * (i - 1), (d + 2) * (d + 1) * d))
    raise ValueError("table1_pi covers quicksort, insertion and bubble only")


# ---------------------------------------------------------------------------
# 5. Small demo: python realistic_sorting.py
# ---------------------------------------------------------------------------
def demo(n=10, seed=2026):
    rng = random.Random(seed)
    source = MemorylessSource([0.5, 0.5])          # unbiased binary source M_2
    length = safe_word_length(source.probs, n)
    words = source.words(n, length, rng)
    print("Python", platform.python_version(), "on", platform.platform())
    print("Source M_2 (symbols a < b, each with p = 1/2), n = %d words, "
          "word length L = %d" % (n, length))
    print("Words (first 16 symbols shown):")
    for w in words:
        print("   " + w[:16] + "...")
    print()
    print("%-11s%10s%10s%13s%7s%11s"
          % ("algorithm", "sorted ok", "K (keys)", "S (symbols)", "S/K", "exhausted"))
    for name, sort in ALGORITHMS.items():
        a, cmp = list(words), SymbolComparator()
        sort(a, cmp)
        print("%-11s%10s%10d%13d%7.2f%11d"
              % (name, a == sorted(words), cmp.key_comparisons,
                 cmp.symbol_comparisons,
                 cmp.symbol_comparisons / max(1, cmp.key_comparisons),
                 cmp.exhausted))


if __name__ == "__main__":
    demo()
