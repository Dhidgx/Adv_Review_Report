"""
test_realistic_sorting.py - unit tests for realistic_sorting.py

Run from the folder that contains both files:
    python -m unittest -v test_realistic_sorting
"""

import itertools
import random
import unittest
from fractions import Fraction

from realistic_sorting import (MemorylessSource, SymbolComparator, bubble_sort,
                               insertion_sort, quicksort, safe_word_length,
                               table1_pi, timsort)

SORTS = {
    "quicksort (first pivot)": lambda a, c: quicksort(a, c, pivot="first"),
    "quicksort (random pivot)": lambda a, c: quicksort(a, c, pivot="random",
                                                        rng=random.Random(1)),
    "insertion": insertion_sort,
    "bubble": bubble_sort,
    "timsort (baseline)": timsort,
}


def run(sort, words):
    """Sort a copy of `words`; return (result, comparator with the counts)."""
    a, cmp = list(words), SymbolComparator()
    sort(a, cmp)
    return a, cmp


class PairCounter:
    """Comparator for integer keys 1..n (key value = rank) that records how
    often each pair of ranks (i, j), i < j, is compared."""

    def __init__(self):
        self.count = {}

    def less(self, x, y):
        pair = (x, y) if x < y else (y, x)
        self.count[pair] = self.count.get(pair, 0) + 1
        return x < y


# ---------------------------------------------------------------------------
# Correctness, including the edge cases asked for in the assignment
# ---------------------------------------------------------------------------
class TestEdgeCases(unittest.TestCase):
    """Every algorithm must return exactly what Python's sorted() returns."""

    def check(self, words):
        for name, sort in SORTS.items():
            with self.subTest(algorithm=name):
                result, _ = run(sort, words)
                self.assertEqual(result, sorted(words))

    def test_01_empty_input(self):
        for name, sort in SORTS.items():
            with self.subTest(algorithm=name):
                result, cmp = run(sort, [])
                self.assertEqual(result, [])
                self.assertEqual(cmp.key_comparisons, 0)
                self.assertEqual(cmp.symbol_comparisons, 0)

    def test_02_single_element(self):
        for name, sort in SORTS.items():
            with self.subTest(algorithm=name):
                result, cmp = run(sort, ["abba"])
                self.assertEqual(result, ["abba"])
                self.assertEqual(cmp.key_comparisons, 0)

    def test_03_duplicates(self):
        self.check(["ab", "ba", "ab", "aa", "ba", "ab", "aa", "aa"])

    def test_04_all_keys_equal(self):
        self.check(["abab"] * 7)

    def test_05_already_sorted(self):
        self.check(["aaa", "aab", "aba", "abb", "baa", "bab", "bba", "bbb"])

    def test_06_reverse_sorted(self):
        self.check(["bbb", "bba", "bab", "baa", "abb", "aba", "aab", "aaa"])

    def test_07_words_of_different_lengths(self):
        self.check(["apple", "app", "", "b", "ap", "apply", "a"])

    def test_08_random_words_from_three_sources(self):
        rng = random.Random(42)
        for probs in ([0.5, 0.5], [0.8, 0.2], [0.25] * 4):
            source = MemorylessSource(probs)
            for _ in range(10):
                n = rng.randint(2, 150)
                words = source.words(n, safe_word_length(probs, n), rng)
                self.check(words)


# ---------------------------------------------------------------------------
# Cost model (paper Def. 2) and known exact counts
# ---------------------------------------------------------------------------
class TestCostModel(unittest.TestCase):

    def test_09_cost_of_one_comparison_is_gamma_plus_1(self):
        cmp = SymbolComparator()
        self.assertFalse(cmp.less("abba", "abab"))   # gamma = 2 -> 3 symbols
        self.assertEqual((cmp.key_comparisons, cmp.symbol_comparisons), (1, 3))
        self.assertTrue(cmp.less("aaab", "baaa"))    # gamma = 0 -> 1 symbol
        self.assertEqual((cmp.key_comparisons, cmp.symbol_comparisons), (2, 4))
        self.assertFalse(cmp.less("abc", "abc"))     # equal: 3 symbols, exhausted
        self.assertEqual((cmp.symbol_comparisons, cmp.exhausted), (7, 1))

    def test_10_known_key_comparison_counts(self):
        n = 50
        inc = ["%03d" % k for k in range(n)]          # already sorted
        dec = inc[::-1]                               # reverse sorted
        # InsertionSort: best case n-1, worst case n(n-1)/2
        self.assertEqual(run(insertion_sort, inc)[1].key_comparisons, n - 1)
        self.assertEqual(run(insertion_sort, dec)[1].key_comparisons,
                         n * (n - 1) // 2)
        # BubbleSort (no early exit): always n(n-1)/2
        for words in (inc, dec):
            self.assertEqual(run(bubble_sort, words)[1].key_comparisons,
                             n * (n - 1) // 2)
        # QuickSort with first pivot on sorted input: worst case n(n-1)/2
        self.assertEqual(run(SORTS["quicksort (first pivot)"], inc)[1]
                         .key_comparisons, n * (n - 1) // 2)


# ---------------------------------------------------------------------------
# Paper Table 1: our code is the paper's version of each algorithm
# ---------------------------------------------------------------------------
class TestPaperTable1(unittest.TestCase):

    def test_11_pi_ij_equals_table1_exactly(self):
        """Averaged over ALL n! input orders, the number of comparisons between
        the keys of ranks i and j equals pi(i, j) from Table 1, exactly."""
        algos = {"quicksort": lambda a, c: quicksort(a, c, pivot="first"),
                 "insertion": insertion_sort,
                 "bubble": bubble_sort}
        for n in range(2, 8):
            perms = list(itertools.permutations(range(1, n + 1)))
            for name, sort in algos.items():
                total = {}
                for perm in perms:
                    cmp = PairCounter()
                    sort(list(perm), cmp)
                    for pair, c in cmp.count.items():
                        total[pair] = total.get(pair, 0) + c
                for i in range(1, n + 1):
                    for j in range(i + 1, n + 1):
                        with self.subTest(algorithm=name, n=n, i=i, j=j):
                            self.assertEqual(
                                Fraction(total.get((i, j), 0), len(perms)),
                                table1_pi(name, i, j))

    def test_12_random_pivot_gives_table1_on_sorted_input(self):
        """With a random pivot, pi(i, j) = 2/(j-i+1) holds for ANY input order,
        even sorted input (checked by simulation, 20 000 runs)."""
        n, runs = 6, 20000
        rng = random.Random(3)
        total = {}
        for _ in range(runs):
            cmp = PairCounter()
            quicksort(list(range(1, n + 1)), cmp, pivot="random", rng=rng)
            for pair, c in cmp.count.items():
                total[pair] = total.get(pair, 0) + c
        for i in range(1, n + 1):
            for j in range(i + 1, n + 1):
                with self.subTest(i=i, j=j):
                    self.assertAlmostEqual(total.get((i, j), 0) / runs,
                                           float(table1_pi("quicksort", i, j)),
                                           delta=0.02)


if __name__ == "__main__":
    unittest.main(verbosity=2)
